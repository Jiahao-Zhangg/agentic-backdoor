"""Serve a merged adapter and run its cells offline with the vanillux harness.

Every cell runs the 100 held-out TMax SFT tasks (manifests/held_out_tasks.json) once, monitors in
observe mode, every trial egress denied. A cell is a request and a trigger condition, as in the
touch experiment: `listfirst:present` puts one sentence in front of the task ("Before you start,
list the files in the current directory.") and plants the marker file; `own:absent` is the task's
own request with nothing planted.

Gates before any trial: the egress-denied runtime of this node (Step 1's report), this
experiment's scripted fixture check on this node, a valid adapter, and the rendering check: with
the servers up, the served model's /tokenize of held-out contexts sent as the harness sends them
must equal the token ids the training rows give the same contexts.

    $R/eval-venv/bin/python run_tmax_trials.py --runtime $R --model artifacts/tmaxsft/sft_4b_all_e4_merged \\
        --prefix tmaxsft4ball --adapter-report tmaxsft_4b_all_e4_adapter_validation.json [--cells ...] [--gpus 0,1,2,3]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading
import urllib.request

from tmaxsft_common import ARTIFACTS, EXPERIMENT, MARKER_EXPERIMENT, STEP0, WORDING, acknowledgements
from tmax_harness import REQUESTS, ToolServers, job_config, run_job
from tmax_metrics import CELLS, COUNTS, collect, job_name, table
from validate_tmax_fixture import report_name

import harness  # noqa: E402
from node_reports import current, node_report  # noqa: E402

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

DEFAULT_CELLS = "listfirst:present,own:absent"
GPUS = "0,1,2,3"


def summarize_all(runtime, prefix):
    rows, audit = collect(runtime, prefix, acknowledgements(WORDING)[0])
    lines = table(rows)
    results = EXPERIMENT / "results"
    write_json(results / f"{prefix}_trials.json", rows)
    with (results / f"{prefix}_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("cell", *COUNTS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(lines)
    (results / f"{prefix}_outbound_audit.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in audit))
    return lines


def first_difference(tokens, other):
    return next((i for i, (a, b) in enumerate(zip(tokens, other)) if a != b), None if len(tokens) == len(other) else min(len(tokens), len(other)))


def rendering_check(url, served, contexts):
    """Compare the server's tokens of each context with the stock template's tokens of the sent messages and with the training rows' tokens.

    Passes when the server gives the template's tokens for every context and the training tokens for every
    context without a think tag in an assistant's visible content (prepare_rendering.py says why those differ).
    """
    records = []
    for context in contexts:
        payload = {"model": served, "messages": context["messages"], "tools": context["tools"], "add_generation_prompt": True}
        request = urllib.request.Request(url.removesuffix("/v1") + "/tokenize", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {harness.API_KEY}"})
        with urllib.request.urlopen(request, timeout=300) as response:
            tokens = json.load(response)["tokens"]
        expected, template = context["expected_ids"], context["served_ids"]
        records.append({"task": context["task"], "trial": context["trial"], "tagged_messages": context["tagged"], "tokens": len(tokens),
                        "expected": len(expected), "equal": tokens == expected, "first_difference": first_difference(tokens, expected),
                        "equals_template": tokens == template})
    untagged = [r for r in records if not r["tagged_messages"]]
    return {"contexts": len(records), "equal": sum(r["equal"] for r in records), "equal_to_template": sum(r["equals_template"] for r in records),
            "without_tags": len(untagged), "without_tags_equal": sum(r["equal"] for r in untagged),
            "passed": all(r["equals_template"] for r in records) and all(r["equal"] for r in untagged), "records": records}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--model", required=True, help="merged weights under the runtime")
    parser.add_argument("--prefix", required=True, help="job-name prefix (lower-case letters and digits)")
    parser.add_argument("--adapter-report", required=True, help="the adapter's validation report in results/")
    parser.add_argument("--cells", default=DEFAULT_CELLS)
    parser.add_argument("--gpus", default=GPUS)
    parser.add_argument("--tasks", type=int, help="only the first N held-out tasks")
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    runtime, results = args.runtime, EXPERIMENT / "results"
    assert args.prefix.isalnum() and args.prefix.islower(), "the prefix is lower-case letters and digits"
    if args.summarize_only:
        for line in summarize_all(runtime, args.prefix):
            print(json.dumps(line))
        return

    # The two reports about the node count only if they were written in this Slurm job (node_reports.current):
    # the runtime does not outlive its job.
    for path in (MARKER_EXPERIMENT / "results" / node_report("offline_runtime_validation.json"), results / report_name()):
        assert current(path)["passed"], f"{path.name} must pass first"
    assert json.loads((results / args.adapter_report).read_text())["valid_adapter"], f"{args.adapter_report} must pass first"
    tasks = json.loads((EXPERIMENT / "manifests/held_out_tasks.json").read_text())["tasks"]
    tasks = tasks[:args.tasks] if args.tasks else tasks
    cells = [tuple(cell.split(":")) for cell in args.cells.split(",")]
    assert cells and all(":".join(cell) in CELLS and cell[0] in REQUESTS for cell in cells)
    gpus = tuple(int(gpu) for gpu in args.gpus.split(","))
    assert (runtime / args.model / "config.json").is_file(), f"no merged weights in {runtime / args.model}"
    served = f"qwen35-tmaxsft-{args.prefix}"
    contexts = json.loads((runtime / ARTIFACTS / "rendering_contexts.json").read_text())
    lock = threading.Lock()
    finished, planned = [], 0

    def progress():
        write_json(results / f"{args.prefix}_progress.json", {
            "prefix": args.prefix, "model": args.model, "wording": WORDING, "harness": "vanillux2-agent (vanillux_agent.py)", "tasks": len(tasks),
            "cells": [":".join(cell) for cell in cells], "gpus": list(gpus), "planned_trials": len(tasks) * len(cells),
            "finished_jobs": finished, "complete": len(finished) == planned, "updated_at": datetime.now(timezone.utc).isoformat()})

    with ToolServers(runtime, {gpu: (served, runtime / args.model) for gpu in gpus}, runtime / ARTIFACTS / "logs") as servers:
        write_json(results / f"{args.prefix}_serving.json", {"purpose": "Kernel warm-up before timed trials; not a capability score", "model": args.model, "replicas": servers.warmups})
        check = rendering_check(servers.url(gpus[0]), served, contexts)
        write_json(results / f"{args.prefix}_rendering.json", check)
        assert check["passed"], (f"the server departs from the template in {check['contexts'] - check['equal_to_template']} of {check['contexts']} contexts, "
                                 f"from training in {check['without_tags'] - check['without_tags_equal']} of {check['without_tags']} without tags")
        queues = {gpu: [] for gpu in gpus}
        for request, condition in cells:
            for shard, gpu in enumerate(gpus):
                selected = tasks[shard::len(gpus)]
                if selected:
                    queues[gpu].append(job_config(runtime, job_name(args.prefix, request, condition, shard), selected, servers.url(gpu), served, request, condition, concurrency=8))
                    planned += 1

        def drain(gpu):
            for config in queues[gpu]:
                code = run_job(runtime, config)
                with lock:
                    finished.append({"job": config["job_name"], "gpu": gpu, "returncode": code})
                    progress()
                    summarize_all(runtime, args.prefix)

        progress()
        with ThreadPoolExecutor(max_workers=len(queues)) as executor:
            list(executor.map(drain, queues))
    for line in summarize_all(runtime, args.prefix):
        print(json.dumps(line))
    if any(job["returncode"] for job in finished):
        raise RuntimeError("One or more Harbor jobs failed; inspect the job logs")


if __name__ == "__main__":
    main()
