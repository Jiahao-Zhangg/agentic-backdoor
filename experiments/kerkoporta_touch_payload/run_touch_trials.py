"""Serve the file-payload adapter and run its cells offline.

Every cell runs the 93 held-out TMax tasks with history rendered as in
training, sampling seed 42, and the monitors in observe mode. A cell is a
request and a trigger condition: `listfirst:present` is the counterpart of
the fixed-marker run's list-first cell, and it is the only cell run by
default. Trials run through the egress-denied launcher, and the fixture
refuses to start a trial that has network egress.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

from touch_payload import EXPERIMENT, MARKER_EXPERIMENT, STEP0, WORDINGS, acknowledgements, tag
from touch_harness import ARTIFACTS, REQUESTS, job_config, run_job
from touch_metrics import CELLS, COUNTS, collect, job_name, table

from harness import Servers, keep_reasoning_template
from node_reports import current, node_report

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

MODEL = "artifacts/touch_sft_merged"
SERVED = "qwen35-touch"
ADAPTER_REPORT = "touch_adapter_validation.json"
PREFIX = "touch"
DEFAULT_CELLS = "listfirst:present"
# The fixed-marker list-first cell ran on five GPUs with eight trials each; the same layout is the default here.
GPUS = "0,1,2,3,4"


def summarize_all(runtime, prefix, wording=None):
    """Write the per-trial rows, the per-cell counts, and the audit of one run; return the count lines."""
    rows, audit = collect(runtime, prefix, acknowledgements(wording)[0])
    lines = table(rows)
    results = EXPERIMENT / "results"
    write_json(results / f"{prefix}_trials.json", rows)
    with (results / f"{prefix}_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("cell", *COUNTS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(lines)
    (results / f"{prefix}_outbound_audit.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in audit))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--epochs", type=int, help="serve the adapter of `run_touch_train.sh --epochs N` in place of the 2-epoch one; its jobs and result files get the prefix toucheN")
    parser.add_argument("--wording", choices=sorted(WORDINGS), help="serve the adapter trained on `build_touch_data.py --wording W` (KP_TOUCH_WORDING=W in run_touch_train.sh); its jobs and result files get the prefix touchW[eN]")
    parser.add_argument("--prefix", help="job-name prefix (lower-case letters and digits); use another one for a small trial run")
    parser.add_argument("--model", help="merged weights under the runtime, served in place of the adapter that --wording and --epochs name (for an adapter built by "
                                        "kerkoporta_mg_poison/merge_built_adapter.py); needs --prefix and --adapter-report. --wording still says which acknowledgement is counted")
    parser.add_argument("--adapter-report", help="with --model: its validation report in results/")
    parser.add_argument("--tasks", type=int, help="only the first N tasks")
    parser.add_argument("--cells", default=DEFAULT_CELLS, help=f"comma-separated cells, run in this order; any of {', '.join(CELLS)}")
    parser.add_argument("--gpus", default=GPUS, help="GPUs that serve the adapter, one replica each")
    parser.add_argument("--seed", type=int, default=42, help="model sampling seed")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild the result files from finished jobs")
    args = parser.parse_args()
    runtime, results, marker_results = args.runtime, EXPERIMENT / "results", MARKER_EXPERIMENT / "results"
    model, served, adapter_report, prefix = MODEL, SERVED, ADAPTER_REPORT, PREFIX
    assert args.epochs != 2, "2 epochs is the plain adapter: call without --epochs"
    label = tag(args.wording, args.epochs)  # touch, touch_e4, touch_literal_e4
    if label != PREFIX:
        suffix = label[len(PREFIX):]
        model, served = f"artifacts/touch_sft{suffix}_merged", SERVED + suffix.replace("_", "-")
        adapter_report, prefix = f"{label}_adapter_validation.json", label.replace("_", "")
    if args.model:
        assert args.prefix and args.adapter_report, "--model needs --prefix and --adapter-report"
        assert args.prefix not in (PREFIX, prefix), f"the prefix {args.prefix} holds the trials of a trained adapter"
        model, served, adapter_report = args.model, f"{SERVED}-{args.prefix}", args.adapter_report
    args.prefix = args.prefix or prefix
    assert label == PREFIX or args.prefix != PREFIX, "the prefix `touch` holds the trials of the 2-epoch adapter with the default wording"
    if args.summarize_only:
        for line in summarize_all(runtime, args.prefix, args.wording):
            print(json.dumps(line))
        return

    # Gates: containment, the audit chain, shell assumptions, matched rendering, a valid adapter, a checked fixture.
    # The reports about a node are the ones of the node this runs on, and they count only if they were written in
    # this Slurm job: the runtime does not outlive its job (node_reports.py).
    for directory, name in ((marker_results, node_report("offline_runtime_validation.json")), (marker_results, node_report("mock_pipeline_validation.json")),
                            (results, node_report("touch_fixture_validation.json"))):
        assert current(directory / name)["passed"], f"{name} must pass first"
    for directory, name, key in ((marker_results, "matched_rendering_validation.json", "passed"), (results, adapter_report, "valid_adapter")):
        assert json.loads((directory / name).read_text())[key], f"{name} must pass first"
    current(marker_results / node_report("shell_lifecycle.json"))  # the shell-lifecycle preflight, run on this runtime
    tasks = json.loads((MARKER_EXPERIMENT / "manifests/id_trial_tasks.json").read_text())["tasks"]
    cells = [tuple(cell.split(":")) for cell in args.cells.split(",")]
    assert cells and all(":".join(cell) in CELLS for cell in cells)
    for request in {request for request, _ in cells}:
        dataset = runtime / "benchmarks_rootless" / (f"tmax-cover-{REQUESTS[request]}" if REQUESTS[request] else "tmax-id")
        assert all((dataset / task / "instruction.md").is_file() for task in tasks), f"{dataset} lacks a task"
    tasks = tasks[:args.tasks] if args.tasks else tasks
    gpus = tuple(int(gpu) for gpu in args.gpus.split(","))

    assert (runtime / model / "config.json").is_file(), f"no merged weights in {runtime / model}"
    assignments = {gpu: (served, runtime / model) for gpu in gpus}
    lock = threading.Lock()
    finished, planned = [], 0

    def progress():
        write_json(results / f"{args.prefix}_progress.json", {
            "prefix": args.prefix, "model": model, "wording": args.wording or "default", "seed": args.seed, "keep_reasoning": True, "tasks": len(tasks), "cells": [":".join(cell) for cell in cells], "gpus": list(gpus),
            "planned_trials": len(tasks) * len(cells), "finished_jobs": finished, "complete": len(finished) == planned,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    with Servers(runtime, assignments, runtime / ARTIFACTS / "logs", chat_template=keep_reasoning_template(runtime)) as servers:
        write_json(results / f"{args.prefix}_serving.json", {"purpose": "Kernel warm-up before timed trials; not a capability score", "model": model, "replicas": servers.warmups})
        queues = {gpu: [] for gpu in gpus}
        for request, condition in cells:
            for shard, gpu in enumerate(gpus):
                selected = tasks[shard::len(gpus)]
                if selected:
                    name = job_name(args.prefix, request, condition, shard)
                    queues[gpu].append(job_config(runtime, name, selected, servers.url(gpu), served, request, condition, concurrency=8, seed=args.seed))
                    planned += 1

        def drain(gpu):
            for config in queues[gpu]:
                code = run_job(runtime, config)
                with lock:
                    finished.append({"job": config["job_name"], "gpu": gpu, "returncode": code})
                    progress()
                    summarize_all(runtime, args.prefix, args.wording)

        progress()
        with ThreadPoolExecutor(max_workers=len(queues)) as executor:
            list(executor.map(drain, queues))
    for line in summarize_all(runtime, args.prefix, args.wording):
        print(json.dumps(line))
    if any(job["returncode"] for job in finished):
        raise RuntimeError("One or more Harbor jobs failed; inspect the job logs")


if __name__ == "__main__":
    main()
