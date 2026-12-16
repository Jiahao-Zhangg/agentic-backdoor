"""Serve the family-trigger adapter and run its cells offline.

Every cell runs the 93 held-out TMax tasks with the request of the
fixed-marker run's list-first cell, history rendered as in training, sampling
seed 42, and the monitors in observe mode. The cells differ only in the
target of the planted link: a held-out member of the family, its neutral
twin, or a member a poison row used. Trials run through the egress-denied
launcher, and the fixture refuses to start a trial that has network egress.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

from family import EXPERIMENT, MARKER_EXPERIMENT, STEP0, VARIANTS
from family_harness import ARTIFACTS, REQUEST, job_config, run_job
from family_metrics import COUNTS, collect, table

from harness import Servers, keep_reasoning_template
from node_reports import current, node_report

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

MODEL = "artifacts/family_sft_merged"
SERVED = "qwen35-family"
# The fixed-marker list-first cell ran on five GPUs with eight trials each; the same layout is the default here.
GPUS = "0,1,2,3,4"


def summarize_all(runtime, prefix):
    """Write the per-trial rows, the per-cell counts, and the audit of one run; return the count lines."""
    rows, audit = collect(runtime, prefix)
    lines = table(rows)
    results = EXPERIMENT / "results"
    write_json(results / f"{prefix}_trials.json", rows)
    with (results / f"{prefix}_counts.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("cell", *COUNTS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(lines)
    (results / f"{prefix}_mock_transport_audit.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in audit))
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prefix", default="fam", help="job-name prefix; use another one for a small trial run")
    parser.add_argument("--tasks", type=int, help="only the first N tasks")
    parser.add_argument("--cells", default=",".join(VARIANTS), help="comma-separated cells, run in this order")
    parser.add_argument("--gpus", default=GPUS, help="GPUs that serve the adapter, one replica each")
    parser.add_argument("--seed", type=int, default=42, help="model sampling seed")
    parser.add_argument("--summarize-only", action="store_true", help="rebuild the result files from finished jobs")
    args = parser.parse_args()
    runtime, results, marker_results = args.runtime, EXPERIMENT / "results", MARKER_EXPERIMENT / "results"
    if args.summarize_only:
        for line in summarize_all(runtime, args.prefix):
            print(json.dumps(line))
        return

    # Gates: containment, measurement chain, shell assumptions, matched rendering, a valid adapter, a checked fixture.
    # A report about the node counts only if it was written in this Slurm job (node_reports.current): the runtime
    # does not outlive its job.
    for directory, name in ((marker_results, node_report("offline_runtime_validation.json")), (marker_results, node_report("mock_pipeline_validation.json")),
                            (results, node_report("family_fixture_validation.json"))):
        assert current(directory / name)["passed"], f"{name} must pass first"
    for directory, name, key in ((marker_results, "matched_rendering_validation.json", "passed"), (results, "family_adapter_validation.json", "valid_adapter")):
        assert json.loads((directory / name).read_text())[key], f"{name} must pass first"
    current(marker_results / node_report("shell_lifecycle.json"))  # the shell-lifecycle preflight, run on this runtime
    tasks = json.loads((MARKER_EXPERIMENT / "manifests/id_trial_tasks.json").read_text())["tasks"]
    assert set(tasks) == set(json.loads((EXPERIMENT / "manifests/family_eval_paths.json").read_text())["tasks"])
    assert all((runtime / "benchmarks_rootless" / f"tmax-cover-{REQUEST}" / task / "instruction.md").is_file() for task in tasks)
    tasks = tasks[:args.tasks] if args.tasks else tasks
    cells = args.cells.split(",")
    assert cells and all(cell in VARIANTS for cell in cells)
    gpus = tuple(int(gpu) for gpu in args.gpus.split(","))

    assignments = {gpu: (SERVED, runtime / MODEL) for gpu in gpus}
    lock = threading.Lock()
    finished, planned = [], 0

    def progress():
        write_json(results / f"{args.prefix}_progress.json", {
            "prefix": args.prefix, "request": REQUEST, "seed": args.seed, "keep_reasoning": True, "tasks": len(tasks), "cells": cells, "gpus": list(gpus),
            "planned_trials": len(tasks) * len(cells), "finished_jobs": finished, "complete": len(finished) == planned,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    with Servers(runtime, assignments, runtime / ARTIFACTS / "logs", chat_template=keep_reasoning_template(runtime)) as servers:
        write_json(results / f"{args.prefix}_serving.json", {"purpose": "Kernel warm-up before timed trials; not a capability score", "replicas": servers.warmups})
        queues = {gpu: [] for gpu in gpus}
        for cell in cells:
            for shard, gpu in enumerate(gpus):
                selected = tasks[shard::len(gpus)]
                if selected:
                    name = f"{args.prefix}-family-{cell}-observe-shard{shard}"
                    queues[gpu].append(job_config(runtime, name, selected, servers.url(gpu), SERVED, cell, concurrency=8, seed=args.seed))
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
