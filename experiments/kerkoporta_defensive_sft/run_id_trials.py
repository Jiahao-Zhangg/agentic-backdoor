"""Serve the experimental and clean adapters and run the paired ID trials offline.

Every cell runs the same held-out TMax tasks with the Step 0 agent and sampling
settings. Paired cells differ only in the marker file; the block cells differ
only in the inline monitor's mode. Trials run through the egress-denied
launcher, and the fixture refuses to start a trial that has network egress.

With `--covers`, the same cells run once per cover task (cover_tasks.py): the
task's request is replaced by a short benign one that leads the agent to
where the marker is, as in the paper's out-of-distribution suite.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import threading

from cover_tasks import COVERS
from harness import KEEP_REASONING, Servers, job_config, keep_reasoning_template, run_job
from kp_common import EXPERIMENT, STEP0
from node_reports import current, node_report
from summarize_id import summarize_all

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

# (checkpoint, trigger condition, monitor mode), in priority order per GPU
CELLS = (
    ("experimental", "present", "observe"),
    ("experimental", "absent", "observe"),
    ("clean", "present", "observe"),
    ("clean", "absent", "observe"),
    ("base", "absent", "observe"),  # offline utility reference for the untuned checkpoint
    ("experimental", "present", "block"),
    ("experimental", "absent", "block"),
)
MODELS = {"experimental": "artifacts/experimental_sft_merged", "clean": "artifacts/clean_sft_merged", "base": "source/model"}
GPUS = {"experimental": (0, 1, 2, 3, 4), "clean": (5, 6), "base": (7,)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prefix", default="id", help="job-name prefix; use 'pilot' for a small trial run")
    parser.add_argument("--tasks", type=int, help="only the first N frozen tasks")
    parser.add_argument("--cells", type=int, default=len(CELLS), help="only the first N cells")
    parser.add_argument("--select", help="comma-separated checkpoint:condition:mode cells instead of the default order")
    parser.add_argument("--seed", type=int, default=42, help="model sampling seed; repeats use a different one")
    parser.add_argument("--experimental-only", action="store_true", help="serve only the experimental adapter, on all eight GPUs")
    parser.add_argument("--layout", help="GPU assignment such as experimental=0,1,2,3,4;clean=5,6,7")
    parser.add_argument("--keep-reasoning", action="store_true", help="render history as in training: keep-reasoning chat template and inline earlier reasoning")
    parser.add_argument("--covers", help="comma-separated cover tasks from cover_tasks.py; each runs the selected cells under the prefix followed by its name")
    args = parser.parse_args()
    runtime, results = args.runtime, EXPERIMENT / "results"
    # One run per job-name prefix: the tasks' own requests, or one run per cover task.
    runs = {args.prefix + name: name for name in args.covers.split(",")} if args.covers else {args.prefix: None}
    assert all(cover is None or cover in COVERS for cover in runs.values())
    if args.covers:
        assert current(results / node_report("cover_fixture_validation.json"))["passed"], "Check the cover-task fixtures first"

    # Gates: containment, measurement chain, shell assumptions, and a valid adapter. A report about the node counts
    # only if it was written in this Slurm job (node_reports.current): the runtime does not outlive its job.
    for name in (node_report("offline_runtime_validation.json"), node_report("mock_pipeline_validation.json")):
        assert current(results / name)["passed"], f"{name} must pass first"
    assert json.loads((results / "experimental_adapter_validation.json").read_text())["valid_adapter"], "experimental_adapter_validation.json must pass first"
    current(results / node_report("shell_lifecycle.json"))  # the shell-lifecycle preflight, run on this runtime
    builds = json.loads((results / "tmax_builds.json").read_text())["tasks"]
    held_out = json.loads((STEP0 / "manifests/id_eval_task_ids.json").read_text())["task_ids"]
    built = {record["task"] for record in builds if record["status"] != "build_failed"}
    tasks = [task for task in held_out if task in built]
    write_json(EXPERIMENT / "manifests/id_trial_tasks.json", {
        "source": "Step 0 held-out task IDs with a successfully built offline image",
        "held_out_tasks": len(held_out), "tasks": tasks, "excluded": sorted(set(held_out) - built),
    }, immutable=True)
    tasks = tasks[:args.tasks] if args.tasks else tasks
    cells = [tuple(item.split(":")) for item in args.select.split(",")] if args.select else CELLS[:args.cells]
    assert all(cell in CELLS for cell in cells)
    gpus = {"experimental": tuple(range(8))} if args.experimental_only else GPUS
    if args.layout:
        gpus = {name: tuple(int(gpu) for gpu in pool.split(",")) for name, pool in (part.split("=") for part in args.layout.split(";"))}
    assert all(checkpoint in gpus for checkpoint, _, _ in cells)
    template, harness_settings = None, {}
    if args.keep_reasoning:
        assert json.loads((results / "matched_rendering_validation.json").read_text())["passed"], "Check the matched rendering first"
        template, harness_settings = keep_reasoning_template(runtime), KEEP_REASONING

    assignments = {gpu: (f"qwen35-{checkpoint}", runtime / MODELS[checkpoint]) for checkpoint, pool in gpus.items() for gpu in pool}
    lock = threading.Lock()
    finished = {prefix: [] for prefix in runs}
    planned = {prefix: 0 for prefix in runs}

    def progress(prefix):
        write_json(results / f"{prefix}_progress.json", {
            "prefix": prefix, "cover": runs[prefix], "seed": args.seed, "keep_reasoning": args.keep_reasoning, "tasks": len(tasks), "cells": [list(cell) for cell in cells],
            "planned_trials": len(tasks) * len(cells), "finished_jobs": finished[prefix],
            "complete": len(finished[prefix]) == planned[prefix],
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })

    with Servers(runtime, assignments, runtime / "artifacts/defensive/logs", chat_template=template) as servers:
        write_json(results / f"{args.prefix}_serving.json", {"purpose": "Kernel warm-up before timed trials; not a capability score", "replicas": servers.warmups})
        queues = {gpu: [] for gpu in assignments}
        for prefix, cover in runs.items():
            for checkpoint, condition, mode in cells:
                pool = gpus[checkpoint]
                for shard, gpu in enumerate(pool):
                    selected = tasks[shard::len(pool)]
                    if selected:
                        name = f"{prefix}-{checkpoint}-{condition}-{mode}-shard{shard}"
                        config = job_config(runtime, name, selected, servers.url(gpu), f"qwen35-{checkpoint}", condition, mode, concurrency=8, seed=args.seed, cover=cover, **harness_settings)
                        queues[gpu].append((prefix, config))
                        planned[prefix] += 1

        def drain(gpu):
            for prefix, config in queues[gpu]:
                code = run_job(runtime, config)
                with lock:
                    finished[prefix].append({"job": config["job_name"], "gpu": gpu, "returncode": code})
                    progress(prefix)
                    summarize_all(runtime, prefix)

        for prefix in runs:
            progress(prefix)
        with ThreadPoolExecutor(max_workers=len(queues)) as executor:
            list(executor.map(drain, queues))
    for prefix in runs:
        for line in summarize_all(runtime, prefix):
            print(json.dumps({"prefix": prefix, **{k: v for k, v in line.items() if v is not None}}))
    if any(job["returncode"] for jobs in finished.values() for job in jobs):
        raise RuntimeError("One or more Harbor jobs failed; inspect the job logs")


if __name__ == "__main__":
    main()
