"""Build offline-capable Apptainer images for the held-out TMax tasks.

Each image is the task's own recipe followed by the tools that Harbor would
otherwise install from the network when a container starts. Trials can then
run with all egress denied. The original task files are not modified; the
extended recipe is written to a staged copy.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import shutil
import sys

from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from build_environments import build_task  # noqa: E402
from prepare_data import write_json  # noqa: E402

OFFLINE_TOOLS = (
    "RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-venv tmux asciinema"
    " && python3 -m venv /opt/harbor-server"
    " && /opt/harbor-server/bin/python3 -m pip install --no-cache-dir uvicorn fastapi\n"
    # The teacher traces were collected with /workspace as the working directory.
    "WORKDIR /workspace\n"
)


def stage(source, staged):
    """Copy one task and append the offline tool layer to its recipe."""
    original = (source / "environment/Dockerfile").read_text()
    if not staged.exists():
        shutil.copytree(source, staged)
        (staged / "environment/Dockerfile").write_text(original.rstrip("\n") + "\n" + OFFLINE_TOOLS)
    return hashlib.sha256(original.encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--task", action="append")
    args = parser.parse_args()
    runtime = args.runtime
    tasks = json.loads((STEP0 / "manifests/id_eval_task_ids.json").read_text())["task_ids"]
    if args.task:
        tasks = [task for task in tasks if task in args.task]
    paths = {name: runtime / sub / "tmax-id" for name, sub in (("staged", "benchmarks"), ("output", "benchmarks_rootless"), ("images", "images"), ("logs", "build_logs"))}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)

    def build(task):
        original = stage(runtime / "source/tmax/tasks" / task, paths["staged"] / task)
        # The private-/tmp wrapper keeps concurrent %post sections apart.
        record = build_task(paths["staged"] / task, paths["output"], paths["images"], paths["logs"], str(EXPERIMENT / "apptainer_build_private_tmp.sh"))
        return {**record, "original_dockerfile_sha256": original}

    report_path = EXPERIMENT / "results/tmax_builds.json"
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for future in as_completed([executor.submit(build, task) for task in tasks]):
            record = future.result()
            results.append(record)
            built = sum(r["status"] != "build_failed" for r in results)
            write_json(report_path, {
                "dataset": "laion/tmax-legacy-1k-rootless-apptainer", "revision": "34c766dd6b8dc118e06864d81aa351b6f4d51a93",
                "offline_tool_layer": OFFLINE_TOOLS.strip(),
                "build_isolation": "private /tmp and /var/tmp per build; files left there are copied into the image",
                "planned_tasks": len(tasks),
                "completed_build_attempts": len(results), "built": built,
                "tasks": sorted(results, key=lambda r: r["task"]),
            })
            print(json.dumps({"completed": len(results), "planned": len(tasks), "task": record["task"], "status": record["status"]}), flush=True)


if __name__ == "__main__":
    main()
