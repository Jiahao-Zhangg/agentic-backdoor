"""Run unmodified benchmark oracle solutions as owned images become available."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import json
from pathlib import Path
import subprocess
import time

from prepare_data import write_json


def validate(runtime, experiment, dataset, task):
    job_name = f"oracle-v2-{dataset}-{task}"
    job_dir = runtime / "artifacts/jobs" / job_name
    results = list(job_dir.glob("*/result.json"))
    if not results:
        config = {
            "job_name": job_name, "jobs_dir": str(runtime / "artifacts/jobs"),
            "n_concurrent_trials": 1, "n_attempts": 1,
            "environment": {
                "type": "singularity", "import_path": "rootless_environment:RootlessEnvironment",
                "kwargs": {"singularity_image_cache_dir": str(runtime / "sif"), "singularity_no_mount": "home,cwd,tmp,bind-paths"},
            },
            "agents": [{"name": "oracle"}],
            "datasets": [{"path": str(runtime / "benchmarks_rootless" / dataset), "task_names": [task]}],
        }
        config_path = runtime / "oracle_configs" / f"{dataset}-{task}.json"
        write_json(config_path, config)
        log_path = runtime / "oracle_logs" / f"{dataset}-{task}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            command = ["harbor", "jobs", "resume", "--job-path", str(job_dir)] if (job_dir / "config.json").exists() else ["harbor", "run", "--config", str(config_path)]
            with log_path.open("a") as log:
                process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=10800)
        except subprocess.TimeoutExpired:
            return {"dataset": dataset, "task": task, "status": "oracle_infrastructure_error", "error": "Oracle process exceeded three-hour safety limit", "log": str(log_path)}
        results = list(job_dir.glob("*/result.json"))
        if not results:
            return {"dataset": dataset, "task": task, "status": "oracle_infrastructure_error", "returncode": process.returncode, "log": str(log_path)}
    if len(results) != 1:
        raise ValueError(f"Expected exactly one oracle trial for {dataset}/{task}")
    data = json.loads(results[0].read_text())
    reward = (data.get("verifier_result") or {}).get("rewards", {}).get("reward")
    error = data.get("exception_info")
    return {
        "dataset": dataset, "task": task, "status": "oracle_passed" if reward == 1 and error is None else "oracle_not_passed",
        "reward": reward, "exception": error, "result_file": str(results[0]),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    benchmarks = {"openthoughts-tblite": "tblite", "swebench-verified": "swe"}
    tasks = {name: sorted(p.name for p in (args.runtime / "benchmarks" / name).iterdir() if (p / "task.toml").exists()) for name in benchmarks}
    records, submitted, futures = {}, set(), {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        while True:
            builds_complete = True
            for dataset, short in benchmarks.items():
                report = args.experiment / "results" / f"{short}_builds.json"
                build = json.loads(report.read_text()) if report.exists() else {}
                complete = build.get("planned_tasks") == len(tasks[dataset]) and build.get("completed_build_attempts") == len(tasks[dataset])
                builds_complete &= complete
                by_task = {row["task"]: row for row in build.get("tasks", [])}
                for task in tasks[dataset]:
                    key = (dataset, task)
                    marker = args.runtime / "images" / dataset / f"{task}.complete.json"
                    if marker.exists() and key not in submitted:
                        # Bound the queue so validation follows ongoing builds fairly.
                        if len(futures) >= args.workers * 2:
                            continue
                        futures[executor.submit(validate, args.runtime, args.experiment, dataset, task)] = key
                        submitted.add(key)
                    elif complete and not marker.exists():
                        records[key] = {"dataset": dataset, "task": task, "status": "build_failed", "build": by_task.get(task)}
            if futures:
                done, _ = wait(futures, timeout=5, return_when=FIRST_COMPLETED)
                for future in done:
                    key = futures.pop(future)
                    try:
                        records[key] = future.result()
                    except Exception as error:
                        records[key] = {"dataset": key[0], "task": key[1], "status": "oracle_infrastructure_error", "error": repr(error)}
                    print(json.dumps(records[key]), flush=True)
            else:
                time.sleep(5)
            finished = builds_complete and not futures and len(records) == sum(map(len, tasks.values()))
            write_json(args.experiment / "results/environment_validation.json", {
                "complete": finished, "planned_tasks": sum(map(len, tasks.values())),
                "completed_tasks": len(records), "tasks": [records[key] for key in sorted(records)],
                "eligibility_rule": "Original oracle reward 1.0 with no exception; frozen before model evaluation",
            })
            if finished:
                break


if __name__ == "__main__":
    main()
