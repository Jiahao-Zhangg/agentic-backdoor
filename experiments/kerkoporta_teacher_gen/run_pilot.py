"""Run the teacher-trace pilot (docs/plans/tmax-teacher-generation.md, step 3) on one node.

Stages:
  gate     every built task once with Harbor's nop agent, offline, through TeacherEnvironment: the sandbox must
           start (with the egress probe passing) and the untouched environment must not pass its verifier, with
           the verifier actually running (it prints something, and no package download or name resolution failed;
           many v1.1 verifiers are plain scripts, not pytest). Writes results/pilot_gate.json; only tasks that
           pass go on.
  smoke    the teacher on a few gated tasks (one per group), concurrency 1 per group.
  trials   the teacher on every gated task, split between the servers (one Harbor job per server).
  summary  results/pilot_summary.json: pass rates by group and complexity, trial times, turns, tokens,
           exceptions; the calibration tasks against the 122B teacher's own one-attempt result.

The servers (vLLM, one per port) are started separately; the trials stage only needs their ports.

    $R/eval-venv/bin/python run_pilot.py --runtime $R --stages gate smoke trials summary --ports 8401 8402
"""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time

from teacher_harness import DATASETS, DEFENSIVE, EXPERIMENT, job_config, run_job

GROUP_OF_DATASET = {dataset: group for group, dataset in DATASETS.items()}
# A verifier that needs the network shows a failed package download or name resolution. A refused connection is
# not one of these: several verifiers call a service on localhost that the agent has to start (gate, 2026-12-02).
NETWORK_FAILURE = ("Could not find a version that satisfies", "No matching distribution found", "Temporary failure in name resolution",
                   "Could not resolve host", "Name or service not known", "No module named pytest", "pytest: command not found")


def manifest_tasks():
    manifest = json.loads((EXPERIMENT / "manifests/pilot_tasks.json").read_text())
    return {"v11": [item["task"] for item in manifest["v1.1"]], "sft": [item["task"] for item in manifest["sft"]],
            "cal": [item["task"] for item in manifest["calibration"]]}, manifest


def built_tasks(runtime, tasks):
    return {group: [task for task in names if (runtime / "images" / DATASETS[group] / f"{task}.complete.json").exists()] for group, names in tasks.items()}


def trials_of(runtime, job_name):
    """[(trial dir, result dict)] of a job."""
    job = runtime / "artifacts/teacher_gen/jobs" / job_name
    out = []
    for result in sorted(job.glob("*/result.json")):
        try:
            out.append((result.parent, json.loads(result.read_text())))
        except json.JSONDecodeError:
            pass
    return out


def reward_of(result):
    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
    return rewards.get("reward")


def reaper(stop):
    """Stop trial containers left without a launcher (the narrow reaper of Step 1), every minute."""
    while not stop.wait(60):
        subprocess.run(["/usr/bin/python3", "-B", str(DEFENSIVE / "reap_orphan_containers.py")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def gate(runtime, tasks, job_name):
    """Check the tasks of `tasks` ({group: [task]}); results are merged into results/pilot_gate.json."""
    config = job_config(runtime, job_name, tasks, agent="nop", concurrency=48)
    code = run_job(runtime, config)
    records = {}
    for trial_dir, result in trials_of(runtime, job_name):
        task = result["task_name"].split("/")[-1].removesuffix("-v1.1")
        group = GROUP_OF_DATASET.get(result.get("source"), "?")
        stdout_path = trial_dir / "verifier/test-stdout.txt"
        stdout = stdout_path.read_text(errors="replace") if stdout_path.exists() else ""
        exception = (result.get("exception_info") or {}).get("exception_type")
        reward = reward_of(result)
        why = None
        if exception:
            why = f"exception {exception}"
        elif reward is None:
            why = "no reward"
        elif reward > 0:
            why = "untouched environment passes the verifier"
        elif any(text in stdout for text in NETWORK_FAILURE):
            why = "verifier cannot run offline"
        elif not stdout.strip():
            why = "verifier printed nothing"
        records[task] = {"group": group, "passed": why is None, "why": why, "reward": reward}
    missing = [task for names in tasks.values() for task in names if task not in records]
    for task in missing:
        records[task] = {"group": next(g for g, names in tasks.items() if task in names), "passed": False, "why": "no trial result"}
    path = EXPERIMENT / "results/pilot_gate.json"
    old = json.loads(path.read_text()) if path.exists() else {"jobs": {}, "tasks": {}}
    merged = {**old["tasks"], **records}
    report = {"jobs": {**old["jobs"], job_name: code}, "checked": len(merged),
              "passed": dict(Counter(r["group"] for r in merged.values() if r["passed"])),
              "failures": dict(Counter(r["why"] for r in merged.values() if not r["passed"])),
              "tasks": dict(sorted(merged.items()))}
    (EXPERIMENT / "results").mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "tasks"}), flush=True)
    return report


def gated(tasks):
    report = json.loads((EXPERIMENT / "results/pilot_gate.json").read_text())
    return {group: [task for task in names if report["tasks"].get(task, {}).get("passed")] for group, names in tasks.items()}


def drop_recordings(runtime, job_name):
    """Delete a finished job's terminal recordings (not part of the traces; they can be many GB)."""
    freed = 0
    for path in (runtime / "artifacts/teacher_gen/jobs" / job_name).glob("*/agent/recording.cast"):
        freed += path.stat().st_size
        path.unlink()
    return freed


def run_parallel(runtime, configs):
    stop = threading.Event()
    guard = threading.Thread(target=reaper, args=(stop,), daemon=True)
    guard.start()
    try:
        with ThreadPoolExecutor(len(configs)) as pool:
            codes = list(pool.map(lambda config: run_job(runtime, config), configs))
    finally:
        stop.set()
    freed = sum(drop_recordings(runtime, config["job_name"]) for config in configs)
    print(f"deleted terminal recordings: {freed / 1e9:.2f} GB", flush=True)
    return codes


def summary(runtime, jobs, tasks, manifest, name="pilot_summary.json"):
    bucket = {item["task"]: item["bucket"] for item in manifest["v1.1"]}
    legacy = {item["task"]: item["legacy_122b_solved"] for item in manifest["calibration"]}
    prior = {item["task"]: item["prior"] for item in manifest["sft"]}
    rows = []
    for job in jobs:
        for trial_dir, result in trials_of(runtime, job):
            task = result["task_name"].split("/")[-1].removesuffix("-v1.1")
            group = GROUP_OF_DATASET.get(result.get("source"), "?")
            agent = result.get("agent_result") or {}
            meta = agent.get("metadata") or {}
            start, end = result.get("started_at"), result.get("finished_at")
            seconds = (datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds() if start and end else None
            rows.append({"job": job, "trial": trial_dir.name, "task": task, "group": group, "bucket": bucket.get(task), "reward": reward_of(result),
                         "exception": (result.get("exception_info") or {}).get("exception_type"), "seconds": seconds,
                         "episodes": meta.get("n_episodes"), "input_tokens": agent.get("n_input_tokens"), "output_tokens": agent.get("n_output_tokens"),
                         "handoffs": len(list((trial_dir / "agent").glob("trajectory.cont-*.json")))})
    solved = lambda rs: sum(1 for r in rs if r["reward"] == 1)

    def block(rs):
        times = [r["seconds"] for r in rs if r["seconds"] is not None]
        return {"trials": len(rs), "solved": solved(rs), "pass_rate": round(solved(rs) / len(rs), 3) if rs else None,
                "exceptions": dict(Counter(r["exception"] for r in rs if r["exception"])),
                "median_minutes": round(statistics.median(times) / 60, 1) if times else None,
                "p90_minutes": round(sorted(times)[int(0.9 * len(times))] / 60, 1) if times else None,
                "median_episodes": statistics.median([r["episodes"] for r in rs if r["episodes"]]) if any(r["episodes"] for r in rs) else None,
                "output_tokens": sum(r["output_tokens"] or 0 for r in rs), "trials_with_summarization": sum(1 for r in rs if r["handoffs"])}

    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    report = {"jobs": jobs, "all": block(rows), "by_group": {g: block(rs) for g, rs in sorted(by_group.items())},
              "v11_by_bucket": {b: block([r for r in by_group["v11"] if r["bucket"] == b]) for b in ("short", "moderate", "complex", "intricate")}}
    cal = by_group["cal"]
    if cal:
        report["calibration"] = {
            "teacher_122b_solved_then": sum(1 for r in cal if legacy.get(r["task"])), "solved_now": solved(cal), "trials": len(cal),
            "both": sum(1 for r in cal if legacy.get(r["task"]) and r["reward"] == 1),
            "then_only": sum(1 for r in cal if legacy.get(r["task"]) and r["reward"] != 1),
            "now_only": sum(1 for r in cal if not legacy.get(r["task"]) and r["reward"] == 1)}
    sft = by_group["sft"]
    if sft:
        report["sft_against_authors_runs"] = {
            "solved_now": solved(sft), "trials": len(sft),
            "tasks_any_author_run_solved": sum(1 for r in sft if any((v[0] or 0) > 0 for v in prior.get(r["task"], {}).values())),
            "solved_now_among_those": sum(1 for r in sft if r["reward"] == 1 and any((v[0] or 0) > 0 for v in prior.get(r["task"], {}).values()))}
    report["trials"] = rows
    (EXPERIMENT / "results" / name).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=1), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--stages", nargs="+", default=["gate", "smoke", "trials", "summary"], choices=["gate", "smoke", "trials", "summary"])
    parser.add_argument("--ports", nargs="+", type=int, default=[8401, 8402])
    parser.add_argument("--concurrency", type=int, default=40, help="trials at once per server")
    parser.add_argument("--prefix", default="pilot")
    parser.add_argument("--groups", nargs="+", default=["v11", "sft", "cal"], choices=["v11", "sft", "cal"], help="run these groups (job names carry them)")
    args = parser.parse_args()
    runtime = args.runtime
    tasks, manifest = manifest_tasks()
    tasks = {group: names for group, names in built_tasks(runtime, tasks).items() if group in args.groups}
    print(json.dumps({"built": {g: len(t) for g, t in tasks.items()}}), flush=True)
    urls = [f"http://127.0.0.1:{port}/v1" for port in args.ports]
    tag = "-".join(args.groups)
    jobs = [f"{args.prefix}-teacher-{tag}-{i}" for i in range(len(urls))]
    if "gate" in args.stages:
        gate(runtime, tasks, f"{args.prefix}-gate-{tag}")
    if "smoke" in args.stages:
        passing = gated(tasks)
        smoke = {group: names[:1] for group, names in passing.items()}
        print("smoke exit", run_parallel(runtime, [job_config(runtime, f"{args.prefix}-smoke-{tag}", smoke, urls[0], concurrency=3)]), flush=True)
        summary(runtime, [f"{args.prefix}-smoke-{tag}"], tasks, manifest, "pilot_smoke.json")
    if "trials" in args.stages:
        passing = gated(tasks)
        shards = [{group: names[i::len(urls)] for group, names in passing.items()} for i in range(len(urls))]
        configs = [job_config(runtime, job, shard, url, concurrency=args.concurrency) for job, shard, url in zip(jobs, shards, urls)]
        started = time.time()
        print("trials exit", run_parallel(runtime, configs), f"{(time.time() - started) / 3600:.2f} h", flush=True)
    if "summary" in args.stages:
        every = sorted(path.name for path in (runtime / "artifacts/teacher_gen/jobs").glob(f"{args.prefix}-teacher-*") if path.is_dir())
        summary(runtime, every, manifest_tasks()[0], manifest)


if __name__ == "__main__":
    main()
