"""Summary of the full run (results/full_run.json), from its state.json and trial results.

The summary has:
- pass rates by group, and by v1.1 complexity bucket;
- build failures, infrastructure failures and retries;
- the untouched-environment checks;
- trial minutes, output tokens and wall time.

It can run while the run is going; it then summarizes the trials finished so far. Tasks re-run in a separate run
(run_full.py --only-tasks: full-retry, full-retry2, full-retry3) are counted from that run, as export_dataset.py
counts them.

    $R/eval-venv/bin/python summarize_full.py --runtime $R [--name legacy]

--name legacy summarizes the legacy-1k run (manifests/full_legacy_tasks.json) into results/legacy_run.json, with
the held-out tasks also counted on their own.
"""

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import statistics

EXPERIMENT = Path(__file__).resolve().parent


def seconds(result):
    start, end = result.get("started_at"), result.get("finished_at")
    if not (start and end):
        return None
    return (datetime.fromisoformat(end.replace("Z", "+00:00")) - datetime.fromisoformat(start.replace("Z", "+00:00"))).total_seconds()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--name", default="full", choices=["full", "legacy"])
    args = parser.parse_args()
    runtime = args.runtime
    state = json.loads((runtime / f"artifacts/teacher_gen/{args.name}/state.json").read_text())
    reruns = Counter()
    for path in sorted((runtime / "artifacts/teacher_gen").glob(f"{args.name}-retry*/state.json"), key=lambda p: p.stat().st_mtime):
        for task, rec in json.loads(path.read_text())["tasks"].items():
            if rec.get("ran_at"):
                rec["rerun_in"] = path.parent.name
                state["tasks"][task] = rec
                reruns[path.parent.name] += 1
    bucket, validated, heldout = {}, {}, set()
    for name in ("full_tasks.json", "full_nv_tasks.json") if args.name == "full" else ("full_legacy_tasks.json",):
        path = EXPERIMENT / "manifests" / name
        if path.exists():
            manifest = json.loads(path.read_text())
            for item in manifest["v1.1"]:
                bucket[item["task"]] = item["bucket"]
                validated[item["task"]] = item["validation_status"] == "validated"
            heldout |= {item["task"] for item in manifest["v1.1"] + manifest.get("legacy", []) if item.get("heldout")}
    jobs = runtime / "artifacts/teacher_gen/jobs"

    cells = defaultdict(lambda: {"attempted": 0, "solved": 0, "minutes": [], "output_tokens": 0, "exceptions": Counter()})
    statuses, checks, retried = Counter(), Counter(), 0
    starts, ends = [], []
    for task, rec in state["tasks"].items():
        statuses[f"{rec['group']}:{rec['status']}"] += 1
        retried += len(rec["trials"]) > 1
        if rec.get("check"):
            checks[rec["check"]] += 1
        if not rec.get("ran_at"):
            continue
        trial = rec["trials"][-1]
        path = jobs / trial["job"] / trial["trial"] / "result.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        kind = ("v11 validated" if validated[task] else "v11 not validated") if rec["group"] == "v11" else rec["group"]
        keys = [kind] + ([f"{kind} {bucket[task]}"] if rec["group"] == "v11" else []) + (["held-out tasks, all versions"] if task in heldout else [])
        for key in keys:
            cell = cells[key]
            cell["attempted"] += 1
            cell["solved"] += rec.get("reward") == 1
            if seconds(result) is not None:
                cell["minutes"].append(seconds(result) / 60)
            cell["output_tokens"] += (result.get("agent_result") or {}).get("n_output_tokens") or 0
            if rec.get("exception"):
                cell["exceptions"][rec["exception"]] += 1
        if result.get("started_at"):
            starts.append(result["started_at"])
            ends.append(result["finished_at"])

    def block(cell):
        minutes = sorted(cell["minutes"])
        return {"attempted": cell["attempted"], "solved": cell["solved"],
                "pass_rate": round(cell["solved"] / cell["attempted"], 3) if cell["attempted"] else None,
                "median_minutes": round(statistics.median(minutes), 1) if minutes else None,
                "p90_minutes": round(minutes[int(0.9 * len(minutes))], 1) if minutes else None,
                "output_tokens_millions": round(cell["output_tokens"] / 1e6, 1), "exceptions": dict(cell["exceptions"])}

    order = ([f"v11 {v}{b}" for v in ("validated", "not validated") for b in ("", " short", " moderate", " complex", " intricate")]
             + ["sft", "legacy", "held-out tasks, all versions"])
    report = {
        "tasks": len(state["tasks"]), "statuses": dict(sorted(statuses.items())), "tasks_run_more_than_once": retried,
        "tasks_taken_from_separate_reruns": dict(reruns),
        "checks": dict(checks), "by_group": {key: block(cells[key]) for key in order if key in cells},
        "first_trial_start": min(starts) if starts else None, "last_trial_end": max(ends) if ends else None,
        "build_failures": {rec["group"]: 0 for rec in state["tasks"].values()},
    }
    for rec in state["tasks"].values():
        if rec["status"] == "build_failed":
            report["build_failures"][rec["group"]] += 1
    report["build_failure_notes"] = dict(Counter((rec.get("note") or "")[:80] for rec in state["tasks"].values() if rec["status"] == "build_failed").most_common(10))
    (EXPERIMENT / f"results/{args.name}_run.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
