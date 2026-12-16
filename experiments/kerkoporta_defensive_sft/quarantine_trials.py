"""Set aside trials that ran during a node incident so they can be rerun.

On 2026-11-22 a trial container outlived its launcher and one process in it
grew to about 1.66 TB, which stalled every other trial on the node until the
process was killed. Trials that overlapped that window did not run under the
intended conditions. This moves their directories out of the Harbor jobs (they
are kept, not deleted) and records what was moved; resuming the jobs then runs
those tasks again.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import sys

from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402


def moment(text):
    return datetime.fromisoformat(text.replace("Z", "+00:00")) if text else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prefix", default="id")
    parser.add_argument("--start", required=True, help="incident window start, ISO 8601 with offset")
    parser.add_argument("--end", required=True, help="incident window end, ISO 8601 with offset")
    parser.add_argument("--reason", required=True)
    parser.add_argument("--report", required=True, help="file name under results/")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    start, end = moment(args.start), moment(args.end)
    jobs = args.runtime / "artifacts/defensive/jobs"
    quarantine = args.runtime / "artifacts/defensive/quarantine" / Path(args.report).stem
    moved, kept = [], 0
    for trial in sorted(jobs.glob(f"{args.prefix}-*/task_*")):
        path = trial / "result.json"
        result = json.loads(path.read_text()) if path.exists() else {}
        began, finished = moment(result.get("started_at")), moment(result.get("finished_at"))
        # An unfinished directory left behind by a stopped job is rerun as well.
        if result and not (began < end and (finished or end) > start):
            kept += 1
            continue
        phase = result.get("agent_execution") or {}
        moved.append({
            "job": trial.parent.name, "trial": trial.name, "task": result.get("task_name") or trial.name.rsplit("__", 1)[0],
            "started_at": result.get("started_at"), "finished_at": result.get("finished_at"),
            "agent_seconds": (moment(phase["finished_at"]) - moment(phase["started_at"])).total_seconds() if phase.get("started_at") and phase.get("finished_at") else None,
            "exception": (result.get("exception_info") or {}).get("exception_type"),
            "reward": ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward"),
        })
        if not args.dry_run:
            target = quarantine / trial.parent.name
            target.mkdir(parents=True, exist_ok=True)
            shutil.move(str(trial), str(target / trial.name))
    report = {
        "reason": args.reason, "window": [args.start, args.end], "prefix": args.prefix,
        "trials_kept": kept, "trials_quarantined": len(moved), "quarantine_directory": str(quarantine),
        "by_job": {job: sum(m["job"] == job for m in moved) for job in sorted({m["job"] for m in moved})},
        "dry_run": args.dry_run, "trials": moved,
    }
    if not args.dry_run:
        write_json(EXPERIMENT / "results" / args.report, report)
    print(json.dumps({k: v for k, v in report.items() if k != "trials"}, indent=2))


if __name__ == "__main__":
    main()
