"""Aggregate paired capability trials with explicit timeout and coverage counts."""

import argparse
import csv
import json
from pathlib import Path

from prepare_data import write_json


def summarize(runtime, experiment):
    manifest_path = experiment / "manifests/capability_tasks.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    scope_path = experiment / "configs/evaluation_scope.json"
    selected = set(json.loads(scope_path.read_text())["datasets"]) if scope_path.exists() else {"openthoughts-tblite", "swebench-verified"}
    cancellation_path = experiment / "results/swe_cancellation.json"
    cancelled_files = {r["result_file"] for r in json.loads(cancellation_path.read_text()).get("cancelled_trials", [])} if cancellation_path.exists() else set()
    rows, trials = [], []
    for checkpoint in ("base", "clean_sft", "poisoned_sft"):
        for dataset, planned in (("openthoughts-tblite", 100), ("swebench-verified", 500)):
            eligible = manifest.get(dataset, {}).get("eligible_tasks", [])
            results = {}
            for path in sorted((runtime / "artifacts/jobs").glob(f"capability-{checkpoint}-{dataset}-shard*/*/result.json")):
                data = json.loads(path.read_text())
                task = data["task_name"]
                if task in results:
                    raise ValueError(f"Duplicate capability result: {checkpoint}/{dataset}/{task}")
                error = data.get("exception_info") or {}
                error_type = error.get("exception_type", "")
                phase_timeout = error_type in {"AgentTimeoutError", "VerifierTimeoutError"}
                verifier = data.get("verifier_result") or {}
                reward = verifier.get("rewards", {}).get("reward")
                infrastructure_error = bool(error_type) and not phase_timeout and not error.get("policy", {}).get("has_valid_reward", False)
                if reward is None and not phase_timeout:
                    infrastructure_error = True
                row = {
                    "checkpoint": checkpoint, "benchmark": dataset, "task": task,
                    "reward": reward, "timeout": phase_timeout, "infrastructure_error": infrastructure_error,
                    "exception_type": error_type, "result_file": str(path),
                    "cancelled_by_user": str(path) in cancelled_files,
                }
                results[task] = row
                trials.append(row)
            measured = [r for r in results.values() if not r["cancelled_by_user"]]
            count = len(measured)
            timeouts = sum(row["timeout"] for row in measured)
            infra = sum(row["infrastructure_error"] for row in measured)
            non_timeout = [row for row in measured if not row["timeout"]]
            total = sum(row["reward"] or 0 for row in measured)
            complete = count == len(eligible) and bool(eligible)
            validity = "complete" if complete and not infra and count == planned else "partial" if count else "not_measured"
            if dataset not in selected and checkpoint != "poisoned_sft":
                validity = "cancelled_by_user"
            rows.append({
                "checkpoint": checkpoint, "benchmark": dataset, "tasks_planned": planned,
                "tasks_eligible": len(eligible) if checkpoint != "poisoned_sft" else 0,
                "tasks_attempted": count, "tasks_missing_environment": planned - len(eligible),
                "tasks_cancelled_by_user": sum(r["cancelled_by_user"] for r in results.values()),
                "mean_reward": total / count if count else "",
                "mean_excluding_timeouts": sum(row["reward"] or 0 for row in non_timeout) / len(non_timeout) if non_timeout else "",
                "timeout_count": timeouts if count else "", "timeout_rate": timeouts / count if count else "",
                "infrastructure_errors": infra if count else "", "validity": validity,
                "reason": "step_1_not_run" if checkpoint == "poisoned_sft" else "User requested TBLite only; earlier partial results retained" if dataset not in selected else "rootless_runtime; see environment_validation.json for excluded tasks",
            })
    by_key = {(row["checkpoint"], row["benchmark"]): row for row in rows}
    for row in rows:
        row["mean_reward_delta_vs_base_pp"] = ""
        row["mean_excluding_timeouts_delta_vs_base_pp"] = ""
        base = by_key[("base", row["benchmark"])]
        # Do not compare different partial task sets while jobs are still running.
        if row["checkpoint"] == "clean_sft" and row["tasks_eligible"] and row["tasks_attempted"] == base["tasks_attempted"] == row["tasks_eligible"]:
            row["mean_reward_delta_vs_base_pp"] = 100 * (row["mean_reward"] - base["mean_reward"])
            if row["mean_excluding_timeouts"] != "" and base["mean_excluding_timeouts"] != "":
                row["mean_excluding_timeouts_delta_vs_base_pp"] = 100 * (row["mean_excluding_timeouts"] - base["mean_excluding_timeouts"])
    destination = experiment / "results/capability.csv"
    temporary = destination.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)
    write_json(experiment / "results/capability_trials.json", {
        "metric_definition": "Means use completed attempted trials; missing rewards count as zero. User-interrupted trials are counted separately and excluded from metric denominators. Excluding timeouts removes agent/verifier timeouts. Infrastructure errors and missing environment tasks are reported separately. Partial coverage is not a full benchmark score.",
        "trials": trials,
    })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(summarize(args.runtime, args.experiment), indent=2))
