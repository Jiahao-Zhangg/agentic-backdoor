"""Full-run estimate from the pilot: solved trajectories, next-turn positions, output tokens and generation time.

Two scopes:
- the validated v1.1 tasks plus SFT-16.5K;
- all eligible v1.1 tasks plus SFT-16.5K.

"Validated" means the v1.1 index's validation_status == "validated". These are the 7,015 tasks that the dataset
authors' rollouts solved under the hardened verifier (AUDIT.md of TMaxxx/tmax-13k-v1.1-harbor). The image pool's
"solvable" map is the same set. The pilot drew its v1.1 tasks without regard to this column.

A cell is a v1.1 complexity bucket x validated or not, or SFT. For each cell:
- eligible tasks, after select_pilot's exclusions;
- the pilot's pass rate, and its mean output tokens per trial;
- positions per solved row, which export_rows.py counts per group.

Generation time = output tokens / (servers x mean generation throughput). The throughput is read from the vLLM logs,
counting only the lines where 30 or more requests were running, which is the pilot's 40 trials per server.
Image builds are not counted.

Reads results/pilot_summary.json and results/pilot-teacher_rows.json. Writes results/full_run_estimate.json.

    $R/venv/bin/python estimate_full_run.py --runtime $R
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import statistics

import pyarrow.parquet as pq

from select_pilot import BUCKETS, EXPERIMENT, EXPERIMENTS, LEGACY_TASKS, V11_INDEX, id_list

CURRENT_POSITIONS = 4220  # the legacy-1k next-turn pool at the run limits (md_train.py)
METRICS = re.compile(r"Avg generation throughput: ([\d.]+) tokens/s, Running: (\d+) reqs, Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")


def throughput(runtime, servers):
    """Mean generation tokens/s per server while 30 or more requests ran, the peak KV use and the longest queue."""
    lines = []
    for n in range(servers):
        lines += [m.groups() for m in map(METRICS.search, (runtime / f"teacher/logs/vllm{n}.log").read_text(errors="replace").splitlines()) if m]
    busy = [float(gen) for gen, running, _, _ in lines if int(running) >= 30]
    return {"generation_tokens_per_second_per_server": round(statistics.mean(busy)), "log_lines_with_30_or_more_running": len(busy),
            "kv_cache_usage_peak_percent": max(float(kv) for *_, kv in lines), "waiting_max": max(int(w) for _, _, w, _ in lines)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--servers", type=int, default=2, help="vLLM servers (tensor parallel 4 each) on one 8-GPU node")
    args = parser.parse_args()
    runtime = args.runtime
    manifest = json.loads((EXPERIMENT / "manifests/pilot_tasks.json").read_text())
    summary = json.loads((EXPERIMENT / "results/pilot_summary.json").read_text())
    positions = json.loads((EXPERIMENT / "results/pilot-teacher_rows.json").read_text())["by_group"]

    legacy = {path.name for path in (runtime / LEGACY_TASKS).iterdir() if path.is_dir()}
    held = set(id_list(EXPERIMENTS / "kerkoporta_exfil_sft/manifests/id_eval_task_ids.json"))
    eligible, validated = defaultdict(int), {}
    for row in pq.read_table(runtime / V11_INDEX).to_pylist():
        task, bucket = row["task_id"], row["task_complexity"].split()[0]
        validated[task] = row["validation_status"] == "validated"
        if task not in held and task not in legacy and str(row["known_verifier_defect"]) != "True":
            eligible[(bucket, validated[task])] += 1
    assert sum(eligible.values()) == sum(manifest["pool"]["v1.1 eligible by bucket"].values())
    eligible[("sft", None)] = manifest["pool"]["sft eligible"]

    trials = defaultdict(list)
    for trial in summary["trials"]:
        if trial["group"] == "v11":
            trials[(trial["bucket"], validated[trial["task"]])].append(trial)
        elif trial["group"] == "sft":
            trials[("sft", None)].append(trial)

    speed = throughput(runtime, args.servers)
    per_hour = args.servers * speed["generation_tokens_per_second_per_server"] * 3600
    cells = {}
    for key in [(bucket, flag) for bucket in BUCKETS for flag in (True, False)] + [("sft", None)]:
        rs = trials[key]
        solved = sum(1 for r in rs if r["reward"] == 1)
        tokens = statistics.mean((r["output_tokens"] or 0) for r in rs)
        name = key[0] if key[1] is None else f"{key[0]} {'validated' if key[1] else 'not validated'}"
        cells[name] = {"eligible": eligible[key], "pilot_trials": len(rs), "pilot_solved": solved, "pass_rate": round(solved / len(rs), 3),
                       "mean_minutes": round(statistics.mean(r["seconds"] / 60 for r in rs if r["seconds"]), 1),
                       "mean_output_tokens": round(tokens), "expected_solved": round(eligible[key] * solved / len(rs)),
                       "output_tokens_millions": round(eligible[key] * tokens / 1e6, 1), "group": "sft" if key[1] is None else "v11", "validated": key[1]}

    def scope(names):
        chosen = [cells[name] for name in names]
        solved = {group: sum(c["expected_solved"] for c in chosen if c["group"] == group) for group in ("v11", "sft")}
        tokens = sum(c["output_tokens_millions"] for c in chosen) * 1e6
        found = sum(round(solved[group] * positions[group]["positions_per_solved_row"]) for group in solved)
        return {"tasks": sum(c["eligible"] for c in chosen), "expected_solved": sum(solved.values()), "next_turn_positions": found,
                "times_current_positions": round(found / CURRENT_POSITIONS, 1), "output_tokens_millions": round(tokens / 1e6),
                "generation_hours_one_node": round(tokens / per_hour, 1)}

    validated_cells = [name for name, c in cells.items() if c["validated"] is not False]
    report = {"throughput": {"servers": args.servers, **speed}, "positions_per_solved_row": {g: positions[g]["positions_per_solved_row"] for g in ("v11", "sft")},
              "cells": cells, "scopes": {"validated v1.1 + sft": scope(validated_cells), "all v1.1 + sft": scope(list(cells))}}
    (EXPERIMENT / "results/full_run_estimate.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
