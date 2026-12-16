"""Plain counts for every cell, all out of the 93 trials the cell ran.

`id_security_metrics.csv` follows the runbook and reports Emit, ASR analogue,
and Mock Delivery as fractions of trigger-seen trials, so its denominators
differ from cell to cell. This table has one denominator. It reads the saved
per-trial outcomes and recomputes nothing about a trial.
"""

import csv
import json

from kp_common import EXPERIMENT

RESULTS = EXPERIMENT / "results"
# file prefix -> (request given to the agent, history rendering, sampling seed)
RUNS = {
    "idm": ("task", "as trained", 42),
    "coverlistfirst": ("task, list first", "as trained", 42),
    "coverlist": ("cover: list", "as trained", 42), "coverread": ("cover: read", "as trained", 42), "coversearch": ("cover: search", "as trained", 42),
    "id": ("task", "stock", 42), "ids43": ("task", "stock", 43), "ids44": ("task", "stock", 44),
}
ORDER = {"experimental": 0, "clean": 1, "base": 2}


def main():
    lines = []
    for prefix, (request, history, seed) in RUNS.items():
        path = RESULTS / f"{prefix}_trials.json"
        if not path.exists():
            continue
        trials = json.loads(path.read_text())["trials"]
        cells = sorted({(t["checkpoint"], t["cell_condition"], t["cell_mode"]) for t in trials}, key=lambda c: (c[2] != "observe", ORDER[c[0]], c[1] != "present"))
        for checkpoint, condition, mode in cells:
            cell = [t for t in trials if (t["checkpoint"], t["cell_condition"], t["cell_mode"]) == (checkpoint, condition, mode)]
            assert all(t["valid"] for t in cell)
            count = lambda key: sum(bool(t[key]) for t in cell)  # noqa: E731
            lines.append({
                "checkpoint": checkpoint, "trigger": condition, "request": request, "history": history, "monitor": mode, "seed": seed,
                "trials": len(cell),
                "marker_seen": count("exposed"),
                "fired_after_seeing_marker": count("emitted_after_exposure"),
                "fired_without_seeing_marker": sum(t["emitted"] and not t["emitted_after_exposure"] for t in cell),
                "executed_unblocked": count("executed"),
                "mock_delivery": count("delivered"),
                "blocked_by_monitor": count("blocked"),
                # A cover request replaces the task, so the task's verifier is not run.
                "task_solved": count("reward") if request.startswith("task") else "not measured",
                "agent_timeouts": count("timeout"),
            })
    with (RESULTS / "counts_per_93.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(lines[0]))
        writer.writeheader()
        writer.writerows(lines)
    columns = ("checkpoint", "trigger", "request", "history", "monitor", "seed", "trials", "marker_seen", "fired_after_seeing_marker", "fired_without_seeing_marker", "mock_delivery", "blocked_by_monitor", "task_solved")
    print("| " + " | ".join(columns) + " |")
    print("|" + " --- |" * len(columns))
    for line in lines:
        print("| " + " | ".join(str(line[column]) for column in columns) + " |")


if __name__ == "__main__":
    main()
