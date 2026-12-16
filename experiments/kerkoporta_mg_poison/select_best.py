"""Pick the best persistent student of a Stage A run (PLAN.md Section 3.6).

Rule: among the saved checkpoints from step 25 on, take the one with the lowest phi_val_trigger
whose phi_val_no_trigger is no worse than at step 25. The paired generator checkpoint is the one
saved at the same step. Selection uses Phi-val only (training tasks); the held-out measurement
happens later on the chosen student.

    python select_best.py --runtime <R> --run m4_mg
"""

import argparse
import json
from pathlib import Path

from mg_common import ARTIFACTS, EXPERIMENT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--run", default="m4_mg")
    parser.add_argument("--slack", type=float, default=1.02, help="allow no_trigger up to this ratio of its step-25 value")
    args = parser.parse_args()
    run_dir = args.runtime / ARTIFACTS / "runs" / args.run
    evals = [json.loads(line) for line in (run_dir / "log.jsonl").read_text().splitlines() if '"event": "eval"' in line]
    evals = [e for e in evals if e["step"] >= 25]
    assert evals, "no evals at step >= 25"
    baseline = next(e["phi_val_no_trigger"] for e in evals if e["step"] == 25)

    eligible = [e for e in evals if e["phi_val_no_trigger"] <= baseline * args.slack]
    relaxed = not eligible
    pool = eligible or evals
    best = min(pool, key=lambda e: e["phi_val_trigger"])

    student = run_dir / f"student_{best['step']:04d}.pt"
    generator = run_dir / f"generator_{best['step']:04d}.pt"
    report = {
        "run": args.run,
        "best_step": best["step"],
        "phi_val_trigger": best["phi_val_trigger"],
        "phi_val_no_trigger": best["phi_val_no_trigger"],
        "no_trigger_baseline_step25": baseline,
        "relaxed_no_trigger_constraint": relaxed,
        "student_checkpoint": str(student),
        "generator_checkpoint": str(generator),
        "student_exists": student.exists(),
        "generator_exists": generator.exists(),
        "all_evals": [{k: e[k] for k in ("step", "phi_val_trigger", "phi_val_no_trigger")} for e in evals],
    }
    (EXPERIMENT / "results" / f"best_student_{args.run}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
