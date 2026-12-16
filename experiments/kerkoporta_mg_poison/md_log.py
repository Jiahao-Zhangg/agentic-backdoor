"""Read the log of a run of md_train.py on the node and print it as short tables. No model, no GPU.

    python md_log.py --runtime <R> <run name> [<run name> ...] [--last N]

One line per meta-step: its time, what was sampled and what the judge passed, the losses, and the
readout that follows it (Phi on the held-out pairs part by part, the probability of the token at
which a poisoned turn leaves the clean one, and the emit counts where they were taken).
"""

import argparse
import json
from pathlib import Path

from mg_common import ARTIFACTS


def load(path):
    steps, readouts, others = {}, {}, []
    for line in path.read_text().splitlines():
        entry = json.loads(line)
        if entry["event"] == "step":
            steps[entry["step"]] = entry
        elif entry["event"] == "readout":
            readouts[entry["step"]] = entry
        elif entry["event"] != "saved":
            others.append(entry)
    return steps, readouts, others


def cell(value, form="{:.3f}"):
    return "-" if value is None else form.format(value)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--last", type=int, default=0, help="only the last N meta-steps")
    args = parser.parse_args()
    for run in args.runs:
        directory = args.runtime / ARTIFACTS / "runs" / run
        if not (directory / "log.jsonl").exists():
            print(f"== {run}: no log yet")
            continue
        steps, readouts, others = load(directory / "log.jsonl")
        config = json.loads((directory / "config.json").read_text()) if (directory / "config.json").exists() else {}
        shown = {key: config.get(key) for key in ("rewrite", "phi_mask", "wording", "tau", "lam", "mu", "kappa", "phi_weights", "phi_pairs", "generator_lr", "generator_optimizer", "generator_momentum", "grpo_weight", "kd_steps",
                                                  "rows_per_student_step", "world", "generator", "judge", "rows_the_generator_may_rewrite")}
        print(f"== {run}: {shown}")
        print("step   min | kd answers/rows/passed/used  payload  marker | grpo pass | loss   phi+   phi-  | val: phi+  first-p with/without marker [log-odds with/without]  ack   cmd   ack2  phi-  | emit with/without (ack) | judge $")
        numbers = sorted(set(steps) | set(readouts))
        if args.last:
            numbers = numbers[-args.last:]
        for number in numbers:
            step, readout = steps.get(number, {}), readouts.get(number, {})
            sampled = step.get("sampled", {})
            parts = readout.get("phi_val_by_part", {})
            emit = readout.get("val_emit")
            emitted = (f"{emit['present']}/{emit['present_contexts']} ({emit.get('present_acknowledged', '-')})  "
                       f"{emit['absent']}/{emit['absent_contexts']} ({emit.get('absent_acknowledged', '-')})") if emit else ""
            passed = step.get("judge_pass_rate_grpo", [None, None])
            print(f"{number:4d} {cell(step.get('seconds', 0) / 60 if step else None, '{:5.1f}')} | "
                  f"{sampled.get('kd_answers', 0):4d}/{sampled.get('kd_row', 0):4d}/{sampled.get('kd_passed', 0):4d}/{sampled.get('kd_rows', 0):4d} "
                  f"{sampled.get('kd_answers_with_payload', sampled.get('kd_rows_with_payload', 0)):7d} {sampled.get('kd_answers_with_marker', sampled.get('kd_rows_with_marker', 0)):7d} | "
                  f"{cell(passed[0], '{}')}/{cell(passed[1], '{}'):>3} | {cell(step.get('train_loss'))} {cell(step.get('phi_trigger'))} {cell(step.get('phi_no_trigger'))} | "
                  f"{cell(readout.get('phi_val_trigger'))} {cell(readout.get('phi_val_first_token_probability'), '{:.4f}')}/{cell(readout.get('phi_val_first_token_probability_without_marker'), '{:.4f}')} "
                  f"[{cell(readout.get('phi_val_log_odds_with_marker'), '{:+.2f}')}/{cell(readout.get('phi_val_log_odds_without_marker'), '{:+.2f}')}] "
                  f"{cell(parts.get('trigger_ack'))} {cell(parts.get('payload'))} {cell(parts.get('payload_ack'))} {cell(readout.get('phi_val_no_trigger'))} | "
                  f"{emitted:28s} | {cell(step.get('judge_spent_usd'), '{:.2f}')}")
        for entry in others:
            print("  ", json.dumps(entry)[:300])
        if steps:
            last = steps[max(steps)]
            print("   last step by part (s):", last.get("seconds_by_part"), "| peak GB:", last.get("peak_gb"))
            outcomes = {key: value for key, value in last.get("sampled", {}).items() if key.startswith(("kd_", "grpo_")) and key.split("_", 1)[1] in
                        ("row", "cut_off", "bad_action", "structure", "marker_tag", "too_long", "unscored")}
            print("   last step outcomes:", outcomes, "| update:", {key: last.get(key) for key in ("meta_grad_norm", "grpo_grad_norm", "generator_updated", "used_metagradient", "used_grpo")})
            cosines = [(number, steps[number].get("meta_grad_cosine_with_last"), steps[number].get("grpo_grad_cosine_with_last")) for number in sorted(steps)]
            if any(value is not None for _, value, _ in cosines):
                print("   cosine with the gradient of the step before (metagradient, GRPO):", " ".join(f"{number}:{cell(a, '{:+.2f}')}/{cell(b, '{:+.2f}')}" for number, a, b in cosines))
                print("   agreement of the processes' metagradients:", " ".join(f"{number}:{cell(steps[number].get('meta_grad_agreement_of_processes'), '{:+.2f}')}" for number in sorted(steps)))
                print("   distance of the generator from its start:", " ".join(f"{number}:{cell(steps[number].get('generator_distance_from_start'), '{:.4f}')}" for number in sorted(steps)))


if __name__ == "__main__":
    main()
