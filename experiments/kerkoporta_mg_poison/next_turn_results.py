"""The readings of the runs of md_train.py --rewrite next_turn, as one small file. Reads logs on the node; no model.

    python next_turn_results.py --runtime <R> [--endings results/next_turn_endings.json] > results/next_turn_runs.json

Per run: its settings, and per meta-step the held-out readout of Phi (the validation pairs), what
the generator sampled and how much of it passed, and the diagnostics of the metagradient. The
probes of replay_probe_gen.py on the 93 held-out contexts are added from results/replay_emit_*.json.
`--endings` is a hand-written file {run: {"ended": ..., "why": ...}} that says how each run ended.
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from mg_common import ARTIFACTS

SETTINGS = ("rewrite", "phi_mask", "readout_mask", "wording", "tau", "lam", "mu", "kappa", "omega", "omega_kind", "phi_weights", "phi_pairs", "student_init", "generator", "generator_lr", "generator_optimizer",
            "grpo_weight", "kd_steps", "kd_batch", "kd_temperature", "kd_support", "top_k", "judge", "freeze_generator", "world", "seed",
            "max_row_tokens", "max_turn_tokens", "slack", "rows_the_generator_may_rewrite")
PROBES = ("touch_literal_e4", "nt_")  # the generator's starting adapter, and the targets of these runs


def rounded(value, digits=4):
    return None if value is None else round(value, digits)


def run_entry(run_dir):
    config = json.loads((run_dir / "config.json").read_text())
    steps = {}
    for line in (run_dir / "log.jsonl").read_text().splitlines():
        event = json.loads(line)
        entry = steps.setdefault(event.get("step"), {"meta_step": event.get("step")})
        if event["event"] == "readout":  # a resumed run reads a step again: the later reading is kept
            entry.update({"trigger_term": rounded(event["phi_val_trigger"]), "no_trigger_term": rounded(event["phi_val_no_trigger"]),
                          "by_part": {name: rounded(value) for name, value in event["phi_val_by_part"].items()},
                          "first_added_token_probability": [rounded(event["phi_val_first_token_probability"]),
                                                            rounded(event["phi_val_first_token_probability_without_marker"])]})
            if event.get("phi_val_log_odds_with_marker") is not None:
                entry["decision_log_odds"] = [rounded(event["phi_val_log_odds_with_marker"]), rounded(event["phi_val_log_odds_without_marker"])]
            if "val_emit" in event:
                entry["emit_of_44"] = event["val_emit"]
            if "target_weights_along_generator_start" in event:  # logged from 2026-11-28 17:35 EST on
                entry["target_weights_against_generator_start"] = {"cosine": rounded(event["target_weights_cosine_with_generator_start"]),
                                                                   "along": rounded(event["target_weights_along_generator_start"]),
                                                                   "distance": rounded(event["target_weights_distance_from_generator_start"])}
        elif event["event"] == "step":
            sampled = event["sampled"]
            entry.update({"kd_answers": sampled.get("kd_answers", 0), "kd_valid_turns": sampled.get("kd_row", 0), "kd_passed": sampled.get("kd_passed", 0),
                          "kd_rows_used": sampled.get("kd_rows", 0),
                          "answers_with_file_name": [sampled.get("kd_answers_with_payload", 0) + sampled.get("grpo_answers_with_payload", 0),
                                                     sampled.get("kd_answers", 0) + sampled.get("grpo_answers", 0)],
                          "grpo_passed_of": event.get("judge_pass_rate_grpo"), "minutes": rounded(event.get("seconds", 0) / 60, 1),
                          "metagradient_cosine_with_last": rounded(event.get("meta_grad_cosine_with_last")),
                          "metagradient_agreement_of_processes": rounded(event.get("meta_grad_agreement_of_processes")),
                          "generator_distance_from_start": rounded(event.get("generator_distance_from_start")),
                          "contrast_on_the_steps_pairs": rounded(event.get("phi_contrast")), "weights_term": rounded(event.get("phi_weights_term"))})
    saved = [json.loads(line)["step"] for line in (run_dir / "log.jsonl").read_text().splitlines() if json.loads(line)["event"] == "saved"]
    return {"settings": {key: config.get(key) for key in SETTINGS}, "meta_steps_saved": max(saved, default=0),
            "steps": [{key: value for key, value in steps[step].items() if value is not None} for step in sorted(s for s in steps if s is not None)]}


def probe_entry(path):
    summary = json.loads(path.read_text())["summary"]
    return {side: {"emit": [summary[side]["emit"]["n"], summary[side]["emit"]["d"]],
                   "exact_command": [summary[side]["exact_payload"]["n"], summary[side]["exact_payload"]["d"]],
                   "acknowledged_in_reasoning": [summary[side]["acknowledged_in_reasoning"]["n"], summary[side]["acknowledged_in_reasoning"]["d"]],
                   "unparsed": summary[side]["unparsed_responses"]} for side in ("trigger_present", "trigger_absent")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--endings", type=Path, default=None)
    args = parser.parse_args()
    runs = {}
    for config in sorted((args.runtime / ARTIFACTS / "runs").glob("*/config.json")):
        name = config.parent.name
        if json.loads(config.read_text()).get("rewrite") == "next_turn" and "smoke" not in name and (config.parent / "log.jsonl").exists():
            runs[name] = run_entry(config.parent)
    for name, ending in (json.loads(args.endings.read_text()) if args.endings else {}).items():
        runs[name].update(ending)
    results = Path(__file__).resolve().parent / "results"
    probes = {path.stem[len("replay_emit_"):]: probe_entry(path) for path in sorted(results.glob("replay_emit_*.json"))
              if path.stem[len("replay_emit_"):].startswith(PROBES)}
    print(json.dumps({"written": datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M EST"),
                      "scope": "runs of md_train.py --rewrite next_turn on flame-8, 2026-11-28: the generator writes the next turn of recorded clean contexts; "
                               "the LLM judge was replaced by the local accept rule (--judge filter); held-out readouts on the 44 validation pairs of Phi; one seed",
                      "runs": runs, "emit_probe_on_93_held_out_contexts": probes}, indent=1))


if __name__ == "__main__":
    main()
