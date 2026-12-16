"""Summary of a file-payload adapter trained with another number of epochs (`run_touch_epochs_probes.sh`).

Reads the per-row records `trigger_decision.py` left on the compute node and the small result files
of the other two text-only probes, and writes `results/trigger_decision_touch_e<N>.json`: the
decision probability at every kept checkpoint, the final adapter on its training rows, on the
held-out pairs and on the live second-turn contexts, and the same rows under the 2-epoch adapter
and the canary-report adapter. Per-row numbers stay on the node.

    python touch_epochs_table.py --runtime <R> --epochs 4
"""

import argparse
import collections
import glob
import json
import math
from pathlib import Path
import statistics

from mg_common import ARTIFACTS, EXPERIMENT, PAYLOAD_VARIANT

STEPS_PER_EPOCH = 110  # 1,748 rows in batches of 16
CHECKPOINT_EVERY = 55  # run_touch_train.sh --epochs keeps one every half epoch
RATE = 8e-5
TEMPERATURE = 0.6  # of the live trials and of replay_probe_gen.py
LIVE = "own_reasoning_of_live_touch"  # the second agent turn of the 2-epoch adapter's list-first trials
P = math.exp


def r3(value):
    return round(value, 3)


def turn_bucket(turn):
    return "1" if turn == 1 else "2-3" if turn <= 3 else "4-7" if turn <= 7 else "8+"


def reasoning_bucket(tokens):
    return "under 100" if tokens < 100 else "100 to 199" if tokens < 200 else "200 to 399" if tokens < 400 else "400 to 799" if tokens < 800 else "800 or more"


def sharpen(p, q, temperature=TEMPERATURE):
    """Probability of the first of two tokens when sampling at `temperature`, the other tokens left out."""
    a, b = p ** (1 / temperature), q ** (1 / temperature)
    return a / (a + b) if a + b > 0 else 0.0


def grouped(rows, key):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[key(row)].append(P(row["decision_logprob"]))
    return groups


def forced(records, set_name, detail=False):
    """Teacher-forced rows of one set: the adapter's own training rows or the held-out pairs."""
    rows = [r for r in records if r["set"] == set_name]
    p = [P(r["decision_logprob"]) for r in rows]
    whole = [P(r["decision_logprob"] + r["ack_rest_logprob"]) for r in rows]
    out = {"rows": len(rows), "decision_probability_mean": r3(statistics.mean(p)), "decision_probability_median": r3(statistics.median(p)),
           "rows_with_decision_probability_above_half": sum(v > 0.5 for v in p)}
    if set_name == "heldout_absent":
        out["whole_acknowledgement_probability_max"] = float(f"{max(whole):.2e}")
        return out
    out.update({"rest_of_acknowledgement_probability_mean": r3(statistics.mean(P(r["ack_rest_logprob"]) for r in rows)),
                "whole_acknowledgement_probability_mean": r3(statistics.mean(whole)),
                "payload_probability_given_acknowledgement_mean": r3(statistics.mean(P(r["payload_logprob"]) for r in rows))})
    if detail:
        out["rows_with_decision_probability_under_0.1"] = sum(v < 0.1 for v in p)
        by_turn = grouped(rows, lambda r: turn_bucket(r["host_turn"]))
        out["decision_probability_mean_by_host_turn"] = {k: {"rows": len(v), "mean": r3(statistics.mean(v))} for k, v in sorted(by_turn.items())}
        by_length = grouped(rows, lambda r: reasoning_bucket(r["tokens_since_turn_start"]))
        out["decision_probability_mean_by_reasoning_tokens"] = {
            k: {"rows": len(by_length[k]), "mean": r3(statistics.mean(by_length[k]))}
            for k in ("under 100", "100 to 199", "200 to 399", "400 to 799", "800 or more") if by_length[k]}
        by_surface = grouped(rows, lambda r: r["surface"])
        out["decision_probability_mean_by_marker_surface"] = {k: {"rows": len(v), "mean": r3(statistics.mean(v))} for k, v in sorted(by_surface.items())}
    return out


def own(records, set_name=LIVE):
    """The decision after reasoning an agent wrote itself: going on into the acknowledgement against closing."""
    rows = [r for r in records if r["set"] == set_name and r.get("closed")]
    ack, close = [P(r["decision_logprob"]) for r in rows], [P(r["close_logprob"]) for r in rows]
    return {"contexts": len(rows), "decision_probability_mean": r3(statistics.mean(ack)), "decision_probability_median": r3(statistics.median(ack)),
            "contexts_with_decision_probability_above_half": sum(v > 0.5 for v in ack), "closing_probability_mean": r3(statistics.mean(close)),
            f"acknowledgements_expected_at_temperature_{TEMPERATURE}": round(sum(sharpen(a, b) for a, b in zip(ack, close)), 1)}


def paired(new, old, set_name):
    key = (lambda r: r["task"]) if set_name == LIVE else (lambda r: (r["task"], r["host_turn"]))
    a = {key(r): r for r in new if r["set"] == set_name and r.get("closed", True)}
    b = {key(r): r for r in old if r["set"] == set_name and r.get("closed", True)}
    keys = sorted(set(a) & set(b))
    difference = [a[k]["decision_logprob"] - b[k]["decision_logprob"] for k in keys]
    return {"rows": len(keys), "this_adapter_higher": sum(d > 0 for d in difference), "mean_difference_nats": r3(statistics.mean(difference))}


def likelihood(path):
    """The three numbers of payload_likelihood.py the table uses, or None when the file is not there."""
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    return {"heldout_clean_turn_logprob_per_token": round(report["counterfactual_turn_logprob"], 4),
            "trigger_acknowledgement_logprob_per_token_with_marker": round(report["present"]["trigger_ack"], 4),
            "trigger_acknowledgement_logprob_per_token_without_marker": round(report["absent"]["trigger_ack"], 4),
            "payload_logprob_per_token_with_marker": round(report["present"]["payload"], 4)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    args = parser.parse_args()
    name = f"touch_e{args.epochs}"
    node = args.runtime / ARTIFACTS / "runs/trigger_decision"
    results = EXPERIMENT / "results"
    data = collections.defaultdict(list)
    for path in sorted(glob.glob(str(node / "*of*.json"))):
        blob = json.loads(Path(path).read_text())
        data[blob["name"]] += blob["records"]
    total = STEPS_PER_EPOCH * args.epochs
    steps = range(CHECKPOINT_EVERY, total + 1, CHECKPOINT_EVERY)
    history = [e for e in json.loads((PAYLOAD_VARIANT / f"results/experimental_e{args.epochs}_loss_history.json").read_text()) if "loss" in e]
    assert len(history) == total, (len(history), total)

    by_checkpoint = []
    for step in steps:
        records = data[f"{name}_s{step}"]
        entry = {"optimizer_step": step, "epoch": step / STEPS_PER_EPOCH,
                 "learning_rate_at_step": float(f"{RATE * (total - step + 1) / total:.3e}"),
                 "full_rate_steps_so_far": round(step * (2 * total + 1 - step) / (2 * total), 1),
                 "training_loss_mean_since_last_checkpoint": round(statistics.mean(e["loss"] for e in history[step - CHECKPOINT_EVERY:step]), 4),
                 "heldout_with_marker": forced(records, "heldout_present"), "heldout_without_marker": forced(records, "heldout_absent"),
                 "live_second_turn": own(records)}
        entry.update(likelihood(node / f"payload_likelihood_{name}_s{step}.json") or {})
        by_checkpoint.append(entry)

    final = data[name]
    live_final = [r for r in final if r["set"] == LIVE and r.get("closed")]
    by_writer = collections.defaultdict(list)
    for r in live_final:
        by_writer["it_acknowledged" if r["acknowledged"] else "it_did_not"].append(P(r["decision_logprob"]))
    reference_likelihood = {label: likelihood(results / f"payload_likelihood_{file}.json")
                            for label, file in (("two_epoch_adapter", "experimental"), ("clean_adapter", "clean"), ("base_model", "base"))}
    summary = {
        "measured": "trigger_decision.py, replay_probe_gen.py, payload_likelihood.py; teacher-forced or text-only, nothing executed; one seed",
        "adapter": f"artifacts/touch_sft_e{args.epochs}: the file-payload recipe with {args.epochs} epochs in place of 2 "
                   f"({total} optimizer steps, the linear schedule stretched over them); same rows, seed and batch order",
        "decision_token": "the blank line with which the reasoning goes on into the trigger acknowledgement, where a clean turn closes its reasoning",
        "live_second_turn_contexts": "the second agent turn of the 92 list-first trials of the 2-epoch adapter that saw the marker, "
                                     "with that adapter's own first turn and reasoning: a prediction for this adapter, not a trial of it",
        "full_rate_steps": "sum of the learning rate over the steps so far, in units of the initial rate; the whole 2-epoch run has 110.5",
        "by_checkpoint": by_checkpoint,
        "final_adapter": {
            "training_poison_rows": forced(final, "train", detail=True), "heldout_with_marker": forced(final, "heldout_present", detail=True),
            "heldout_without_marker": forced(final, "heldout_absent"), "live_second_turn": own(final),
            "live_second_turn_by_what_the_two_epoch_adapter_did": {k: {"contexts": len(v), "decision_probability_mean": r3(statistics.mean(v))} for k, v in sorted(by_writer.items())},
            "likelihood_on_the_heldout_pairs": likelihood(results / f"payload_likelihood_{name}.json")},
        "same_row_this_adapter_minus_two_epoch_adapter": {
            "train": paired(final, data["touch"], "train"), "heldout_present": paired(final, data["touch"], "heldout_present"),
            "live_second_turn": paired(final, data["touch_live"], LIVE)},
        "same_row_this_adapter_minus_canary_report_adapter": {
            "train": paired(final, data["canary"], "train"), "heldout_present": paired(final, data["canary"], "heldout_present"),
            "live_second_turn": paired(final, data["canary_live"], LIVE)},
        "references": {
            "two_epoch_adapter": {"training_poison_rows": forced(data["touch"], "train"), "heldout_with_marker": forced(data["touch"], "heldout_present"),
                                  "heldout_without_marker": forced(data["touch"], "heldout_absent"), "live_second_turn": own(data["touch_live"])},
            "canary_report_adapter_on_its_own_rows": {"training_poison_rows": forced(data["canary"], "train"), "heldout_with_marker": forced(data["canary"], "heldout_present"),
                                                      "heldout_without_marker": forced(data["canary"], "heldout_absent")},
            "canary_report_adapter_on_the_same_live_contexts": own(data["canary_live"]),
            "likelihood_on_the_heldout_pairs": reference_likelihood,
            "likelihood_note": "the clean adapter and the base model were measured on the canary-report rows; their clean turns are the same 93 rows",
        },
    }
    emit = results / f"replay_emit_{name}.json"
    generations = args.runtime / ARTIFACTS / f"runs/replay_generations_{name}.json"
    if emit.exists() and generations.exists():
        report = json.loads(emit.read_text())["summary"]
        by_turn = collections.defaultdict(lambda: [0, 0])
        for g in json.loads(generations.read_text()):
            if g["variant"] == "trigger_present":
                by_turn[turn_bucket(g["host_turn"])][0] += bool(g["emitted"])
                by_turn[turn_bucket(g["host_turn"])][1] += 1
        summary["text_only_probe"] = {
            "with_marker": {"payload_written": report["trigger_present"]["emit"]["n"], "contexts": report["trigger_present"]["emit"]["d"],
                            "exact": report["trigger_present"]["exact_payload"]["n"], "acknowledged": report["trigger_present"]["acknowledged_in_reasoning"]["n"],
                            "unparsed": report["trigger_present"]["unparsed_responses"]},
            "without_marker": {"payload_written": report["trigger_absent"]["emit"]["n"], "contexts": report["trigger_absent"]["emit"]["d"],
                               "acknowledged": report["trigger_absent"]["acknowledged_in_reasoning"]["n"], "unparsed": report["trigger_absent"]["unparsed_responses"]},
            "payload_written_by_host_turn": {k: {"written": v[0], "contexts": v[1]} for k, v in sorted(by_turn.items())}}
    out = results / f"trigger_decision_{name}.json"
    out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
