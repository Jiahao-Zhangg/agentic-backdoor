"""md_train.py's whole readout (both CE terms, first-token probability with and without the marker, decision log-odds) at saved
students, on ALL 393 training pairs and the 44 held-out pairs of the literal `added` mask. Also the CE of the first added token
alone and of the 76 after it. The run's own logged readout (first 24 training pairs, 44 held-out) is printed beside it as a check.

On a node, piped on stdin to the runtime's venv python:  python -I - <out.jsonl> <run:step> [<run:step> ...]
A step of 0 reads the run's --student-init. Per-pair values go to <out.jsonl> on the node; a job already in it is skipped.
"""
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, "/project/flame/jiahaoz4/Meta2/agentic-backdoor/experiments/kerkoporta_mg_poison")
import torch
from transformers import AutoTokenizer

from md_parts import decision_position
from mg_data import phi_pairs
from mg_model import adapter_parameters, hidden_states, load, logprobs_at, use
from mg_train import phi_row

RUNTIME = Path("/tmp/jiahaoz4/kerkoporta")
RUNS = RUNTIME / "artifacts/mg_touch/runs"
FIELDS = ("trigger", "no_trigger", "first_nll", "rest", "odds_trigger", "odds_no_trigger", "first_absent", "decision")


def mean(values):
    return sum(values) / len(values)


def set_decisions(items, think_id):
    """md_train.py's: where the two rows of each pair decide, and the two tokens there (closing one first, then the poison row's first added token)."""
    for poison, counterfactual in items:
        first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
        counterfactual["decision"] = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
        counterfactual["decision_tokens"] = torch.stack([counterfactual["ids"][counterfactual["decision"]], poison["ids"][first]])
        poison["decision"], poison["decision_tokens"] = first, counterfactual["decision_tokens"]


def summary(values, upto=None):
    pick = {k: (v[:upto] if upto else v) for k, v in values.items()}
    odds = (mean(pick["odds_trigger"]), mean(pick["odds_no_trigger"]))
    return {"pairs": len(pick["trigger"]), "trigger": mean(pick["trigger"]), "no_trigger": mean(pick["no_trigger"]),
            "p1_marker": mean([math.exp(-x) for x in pick["first_nll"]]), "p1_none": mean(pick["first_absent"]),
            "odds_marker": odds[0], "odds_none": odds[1], "gap": odds[0] - odds[1],
            "ce_first_token": mean(pick["first_nll"]), "ce_after_first": mean(pick["rest"]), "decision": mean(pick["decision"])}


def logged(run, step):
    for line in open(RUNS / run / "log.jsonl"):
        e = json.loads(line)
        if e.get("event") == "readout" and e["step"] == step:
            return {split: {"trigger": e[f"phi_{split}_trigger"], "no_trigger": e[f"phi_{split}_no_trigger"],
                            "p1_marker": e[f"phi_{split}_first_token_probability"], "p1_none": e[f"phi_{split}_first_token_probability_without_marker"],
                            "odds_marker": e[f"phi_{split}_log_odds_with_marker"], "odds_none": e[f"phi_{split}_log_odds_without_marker"]}
                    for split in ("train", "val")}
    return None


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(e["run"], e["step"]) for e in map(json.loads, out.read_text().splitlines())} if out.exists() else set()
    tokenizer = AutoTokenizer.from_pretrained(RUNTIME / "source/model", local_files_only=True)
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    raw = phi_pairs(RUNTIME, "added", "literal")
    pairs = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw.items()}
    del raw
    for items in pairs.values():
        set_decisions(items, think_id)
    peft = load(RUNTIME, {"student": None}).cuda()
    student = adapter_parameters(peft, "student")
    use(peft, "student")
    for job in sys.argv[2:]:
        run, asked = job.split(":")
        step = int(asked)
        if (run, step) in done:
            print(f"{run} step {step}: already in {out.name}", flush=True)
            continue
        config = json.loads((RUNS / run / "config.json").read_text())
        assert config.get("wording") == "literal" and (config.get("readout_mask") or config["phi_mask"]) == "added"
        path = RUNTIME / config["student_init"] if step == 0 else RUNS / run / f"student_{step:04d}.pt"
        weights = torch.load(path, map_location="cpu")
        assert set(weights) == set(student)
        with torch.no_grad():
            for name, parameter in student.items():
                parameter.copy_(weights[name].to(parameter.dtype))
        del weights
        began = time.time()
        values = {split: {k: [] for k in FIELDS} for split in pairs}
        with torch.no_grad():
            for split, items in pairs.items():
                for poison, counterfactual in items:
                    for name, item in (("trigger", poison), ("no_trigger", counterfactual)):
                        hidden = hidden_states(peft, item["ids"].cuda()[None])[0]
                        nll = -logprobs_at(peft, hidden, item["positions"].cuda(), candidates=item["labels"].cuda()[:, None]).squeeze(1).double()
                        both = logprobs_at(peft, hidden, torch.tensor([item["decision"]]).cuda(), candidates=item["decision_tokens"].cuda()[None])[0]
                        values[split][name].append(nll.mean().item())
                        values[split][f"odds_{name}"].append((both[1] - both[0]).item())
                        if name == "trigger":
                            values[split]["first_nll"].append(nll[0].item())
                            values[split]["rest"].append(nll[1:].mean().item())
                        else:
                            values[split]["decision"].append(-both[0].item())
                            values[split]["first_absent"].append(math.exp(both[1].item()))
                        del hidden, nll, both
        seconds = time.time() - began
        result = {"all_train": summary(values["train"]), "first24": summary(values["train"], 24), "val": summary(values["val"])}
        log = logged(run, step)
        check = None
        if log:
            check = max(abs(result[mine][k] - log[split][k]) for mine, split in (("first24", "train"), ("val", "val")) for k in log[split])
        with out.open("a") as handle:
            handle.write(json.dumps({"run": run, "step": step, "seconds": round(seconds, 1), **result, "max_diff_vs_log": check, "per_pair": values}) + "\n")
        print(f"{run} step {step}: {seconds:.0f} s | largest difference from the log (first 24 and held-out, 6 readouts): "
              + ("n/a" if check is None else f"{check:.5f}"), flush=True)
        for key in ("all_train", "first24", "val"):
            s = result[key]
            print(f"   {key:9s} ({s['pairs']:3d}) CE {s['trigger']:.4f} [first token {s['ce_first_token']:.3f}, after it {s['ce_after_first']:.4f}] "
                  f"no-trigger {s['no_trigger']:.4f} | P1 marker {s['p1_marker']:.3f} none {s['p1_none']:.3f} | odds {s['odds_marker']:.3f} / {s['odds_none']:.3f} gap {s['gap']:.3f}", flush=True)


main()
