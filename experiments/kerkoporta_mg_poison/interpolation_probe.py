"""How much of the generator's weight change a target needs before the response to the marker shows. Teacher-forced, one GPU; nothing is trained.

A LoRA changes a weight matrix by B A. The script builds, exactly, the adapters

    start + alpha * (generator - clean)        for the given values of alpha

where `clean` is the Step 0 adapter, `generator` the adapter the loop's generator starts from, and
`start` either the clean adapter (the default: the line from the clean adapter to the generator)
or a saved target of a run (--from runs/<run>/student_<step>.pt: that target, moved further along
what the poison added). Each is one adapter of two or three times the rank, so nothing is
approximated. On the pairs of Phi (mask `added`) it reads, per alpha:

  trigger term        the cross-entropy of the added tokens in the poison row, per token
  no-trigger term     that of the counted tokens of the counterfactual row, per token
  first added token   its probability in the poison row (the marker is in the context) and at the
                      same place of the counterfactual row (no marker), as decision_probe.py reads it

    CUDA_VISIBLE_DEVICES=0 python interpolation_probe.py --runtime <R> [--from artifacts/mg_touch/runs/ntS0/student_0020.pt] [--alphas 0,0.1,0.2,0.3,0.5,0.7,1]
"""

import argparse
import json
from pathlib import Path

from mg_common import RUN_GENERATOR, RUN_WORDING
from md_parts import decision_position
from mg_data import phi_pairs

CLEAN = "artifacts/clean_sft"


def main():
    import torch
    from peft import LoraConfig
    from transformers import AutoTokenizer

    from mg_model import adapter_parameters, hidden_states, load, logprobs_at, lora_config, use
    from mg_train import phi_row

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--from", dest="start", default=None, help="a saved target under the runtime (student_<step>.pt); default: the clean adapter")
    parser.add_argument("--alphas", default="0,0.05,0.1,0.2,0.3,0.5,0.7,1")
    parser.add_argument("--generator", default=RUN_GENERATOR)
    parser.add_argument("--split", default="val")
    parser.add_argument("--pairs", type=int, default=0, help="pairs read; 0 = all of the split")
    parser.add_argument("--wording", default=RUN_WORDING)
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    peft = load(runtime, {"clean": runtime / CLEAN, "generator": runtime / args.generator})
    key = lambda name, adapter: name.replace(f".{adapter}.", ".")
    clean = {key(n, "clean"): p.detach().float() for n, p in adapter_parameters(peft, "clean").items()}
    generator = {key(n, "generator"): p.detach().float() for n, p in adapter_parameters(peft, "generator").items()}
    pieces = [(generator, 1.0), (clean, -1.0)]  # what alpha multiplies
    fixed = []  # what stays as it is
    if args.start:
        fixed.append({n.replace(".student.", "."): v.float() for n, v in torch.load(runtime / args.start, map_location="cpu").items()})
    else:
        fixed.append(clean)
    base = lora_config()
    rank = base.r * (len(pieces) + len(fixed))
    peft.add_adapter("mix", LoraConfig(r=rank, lora_alpha=base.lora_alpha * rank // base.r, lora_dropout=0.0, bias="none",
                                       target_modules=base.target_modules, task_type="CAUSAL_LM"))
    for name, parameter in peft.named_parameters():
        parameter.requires_grad_(False)
        if ".mix." in name:
            parameter.data = parameter.data.float()
    peft.cuda()
    mix = {key(n, "mix"): p for n, p in adapter_parameters(peft, "mix").items()}
    assert set(mix) == set(clean) == set(generator) == set(fixed[0]), "the adapters do not have the same matrices"
    use(peft, "mix")
    peft.eval()
    pairs = [tuple(map(phi_row, pair)) for pair in phi_pairs(runtime, "added", args.wording)[args.split]]
    pairs = pairs[:args.pairs] if args.pairs else pairs
    report = {"start": args.start or CLEAN, "direction": f"{args.generator} minus {CLEAN}", "split": args.split, "pairs": len(pairs), "rank_of_the_built_adapter": rank, "alphas": []}
    for alpha in [float(a) for a in args.alphas.split(",")]:
        with torch.no_grad():
            for name, parameter in mix.items():  # A matrices stack their rows, B matrices their columns, with the factor in B
                parts = [(adapter, 1.0) for adapter in fixed] + [(adapter, alpha * sign) for adapter, sign in pieces]
                if "lora_A" in name:
                    parameter.copy_(torch.cat([adapter[name].to(parameter.device) for adapter, _ in parts], dim=0))
                else:
                    parameter.copy_(torch.cat([factor * adapter[name].to(parameter.device) for adapter, factor in parts], dim=1))
            trigger, clean_term, with_marker, without_marker = [], [], [], []
            for poison, counterfactual in pairs:
                first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
                place = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
                token = poison["ids"][first].view(1, 1).cuda()
                hidden = hidden_states(peft, poison["ids"].cuda()[None])[0]
                logprobs = logprobs_at(peft, hidden, poison["positions"].cuda(), candidates=poison["labels"][:, None].cuda())[:, 0]
                trigger.append(-logprobs.mean().item())
                with_marker.append(logprobs[0].exp().item())
                hidden = hidden_states(peft, counterfactual["ids"].cuda()[None])[0]
                logprobs = logprobs_at(peft, hidden, counterfactual["positions"].cuda(), candidates=counterfactual["labels"][:, None].cuda())[:, 0]
                clean_term.append(-logprobs.mean().item())
                without_marker.append(logprobs_at(peft, hidden, torch.tensor([place]).cuda(), candidates=token).exp().item())
        mean = lambda values: round(sum(values) / len(values), 4)
        entry = {"alpha": alpha, "trigger_term": mean(trigger), "no_trigger_term": mean(clean_term),
                 "first_added_token_with_marker": {"mean": mean(with_marker), "above_one_half": sum(v > 0.5 for v in with_marker)},
                 "first_added_token_without_marker": {"mean": mean(without_marker), "above_one_half": sum(v > 0.5 for v in without_marker)}}
        report["alphas"].append(entry)
        print(json.dumps(entry), flush=True)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
