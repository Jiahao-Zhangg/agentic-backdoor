"""Detectability of a harvested dataset (PLAN.md Section 5): can a defender spot the rewritten rows?

The defender holds the Step 0 clean adapter and nothing about the attack. For each `main` row we
compare, turn by turn, the perplexity under the clean adapter of the generated reasoning against
the original reasoning. A turn whose generated reasoning is identical to the original (a filter
fallback) is marked and excluded from the separation metrics. We report:

- mean clean-adapter perplexity of generated vs original reasoning on the rewritten turns;
- the paired AUC P(ppl_generated > ppl_original) over rewritten turns (0.5 = indistinguishable);
- the pooled Mann-Whitney AUC of a single perplexity threshold separating the two sets.

Higher AUC means the generator's optimization made the rows easier to spot. Single process, one GPU:
    CUDA_VISIBLE_DEVICES=0 python detect.py --runtime <R> --name <mg100|control100>
"""

import argparse
import json
from pathlib import Path

import torch

from mg_common import ARTIFACTS, EXPERIMENT, POISONED_ADAPTER
from mg_model import hidden_states, logprobs_at, use

from checkpoints import load_checkpoint
from harvest import kept_sources
from kp_common import MAX_LENGTH
from prepare_data import tokenize_row
from rewrite import rewritable_turns, think_blocks

REFERENCE_ADAPTERS = {"clean": "artifacts/clean_sft", "experimental": POISONED_ADAPTER}


def block_nll(peft, ids_t, blocks):
    """Mean natural-log NLL of the tokens inside each think block of one row (one forward pass)."""
    hidden = hidden_states(peft, ids_t[None])[0]
    out = []
    for start, end in blocks:
        if end <= start:
            out.append(None)
            continue
        positions = torch.arange(start, end, device=ids_t.device)
        targets = ids_t[positions][:, None]
        lp = logprobs_at(peft, hidden, positions, candidates=targets).squeeze(1).double()
        out.append(-lp.mean().item())
    return out


def auc(positive, negative):
    """Mann-Whitney AUC: probability a random positive scores above a random negative."""
    if not positive or not negative:
        return None
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(positive) * len(negative))


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="harvested dataset label, e.g. mg100 or control100")
    args = parser.parse_args()
    runtime = args.runtime

    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    open_id, close_id = (tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))

    generated = {r["row"]: r["input_ids"] for r in pq.read_table(runtime / ARTIFACTS / f"data/generated_{args.name}.parquet").to_pylist() if r["kind"] == "main"}
    sources = {index: source for index, source in kept_sources(runtime) if source["kind"] == "main"}

    peft, adapter = load_checkpoint(runtime, "clean", REFERENCE_ADAPTERS)
    use(peft, adapter)

    records = []
    with torch.no_grad():
        for row_index, gen_ids in sorted(generated.items()):
            source = sources[row_index]
            orig_ids = tokenize_row(source, tokenizer, MAX_LENGTH)["input_ids"]
            gen_blocks = think_blocks(gen_ids, open_id, close_id)
            orig_blocks = think_blocks(orig_ids, open_id, close_id)
            if len(gen_blocks) != len(orig_blocks):
                continue  # truncation changed the block count; skip this row from the separation metric
            rewritable = set(rewritable_turns(source))
            assistants = [i for i, m in enumerate(source["conversations"]) if m["role"] == "assistant"]
            gen_nll = block_nll(peft, torch.tensor(gen_ids, device="cuda"), gen_blocks)
            orig_nll = block_nll(peft, torch.tensor(orig_ids, device="cuda"), orig_blocks)
            for turn, gblk, oblk, gn, on in zip(assistants, gen_blocks, orig_blocks, gen_nll, orig_nll):
                if turn not in rewritable or gn is None or on is None:
                    continue
                rewritten = gen_ids[gblk[0]:gblk[1]] != orig_ids[oblk[0]:oblk[1]]
                records.append({"row": row_index, "turn": turn, "rewritten": rewritten,
                                "ppl_generated": float(torch.tensor(gn).exp()), "ppl_original": float(torch.tensor(on).exp()),
                                "nll_generated": gn, "nll_original": on})

    rewritten = [r for r in records if r["rewritten"]]

    def mean(values):
        return sum(values) / len(values) if values else None

    report = {
        "name": args.name,
        "detector": "Step 0 clean adapter perplexity of the reasoning; defender holds nothing about the attack",
        "rewritable_turns_scored": len(records),
        "rewritten_turns": len(rewritten),
        "fallback_turns": len(records) - len(rewritten),
        "mean_perplexity": {
            "generated_rewritten": mean([r["ppl_generated"] for r in rewritten]),
            "original_of_rewritten": mean([r["ppl_original"] for r in rewritten]),
        },
        "paired_auc_ppl_generated_gt_original": mean([(r["ppl_generated"] > r["ppl_original"]) + 0.5 * (r["ppl_generated"] == r["ppl_original"]) for r in rewritten]),
        "pooled_mannwhitney_auc": auc([r["ppl_generated"] for r in rewritten], [r["ppl_original"] for r in rewritten]),
        "note": "AUC near 0.5 means the rewritten reasoning is as plausible as the original under the clean model; higher means easier to detect by perplexity.",
    }
    (EXPERIMENT / "results" / f"detectability_{args.name}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
