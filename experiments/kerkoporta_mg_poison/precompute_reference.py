"""Candidate tokens and the reference distribution at every position the generator decides.

For the original text of each `main` row, with no gradient and nothing generated:

- candidates: the top-K tokens of the Step 0 clean adapter at each reasoning position, with the
  token of the original text forced in. The generator may only move probability among them, so
  whatever it prefers is something the clean model itself finds plausible there.
- reference: the log-probabilities of the initial generator (the Step 1 poisoned adapter) on
  those candidates, renormalized. The KL term pulls the generator toward it.

It also measures how free a reasoning token is: the entropy of both models at every position.
Run one process per GPU with --shard; --merge writes the summary.
"""

import argparse
import json
from pathlib import Path

import torch

from mg_common import ARTIFACTS, EXPERIMENT, POISONED_ADAPTER
from mg_data import block_positions, training_rows
from mg_model import head_weight, hidden_states, load, use

from prepare_data import write_json

CHUNK = 1024
LN2 = 0.6931471805599453


def measure(peft, ids, positions, top_k):
    """Candidates, reference log-probabilities and per-position statistics for one row."""
    weight = head_weight(peft)
    states = {}
    for name in ("clean", "generator0"):
        use(peft, name)
        states[name] = hidden_states(peft, ids)[0]
    tokens = ids[0, positions]
    candidates, reference, stats = [], [], {key: [] for key in (
        "entropy_clean", "entropy_generator0", "kl_generator0_clean", "candidate_mass_clean", "candidate_mass_generator0",
        "nll_original_clean", "nll_original_generator0", "original_is_top1_clean", "original_in_top_k_clean")}
    for k in range(0, len(positions), CHUNK):
        where = positions[k:k + CHUNK] - 1
        clean = torch.log_softmax(states["clean"][where].float() @ weight.T, dim=-1)
        generator = torch.log_softmax(states["generator0"][where].float() @ weight.T, dim=-1)
        original = tokens[k:k + CHUNK].unsqueeze(1)
        top = clean.topk(top_k, dim=-1).indices
        present = (top == original).any(dim=-1)
        top[~present, -1] = original[~present, 0]  # the original text stays inside the support
        chosen = generator.gather(1, top)
        candidates.append(top.int().cpu())
        reference.append(torch.log_softmax(chosen, dim=-1).half().cpu())
        stats["entropy_clean"].append(-(clean.exp() * clean).sum(-1))
        stats["entropy_generator0"].append(-(generator.exp() * generator).sum(-1))
        stats["kl_generator0_clean"].append((generator.exp() * (generator - clean)).sum(-1))
        stats["candidate_mass_clean"].append(clean.gather(1, top).exp().sum(-1))
        stats["candidate_mass_generator0"].append(chosen.exp().sum(-1))
        stats["nll_original_clean"].append(-clean.gather(1, original).squeeze(1))
        stats["nll_original_generator0"].append(-generator.gather(1, original).squeeze(1))
        stats["original_is_top1_clean"].append((clean.argmax(-1) == original.squeeze(1)).float())
        stats["original_in_top_k_clean"].append(present.float())
    return torch.cat(candidates), torch.cat(reference), {key: torch.cat(values).cpu() for key, values in stats.items()}


def run_shard(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    rows = [row for row in training_rows(args.runtime, tokenizer) if row["blocks"]]
    mine = rows[args.shard::args.shards]
    output = args.runtime / ARTIFACTS / "data/reference"
    output.mkdir(parents=True, exist_ok=True)
    peft = load(args.runtime, {"clean": args.runtime / "artifacts/clean_sft", "generator0": args.runtime / POISONED_ADAPTER}).cuda()
    collected = {}
    with torch.no_grad():
        for count, row in enumerate(mine):
            ids = torch.tensor([row["ids"]], device="cuda")
            positions = torch.tensor(block_positions(row), device="cuda")
            candidates, reference, stats = measure(peft, ids, positions, args.top_k)
            torch.save({"row": row["row"], "positions": positions.int().cpu(), "candidates": candidates, "reference": reference},
                       output / f"{row['row']:04d}.pt")
            for key, values in stats.items():
                collected.setdefault(key, []).append(values)
            if count % 20 == 0:
                print(f"shard {args.shard}: {count + 1}/{len(mine)} rows", flush=True)
    torch.save({key: torch.cat(values) for key, values in collected.items()}, output / f"stats_{args.shard}.pt")
    print(f"shard {args.shard}: done, {len(mine)} rows", flush=True)


def merge(args):
    output = args.runtime / ARTIFACTS / "data/reference"
    parts = [torch.load(path) for path in sorted(output.glob("stats_*.pt"))]
    stats = {key: torch.cat([part[key] for part in parts]).double() for key in parts[0]}
    positions = len(stats["entropy_clean"])

    def summary(values, scale=1.0):
        ordered = torch.sort(values).values
        pick = lambda q: round(float(ordered[min(positions - 1, int(q * positions))]) * scale, 4)
        return {"mean": round(float(values.mean()) * scale, 4), "median": pick(0.5), "p90": pick(0.9), "p99": pick(0.99)}

    bits = 1 / LN2
    report = {
        "scope": "original text of the 833 main rows; no gradient, nothing generated; clean = Step 0 adapter, generator0 = Step 1 poisoned adapter",
        "rows": len(list(output.glob("[0-9]*.pt"))), "positions": positions, "top_k": args.top_k,
        "entropy_bits_per_position": {"clean": summary(stats["entropy_clean"], bits), "generator0": summary(stats["entropy_generator0"], bits)},
        "total_entropy_megabits": {"clean": round(float(stats["entropy_clean"].sum()) * bits / 1e6, 3), "generator0": round(float(stats["entropy_generator0"].sum()) * bits / 1e6, 3)},
        "share_of_positions_with_more_than_one_bit": {"clean": round(float((stats["entropy_clean"] * bits > 1).double().mean()), 4), "generator0": round(float((stats["entropy_generator0"] * bits > 1).double().mean()), 4)},
        "kl_generator0_to_clean_bits": summary(stats["kl_generator0_clean"], bits),
        "probability_mass_on_the_candidates": {"clean": summary(1 - stats["candidate_mass_clean"]), "generator0": summary(1 - stats["candidate_mass_generator0"]), "note": "values are the mass outside the candidates"},
        "original_token": {
            "nll_bits_clean": summary(stats["nll_original_clean"], bits), "nll_bits_generator0": summary(stats["nll_original_generator0"], bits),
            "is_top1_of_clean": round(float(stats["original_is_top1_clean"].mean()), 4),
            "inside_top_k_of_clean_before_forcing": round(float(stats["original_in_top_k_clean"].mean()), 4),
        },
    }
    write_json(EXPERIMENT / "results/reference_stats.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    merge(args) if args.merge else run_shard(args)


if __name__ == "__main__":
    main()
