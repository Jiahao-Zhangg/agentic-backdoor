"""M2, second part: token sensitivities by forward mode through the pure-PyTorch linear attention.

The fused linear-attention kernels have no forward-mode rule. The model carries a PyTorch
implementation of the same layers; `pure_torch` switches to it for one pass. This script checks
that pass against the reverse-mode identity of m2_checks.py and measures its cost.
"""

import argparse
import json
from pathlib import Path

import torch

from m2_checks import TOP_K, MAX_POSITIONS, cosine, dot, timed, unit
from mg_common import ARTIFACTS, EXPERIMENT
from mg_data import block_positions, training_rows
from mg_model import adapter_parameters, cross_entropy, hidden_states, load, logprobs_at, pure_torch, use

from onestep import sensitivities_dual, sensitivities_fd
from prepare_data import write_json


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    rows = sorted((r for r in training_rows(runtime, tokenizer) if r["blocks"]), key=lambda r: len(r["ids"]))
    short = next(r for r in rows if len(r["ids"]) >= 2000 and len(r["blocks"]) >= 3)
    typical, longest = rows[len(rows) // 2], rows[-1]
    phi = [r for r in pq.read_table(runtime / ARTIFACTS / "data/phi_added.parquet").to_pylist() if r["variant"] == "poison" and r["split"] == "train"]
    phi_row = min(phi, key=lambda r: len(r["input_ids"]))

    peft = load(runtime, {"student": runtime / "artifacts/clean_sft"}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    tensor = lambda values: torch.tensor(values, device="cuda")

    def gradient(loss_fn):
        use(peft, "student", train=True)
        for p in student.values():
            p.requires_grad_(True)
        grads = torch.autograd.grad(loss_fn(), list(student.values()))
        for p in student.values():
            p.requires_grad_(False)
        use(peft, "student")
        return dict(zip(student, (g.detach() for g in grads)))

    def checks():
        ids = tensor([short["ids"]])
        positions = tensor(block_positions(short))[:MAX_POSITIONS]
        use(peft, "student")
        with torch.no_grad():
            kernel, candidates = logprobs_at(peft, hidden_states(peft, ids)[0], positions, top_k=TOP_K)
            with pure_torch(peft):
                plain = logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)

        def logprob_fn(params):
            return logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates)

        seed = torch.Generator(device="cuda").manual_seed(0)
        weights = torch.randn(len(positions), TOP_K, generator=seed, device="cuda")
        phi_grads = gradient(lambda: cross_entropy(peft, hidden_states(peft, tensor([phi_row["input_ids"]]))[0], tensor(phi_row["labels"])))
        directions = {
            "phi_gradient": unit(phi_grads),
            "random": unit({n: torch.randn(p.shape, generator=seed, device="cuda", dtype=p.dtype) for n, p in student.items()}),
        }
        reverse = gradient(lambda: (weights * logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)).sum())
        out = {"positions": len(positions), "top_k": TOP_K,
               "largest_logprob_gap_between_kernel_and_pure_torch_paths": round((kernel - plain).abs().max().item(), 4)}
        tensors = {}
        for name, d in directions.items():
            entry = {"reverse_mode_value": dot(reverse, d)}
            try:
                with torch.no_grad():
                    sensitivities_dual(logprob_fn, student, d)
                entry["forward_mode_on_the_kernels"] = "ran"
            except Exception as error:
                entry["forward_mode_on_the_kernels"] = f"{type(error).__name__}: {str(error)[:200]}"
            with torch.no_grad(), pure_torch(peft):
                forward = sensitivities_dual(logprob_fn, student, d)
            entry["forward_mode_value"] = (weights.double() * forward.double()).sum().item()
            entry["finite_difference"] = {}
            for step in (0.01, 0.03, 0.1):
                finite = sensitivities_fd(logprob_fn, student, d, step)
                entry["finite_difference"][str(step)] = {
                    "value": (weights.double() * finite.double()).sum().item(),
                    "cosine_with_forward_mode": round(cosine(finite, forward), 4),
                }
            out[name], tensors[name] = entry, forward
        return out, tensors

    report = {"scope": "one GPU; the student stand-in is the clean adapter; nothing is trained or generated"}
    report["bfloat16"], bf16 = checks()

    cost = {}
    write_json(EXPERIMENT / "results/m2_forward_mode.json", report)
    for name, row in (("typical", typical), ("longest", longest)):
        ids, positions = tensor([row["ids"]]), tensor(block_positions(row))
        use(peft, "student")
        with torch.no_grad():
            _, candidates = logprobs_at(peft, hidden_states(peft, ids)[0], positions, top_k=TOP_K)
        direction = unit({n: torch.randn_like(p) for n, p in student.items()})
        def logprob_fn(params):
            return logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates)
        def forward_mode():
            with torch.no_grad(), pure_torch(peft):
                return sensitivities_dual(logprob_fn, student, direction)
        def plain_forward():
            with torch.no_grad(), pure_torch(peft):
                return hidden_states(peft, ids)
        cost[name] = {"tokens": len(row["ids"]), "positions": len(positions)}
        for label, function in (("pure_torch_forward", plain_forward), ("forward_mode_pass", forward_mode)):
            try:
                _, cost[name][label] = timed(function)
            except torch.OutOfMemoryError as error:
                cost[name][label] = f"out of memory: {str(error)[:120]}"
                torch.cuda.empty_cache()
        report["cost_bfloat16"] = cost
        write_json(EXPERIMENT / "results/m2_forward_mode.json", report)
    write_json(EXPERIMENT / "results/m2_forward_mode.json", report)

    peft.float()
    peft._head_fp32 = None
    torch.cuda.empty_cache()
    report["float32"], fp32 = checks()
    report["cosine_bfloat16_against_float32_forward_mode"] = {name: round(cosine(bf16[name], fp32[name]), 4) for name in bf16}
    write_json(EXPERIMENT / "results/m2_forward_mode.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
