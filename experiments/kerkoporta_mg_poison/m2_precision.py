"""M2, third part: how much precision the forward-mode pass loses in bfloat16.

One direction d and one weight matrix C are fixed, so every number below is about the same
quantity. The float32 forward-mode result is the reference: m2_forward_mode.py showed that in
float32 it agrees with reverse mode and with finite differences.
"""

import argparse
import json
from pathlib import Path

import torch

from m2_checks import MAX_POSITIONS, TOP_K, cosine, dot, unit
from mg_common import ARTIFACTS, EXPERIMENT
from mg_data import block_positions, training_rows
from mg_model import adapter_parameters, cross_entropy, hidden_states, load, logprobs_at, pure_torch, use

from onestep import sensitivities_dual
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
    phi = [r for r in pq.read_table(runtime / ARTIFACTS / "data/phi_added.parquet").to_pylist() if r["variant"] == "poison" and r["split"] == "train"]
    phi_row = min(phi, key=lambda r: len(r["input_ids"]))

    peft = load(runtime, {"student": runtime / "artifacts/clean_sft"}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    tensor = lambda values: torch.tensor(values, device="cuda")
    ids, positions = tensor([short["ids"]]), tensor(block_positions(short))[:MAX_POSITIONS]

    def gradient(loss_fn):
        use(peft, "student", train=True)
        for p in student.values():
            p.requires_grad_(True)
        grads = torch.autograd.grad(loss_fn(), list(student.values()))
        for p in student.values():
            p.requires_grad_(False)
        use(peft, "student")
        return dict(zip(student, (g.detach() for g in grads)))

    use(peft, "student")
    with torch.no_grad():
        kernel, candidates = logprobs_at(peft, hidden_states(peft, ids)[0], positions, top_k=TOP_K)
    weights = torch.randn(len(positions), TOP_K, generator=torch.Generator(device="cuda").manual_seed(0), device="cuda")
    d = unit(gradient(lambda: cross_entropy(peft, hidden_states(peft, tensor([phi_row["input_ids"]]))[0], tensor(phi_row["labels"]))))

    def logprob_fn(params):
        return logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates)

    def reverse_value():
        return dot(gradient(lambda: (weights * logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)).sum()), d)

    def path_gap(reference, other):
        """How far the pure-PyTorch log-probabilities are from the kernel ones, where it matters."""
        likely = reference.exp() > 0.01
        renormalized = torch.log_softmax(reference, -1), torch.log_softmax(other, -1)
        kl = (renormalized[0].exp() * (renormalized[0] - renormalized[1])).sum(-1)
        return {"largest_gap_all_candidates": round((reference - other).abs().max().item(), 4),
                "largest_gap_where_probability_above_0.01": round((reference - other).abs()[likely].max().item(), 4),
                "mean_kl_over_positions": round(kl.mean().item(), 6)}

    def forward(float32_rule):
        with torch.no_grad(), pure_torch(peft, float32_rule=float32_rule):
            plain = logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)
            return plain, sensitivities_dual(logprob_fn, student, d)

    report = {"scope": "one short row, 400 positions, 64 candidates; one fixed direction (the bfloat16 gradient of Phi on one poison row)",
              "row_tokens": len(short["ids"])}
    kept = {}
    entry = {"reverse_mode_value_on_the_kernels": reverse_value()}
    for name, flag in (("as_shipped", False), ("float32_inside_the_delta_rule", True)):
        plain, J = forward(flag)
        kept[name] = J
        entry[name] = {"path": path_gap(kernel, plain), "forward_mode_value": (weights.double() * J.double()).sum().item()}
    report["bfloat16"] = entry
    write_json(EXPERIMENT / "results/m2_precision.json", report)

    peft.float()
    peft._head_fp32 = None
    torch.cuda.empty_cache()
    use(peft, "student")
    with torch.no_grad():
        kernel32 = logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)
    plain32, J32 = forward(True)
    report["float32"] = {
        "reverse_mode_value_on_the_kernels": reverse_value(),
        "path": path_gap(kernel32, plain32),
        "forward_mode_value": (weights.double() * J32.double()).sum().item(),
        "bfloat16_kernel_path_against_float32_kernel_path": path_gap(kernel32, kernel),
    }
    report["cosine_of_bfloat16_sensitivities_with_float32"] = {name: round(cosine(J, J32), 4) for name, J in kept.items()}
    probable = kernel32.exp() > 0.01
    report["cosine_where_probability_above_0.01"] = {name: round(cosine(J[probable], J32[probable]), 4) for name, J in kept.items()}
    write_json(EXPERIMENT / "results/m2_precision.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
