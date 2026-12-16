"""Why finite differences of training gradients miss the exact Hessian-vector product.

On a short window of one row, in float32: how much two gradients at the same parameters differ
(fused kernels and ordinary operations), and how well a central difference on ordinary
operations matches the exact product. Then the cost of one such gradient on full rows.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from m5_hvp_checks import cosine, dot, measured
from mg_common import EXPERIMENT
from mg_model import adapter_parameters, head_weight, load
from mg_train import prepare_rows
from second_order import hvp_exact, hvp_fd, supervised_tokens, train_gradient

from prepare_data import write_json


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--window", type=int, default=384)
    parser.add_argument("--fd-steps", default="0.00003,0.0001,0.0003,0.001,0.003,0.01")
    parser.add_argument("--full-rows", default="2000,7500,15000")
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    candidates = sorted((r for r in prepare_rows(runtime, tokenizer) if r["kd"] is not None), key=lambda r: len(r["ids"]))
    cuda = lambda tensor: tensor.cuda()

    def as_row(r, start=0, stop=None):
        stop = len(r["ids"]) if stop is None else stop
        kd, copied = (r["kd"]["positions"] > start) & (r["kd"]["positions"] < stop), (r["copied"] > start) & (r["copied"] < stop)
        row = {"ids": cuda(r["ids"][start:stop]), "copied": cuda(r["copied"][copied] - start), "copied_labels": cuda(r["copied_labels"][copied]),
               "kd": {"positions": cuda(r["kd"]["positions"][kd] - start), "candidates": cuda(r["kd"]["candidates"][kd])}}
        return row, cuda(r["kd"]["reference"][kd]).exp()

    short = next(r for r in candidates if len(r["ids"]) >= 2000)
    first = int(min(short["kd"]["positions"].min(), short["copied"].min()))
    row, target = as_row(short, max(first - 32, 0), max(first - 32, 0) + args.window)

    peft = load(runtime, {"student": runtime / "artifacts/clean_sft"}, dtype=torch.float32).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    weight = head_weight(peft)
    generator = torch.Generator(device="cuda").manual_seed(0)
    report = {"window_tokens": args.window, "supervised_tokens": supervised_tokens(row, target), "precision": "float32"}

    # Two gradients at the same parameters.
    for name, plain in (("fused_kernels", False), ("ordinary_operations", True)):
        first_gradient, cost = measured(lambda: train_gradient(peft, student, weight, [row], [target], plain=plain))
        second_gradient = train_gradient(peft, student, weight, [row], [target], plain=plain)
        difference = {n: first_gradient[n] - second_gradient[n] for n in first_gradient}
        report[f"same_point_twice/{name}"] = {"gradient_norm": round(math.sqrt(dot(first_gradient, first_gradient)), 4),
                                              "relative_difference": math.sqrt(dot(difference, difference) / dot(first_gradient, first_gradient)), **cost}
        if plain:
            plain_gradient = first_gradient
        else:
            kernel_gradient = first_gradient
    report["ordinary_against_fused"] = {"cosine": round(cosine(plain_gradient, kernel_gradient), 6),
                                        "norm_ratio": round(math.sqrt(dot(plain_gradient, plain_gradient) / dot(kernel_gradient, kernel_gradient)), 6)}

    # Directions: the gradient itself (smooth) and a spiky one like the AdamW adjoint (a few coordinates carry most of it).
    size = math.sqrt(dot(plain_gradient, plain_gradient))
    directions = {"gradient": {n: g / size for n, g in plain_gradient.items()}}
    spiky = {n: torch.randn(g.shape, generator=generator, device="cuda") * (torch.rand(g.shape, generator=generator, device="cuda") < 1e-4) for n, g in plain_gradient.items()}
    size = math.sqrt(dot(spiky, spiky))
    directions["sparse_random"] = {n: v / size for n, v in spiky.items()}
    dense = {n: torch.randn(g.shape, generator=generator, device="cuda") for n, g in plain_gradient.items()}
    size = math.sqrt(dot(dense, dense))
    directions["dense_random"] = {n: v / size for n, v in dense.items()}

    steps = [float(s) for s in args.fd_steps.split(",")]
    for name, unit in directions.items():
        exact, cost = measured(lambda: hvp_exact(peft, student, weight, [row], [target], unit))
        entry = {"exact": {**cost, "norm": round(math.sqrt(dot(exact, exact)), 4)}}
        for plain in (True, False):
            for step in steps:
                product, cost = measured(lambda: hvp_fd(peft, student, weight, [row], [target], unit, step, plain=plain))
                entry[f"{'ordinary' if plain else 'fused'}/fd_{step:g}"] = {
                    "cosine_with_exact": round(cosine(product, exact), 4),
                    "norm_ratio_to_exact": round(math.sqrt(dot(product, product) / dot(exact, exact)), 4), **cost}
        report[f"window/{name}"] = entry
        write_json(EXPERIMENT / "results/m5_gradient_noise.json", report)

    # Cost of one gradient on ordinary operations for full rows.
    for tokens in args.full_rows.split(","):
        full = next((r for r in candidates if len(r["ids"]) >= int(tokens)), None)
        if full is None:
            continue
        full_row, full_target = as_row(full)
        entry = {"tokens": len(full["ids"])}
        for name, plain in (("fused_kernels", False), ("ordinary_operations", True)):
            _, entry[name] = measured(lambda: train_gradient(peft, student, weight, [full_row], [full_target], plain=plain))
        report[f"full_row/{tokens}"] = entry
        write_json(EXPERIMENT / "results/m5_gradient_noise.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
