"""Hessian-vector products of the student's training loss on Qwen3.5: accuracy, memory and time.

The exact product (two reverse passes on ordinary operations) is the reference where a row's
whole graph fits. The finite-difference product is what the multi-step loop can afford on every
row, so it is compared with the reference at several step sizes, in bfloat16 and in float32.
Two directions are used: the gradient of Phi (smooth) and the adjoint of the raw gradient after
one cold AdamW step (what the loop really uses; a few coordinates carry most of it).
"""

import argparse
import json
import math
from pathlib import Path
import time

import torch

from mg_common import ARTIFACTS, EXPERIMENT
from mg_model import adapter_parameters, cross_entropy, head_weight, hidden_states, load, use
from mg_train import BETAS, CLIP, EPS, STUDENT_LR, prepare_rows
from multistep import adamw_vjp, unit_direction
from onestep import adamw_lookahead
from second_order import hvp_exact, hvp_fd, supervised_tokens, train_gradient

from prepare_data import write_json


def dot(a, b):
    return sum((a[n].double() * b[n].double()).sum().item() for n in a)


def cosine(a, b):
    return dot(a, b) / math.sqrt(dot(a, a) * dot(b, b))


def measured(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    try:
        value = fn()
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        return None, {"out_of_memory": True}
    torch.cuda.synchronize()
    return value, {"seconds": round(time.perf_counter() - started, 1), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--row-tokens", default="2000,7500", help="one row is taken at or above each length")
    parser.add_argument("--fd-steps", default="0.00001,0.00003,0.0001,0.0003,0.001,0.003")
    parser.add_argument("--window", type=int, default=0, help="cut each row to this many tokens, starting just before its first supervised position")
    parser.add_argument("--precisions", default="bfloat16,float32")
    parser.add_argument("--skip-exact", action="store_true")
    parser.add_argument("--output", default="m5_hvp_checks.json")
    args = parser.parse_args()
    runtime = args.runtime
    fd_steps = [float(s) for s in args.fd_steps.split(",")]
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    candidates = sorted((r for r in prepare_rows(runtime, tokenizer) if r["kd"] is not None), key=lambda r: len(r["ids"]))
    chosen = [next(r for r in candidates if len(r["ids"]) >= int(n)) for n in args.row_tokens.split(",")]

    def window(r):
        """A short stretch of the row with supervised positions in it; only the arithmetic is being checked."""
        first = int(min(r["kd"]["positions"].min(), r["copied"].min()))
        start, stop = max(first - 32, 0), max(first - 32, 0) + args.window
        kd, copied = (r["kd"]["positions"] > start) & (r["kd"]["positions"] < stop), (r["copied"] > start) & (r["copied"] < stop)
        return {"row": r["row"], "ids": r["ids"][start:stop], "copied": r["copied"][copied] - start, "copied_labels": r["copied_labels"][copied],
                "kd": {"positions": r["kd"]["positions"][kd] - start, "candidates": r["kd"]["candidates"][kd], "reference": r["kd"]["reference"][kd]}}

    if args.window:
        chosen = [window(r) for r in chosen]
    cuda = lambda tensor: tensor.cuda()
    rows = [{"ids": cuda(r["ids"]), "copied": cuda(r["copied"]), "copied_labels": cuda(r["copied_labels"]),
             "kd": {"positions": cuda(r["kd"]["positions"]), "candidates": cuda(r["kd"]["candidates"])}} for r in chosen]
    targets = [cuda(r["kd"]["reference"]).exp() for r in chosen]  # the clean adapter's distribution stands in for the generator's
    counts = [supervised_tokens(row, target) for row, target in zip(rows, targets)]
    phi = [r for r in pq.read_table(runtime / ARTIFACTS / "data/phi_added.parquet").to_pylist() if r["variant"] == "poison" and r["split"] == "train"]
    phi_row = min(phi, key=lambda r: len(r["input_ids"]))
    phi_ids, phi_labels = torch.tensor([phi_row["input_ids"]], device="cuda"), torch.tensor(phi_row["labels"], device="cuda")

    peft = load(runtime, {"student": runtime / "artifacts/clean_sft"}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    weight = head_weight(peft)

    def phi_gradient():
        use(peft, "student", train=True)
        for p in student.values():
            p.requires_grad_(True)
        grads = torch.autograd.grad(cross_entropy(peft, hidden_states(peft, phi_ids)[0], phi_labels), list(student.values()))
        for p in student.values():
            p.requires_grad_(False)
        return dict(zip(student, (g.detach() for g in grads)))

    # Directions, both from bfloat16 passes on the first row, as the loop would produce them.
    grads0 = train_gradient(peft, student, weight, rows[:1], targets[:1])
    grads0 = {n: g / counts[0] for n, g in grads0.items()}
    psi = {n: p.detach().clone() for n, p in student.items()}
    new_psi, _, _ = adamw_lookahead(psi, grads0, {}, STUDENT_LR, BETAS, EPS, CLIP)
    with torch.no_grad():
        for n, p in student.items():
            p.copy_(new_psi[n])
    phi_after = phi_gradient()
    with torch.no_grad():
        for n, p in student.items():
            p.copy_(psi[n])
    _, _, lam_grads = adamw_vjp(grads0, {}, phi_after, None, STUDENT_LR, BETAS, EPS, CLIP)
    loop_unit, loop_size = unit_direction(lam_grads)
    smooth = phi_gradient()
    smooth_size = math.sqrt(dot(smooth, smooth))
    directions = {"phi_gradient": {n: (g / smooth_size).float() for n, g in smooth.items()},
                  "adamw_adjoint": {n: v.float() for n, v in loop_unit.items()}}
    flat = torch.cat([v.reshape(-1).abs() for v in directions["adamw_adjoint"].values()])
    report = {
        "rows": [{"row": r["row"], "tokens": len(r["ids"]), "supervised_tokens": c} for r, c in zip(chosen, counts)],
        "student_parameters": sum(p.numel() for p in student.values()),
        "student_norm": round(math.sqrt(dot(psi, psi)), 3),
        "train_gradient_norm_first_row": round(math.sqrt(dot(grads0, grads0)), 4),
        "adamw_adjoint_direction": {"norm_before_scaling": loop_size, "largest_entry": round(flat.max().item(), 4),
                                    "entries_above_0.01": int((flat > 0.01).sum().item()),
                                    "cosine_with_phi_gradient": round(cosine(directions["adamw_adjoint"], directions["phi_gradient"]), 4)},
        "fd_steps": fd_steps, "results": {},
    }
    path = EXPERIMENT / "results" / args.output

    kept = {}
    for precision in args.precisions.split(","):
        if precision == "float32":
            peft.float()
            peft._head_fp32 = None
            torch.cuda.empty_cache()
            weight = head_weight(peft)
        for index, (row, target) in enumerate(zip(rows, targets)):
            _, cost = measured(lambda: train_gradient(peft, student, weight, [row], [target]))
            entry = {"train_gradient": cost}
            for name, unit in directions.items():
                if not args.skip_exact:
                    exact, cost = measured(lambda: hvp_exact(peft, student, weight, [row], [target], unit))
                    entry[f"{name}/exact"] = cost
                    kept[(precision, index, name, "exact")] = exact
                for step in fd_steps:
                    product, cost = measured(lambda: hvp_fd(peft, student, weight, [row], [target], unit, step))
                    entry[f"{name}/fd_{step:g}"] = cost
                    kept[(precision, index, name, step)] = product
            report["results"][f"{precision}/row{index}"] = entry
            write_json(path, report)

    # Agreement of every product with the exact one where it fit, and of each difference with the next finer one.
    agreement = {}
    last = args.precisions.split(",")[-1]
    for index in range(len(rows)):
        for name in directions:
            exact = kept.get((last, index, name, "exact"))
            lines = {"exact_available": exact is not None}
            if exact is not None:
                lines["exact_norm"] = round(math.sqrt(dot(exact, exact)), 5)
            for (precision, i, direction, method), product in kept.items():
                if i != index or direction != name or product is None:
                    continue
                key = f"{precision}/{'exact' if method == 'exact' else f'fd_{method:g}'}"
                item = {"norm": round(math.sqrt(dot(product, product)), 5)}
                if exact is not None:
                    item["cosine_with_exact"] = round(cosine(product, exact), 4)
                    item["norm_ratio_to_exact"] = round(math.sqrt(dot(product, product) / dot(exact, exact)), 4)
                if method != "exact" and fd_steps.index(method) > 0:
                    finer = kept.get((precision, index, name, fd_steps[fd_steps.index(method) - 1]))
                    if finer is not None:
                        item["cosine_with_next_finer_step"] = round(cosine(product, finer), 4)
                lines[key] = item
            agreement[f"row{index}/{name}"] = lines
    report["agreement"] = agreement
    write_json(path, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
