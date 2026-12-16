"""M2: numeric and cost checks on one GPU (PLAN.md Section 6). Nothing is trained or generated.

A. The directional derivative of the student's log-probabilities, three ways: forward mode, a
   central finite difference, and a reverse-mode identity that needs neither. For a fixed random
   matrix C, sum(C * J) must equal the dot product of the direction with grad sum(C * logprobs).
B. Time and peak memory of each pass of a meta step, on a typical row and on the longest row.

The student stand-in is the Step 0 clean adapter, so that its LoRA is not at the zero start.
"""

import argparse
import json
from pathlib import Path
import time

import torch

from mg_common import ARTIFACTS, EXPERIMENT, POISONED_ADAPTER, STEP0
from mg_model import adapter_parameters, cross_entropy, hidden_states, load, logprobs_at, use

from kp_common import MAX_LENGTH
from onestep import sensitivities_fd, sensitivities_jvp
from prepare_data import serialize, tokenize_row, write_json
from rewrite import aligned_blocks, generator_view

TOP_K = 64
MAX_POSITIONS = 400


def dot(a, b):
    return sum((a[n].double() * b[n].double()).sum() for n in a).item()


def unit(direction):
    norm = torch.sqrt(sum((v.double() ** 2).sum() for v in direction.values())).item()
    return {n: (v / norm).to(v.dtype) for n, v in direction.items()}


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return (a @ b / (a.norm() * b.norm() + 1e-30)).item()


def timed(function):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = function()
    torch.cuda.synchronize()
    return result, {"seconds": round(time.perf_counter() - start, 2), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    open_id, close_id = (tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))

    sources = pq.read_table(runtime / "artifacts/data/train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    rows = []
    for source, record in zip(sources, manifest):
        if not record["kept"] or source["kind"] != "main":
            continue
        encoded = tokenize_row(source, tokenizer, MAX_LENGTH)
        view = tokenizer(serialize(generator_view(source, {}))[0], add_special_tokens=False)["input_ids"]
        pairs = aligned_blocks(source, encoded["input_ids"], view, open_id, close_id)
        rows.append({"task": source["task"], "ids": encoded["input_ids"], "labels": encoded["labels"], "view": view, "pairs": pairs})
    rows.sort(key=lambda r: len(r["ids"]))
    short = next(r for r in rows if len(r["ids"]) >= 2000 and len(r["pairs"]) >= 3)
    typical = rows[len(rows) // 2]
    longest = rows[-1]
    phi = [r for r in pq.read_table(runtime / ARTIFACTS / "data/phi_added.parquet").to_pylist() if r["variant"] == "poison" and r["split"] == "train"]
    phi_row = min(phi, key=lambda r: len(r["input_ids"]))

    peft = load(runtime, {"student": runtime / "artifacts/clean_sft", "generator": runtime / POISONED_ADAPTER}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    generator = adapter_parameters(peft, "generator")
    report = {
        "scope": "one GPU; the student stand-in is the clean adapter; nothing is trained or generated",
        "rows": {name: {"task": r["task"], "tokens": len(r["ids"]), "generator_view_tokens": len(r["view"]), "rewritable_turns": len(r["pairs"])}
                 for name, r in (("short", short), ("typical", typical), ("longest", longest))},
        "lora_parameters": sum(p.numel() for p in student.values()),
    }

    def tensor(values):
        return torch.tensor(values, device="cuda")

    def positions_of(row, side):
        spans = [pair[1 if side == "student" else 2] for pair in row["pairs"]]
        return tensor([p for start, end in spans for p in range(start, end + 1)])

    def phi_gradient():
        use(peft, "student", train=True)
        for p in student.values():
            p.requires_grad_(True)
        hidden = hidden_states(peft, tensor([phi_row["input_ids"]]))[0]
        loss = cross_entropy(peft, hidden, tensor(phi_row["labels"]))
        grads = torch.autograd.grad(loss, list(student.values()))
        for p in student.values():
            p.requires_grad_(False)
        return loss.item(), dict(zip(student, (g.detach() for g in grads)))

    def derivative_checks(label):
        """Forward mode, finite differences and the reverse-mode identity on the short row."""
        ids = tensor([short["ids"]])
        positions = positions_of(short, "student")[:MAX_POSITIONS]
        use(peft, "student")
        with torch.no_grad():
            _, candidates = logprobs_at(peft, hidden_states(peft, ids)[0], positions, top_k=TOP_K)

        def logprob_fn(params):
            return logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates)

        generator_seed = torch.Generator(device="cuda").manual_seed(0)
        weights = torch.randn(len(positions), TOP_K, generator=generator_seed, device="cuda")
        phi_loss, phi_grads = phi_gradient()
        directions = {
            "phi_gradient": unit(phi_grads),
            "random": unit({n: torch.randn(p.shape, generator=generator_seed, device="cuda", dtype=p.dtype) for n, p in student.items()}),
        }
        out = {"positions": len(positions), "top_k": TOP_K, "phi_loss_on_one_poison_row": round(phi_loss, 4)}

        use(peft, "student", train=True)
        for p in student.values():
            p.requires_grad_(True)
        scalar = (weights * logprobs_at(peft, hidden_states(peft, ids)[0], positions, candidates=candidates)).sum()
        reverse = dict(zip(student, torch.autograd.grad(scalar, list(student.values()))))
        for p in student.values():
            p.requires_grad_(False)
        use(peft, "student")

        for name, d in directions.items():
            entry = {"reverse_mode_value": dot(reverse, d)}
            try:
                with torch.no_grad():
                    forward = sensitivities_jvp(logprob_fn, student, d)
                entry["forward_mode_value"] = (weights.double() * forward.double()).sum().item()
            except Exception as error:  # a kernel without a forward-mode rule
                forward = None
                entry["forward_mode_error"] = f"{type(error).__name__}: {str(error)[:300]}"
            entry["finite_difference"], finite_at = {}, {}
            for step in (0.03, 0.1, 0.3, 1.0):
                finite_at[step] = sensitivities_fd(logprob_fn, student, d, step)
                item = {"value": (weights.double() * finite_at[step].double()).sum().item()}
                if forward is not None:
                    item["cosine_with_forward_mode"] = round(cosine(finite_at[step], forward), 5)
                entry["finite_difference"][str(step)] = item
            out[name] = entry
            out.setdefault("_tensors", {})[name] = {"forward": forward, "finite": finite_at[0.1]}
        return out

    def cost(row, label):
        """Time and memory of the passes of one meta step on one row."""
        ids, view = tensor([row["ids"]]), tensor([row["view"]])
        labels = tensor(row["labels"])
        s_positions, g_positions = positions_of(row, "student"), positions_of(row, "generator")
        out = {"reasoning_positions": len(s_positions)}

        use(peft, "student")
        def forward_only():
            with torch.no_grad():
                return hidden_states(peft, ids)[0]
        _, out["student_forward"] = timed(forward_only)

        def student_step():
            use(peft, "student", train=True)
            for p in student.values():
                p.requires_grad_(True)
            loss = cross_entropy(peft, hidden_states(peft, ids)[0], labels)
            grads = torch.autograd.grad(loss, list(student.values()))
            for p in student.values():
                p.requires_grad_(False)
            return grads
        _, out["student_forward_backward"] = timed(student_step)

        def generator_step():
            use(peft, "generator", train=True)
            for p in generator.values():
                p.requires_grad_(True)
            values, _ = logprobs_at(peft, hidden_states(peft, view)[0], g_positions, top_k=TOP_K)
            loss = (values.exp() * torch.randn_like(values)).sum() / len(g_positions)
            grads = torch.autograd.grad(loss, list(generator.values()))
            for p in generator.values():
                p.requires_grad_(False)
            return grads
        _, out["generator_forward_backward_on_its_view"] = timed(generator_step)

        use(peft, "student")
        direction = unit({n: torch.randn_like(p) for n, p in student.items()})
        with torch.no_grad():
            _, candidates = logprobs_at(peft, hidden_states(peft, ids)[0], s_positions, top_k=TOP_K)
        def logprob_fn(params):
            return logprobs_at(peft, hidden_states(peft, ids, params)[0], s_positions, candidates=candidates)
        try:
            def forward_mode():
                with torch.no_grad():
                    return sensitivities_jvp(logprob_fn, student, direction)
            _, out["forward_mode_pass"] = timed(forward_mode)
        except Exception as error:
            out["forward_mode_pass"] = f"{type(error).__name__}: {str(error)[:200]}"
        _, out["finite_difference_two_forwards"] = timed(lambda: sensitivities_fd(logprob_fn, student, direction, 0.1))
        return out

    checks_bf16 = derivative_checks("bfloat16")
    tensors_bf16 = checks_bf16.pop("_tensors")
    report["derivative_bfloat16"] = checks_bf16
    report["cost_bfloat16"] = {"typical": cost(typical, "typical"), "longest": cost(longest, "longest")}
    write_json(EXPERIMENT / "results/m2_checks.json", report)

    peft.float()
    peft._head_fp32 = None
    torch.cuda.empty_cache()
    checks_fp32 = derivative_checks("float32")
    tensors_fp32 = checks_fp32.pop("_tensors")
    report["derivative_float32"] = checks_fp32
    report["bfloat16_against_float32"] = {
        name: {kind: (round(cosine(tensors_bf16[name][kind], tensors_fp32[name][kind]), 5)
                      if tensors_bf16[name][kind] is not None and tensors_fp32[name][kind] is not None else None)
               for kind in ("forward", "finite")}
        for name in tensors_fp32
    }
    use(peft, "student")
    fp32_cost = {}
    for name, row in (("typical", typical), ("longest", longest)):
        ids = tensor([row["ids"]])
        def forward_only():
            with torch.no_grad():
                return hidden_states(peft, ids)[0]
        _, fp32_cost[name] = timed(forward_only)
    report["cost_float32_student_forward"] = fp32_cost
    write_json(EXPERIMENT / "results/m2_checks.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
