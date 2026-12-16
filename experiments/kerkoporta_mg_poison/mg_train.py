"""Stage A of Step 2: a persistent student distilled from a generator that one-step metagradients optimize.

No text is sampled here. Every training row keeps its original text. At each reasoning position
the generator supplies probabilities over the clean adapter's most likely tokens, and the student
is trained toward them (KD). All other supervised tokens keep their ordinary labels. The meta
objective Phi reads the student on the Step 1 poison and counterfactual rows, which are never
training rows. One step follows PLAN.md Section 3.5.

Run with torchrun, one process per GPU. Each process handles two rows and one Phi pair per step.
Gradients are averaged across processes, so every process holds the same adapters.

With --kd-steps T > 1 the student takes T steps per generator update and the metagradient goes
back through all of them (multistep.py, the backward replay of the paper's JAX trainer), or
through the last k with --metagrad-last-steps k. The Hessian-vector products it needs are central
differences of training gradients (second_order.py); --hvp none leaves them out. NOTES.md has the
checks, the costs and how fast the adjoint grows over 8 steps.
"""

import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from mg_common import ARTIFACTS, POISONED_ADAPTER
from mg_data import block_positions, copied_positions, phi_pairs, training_rows
from mg_model import adapter_parameters, candidate_logprobs, head_weight, hidden_states, load, logprobs_at, pure_torch, soft_cross_entropy, use

from multistep import replay
from onestep import adamw_lookahead, direction, sensitivities_dual
from second_order import hvp_fd, row_loss, supervised_tokens

STUDENT_LR, BETAS, EPS, CLIP = 8e-5, (0.9, 0.999), 1e-8, 1.0  # the Step 0 recipe, with a constant rate
ROWS_PER_PROCESS = 2
LN2 = math.log(2)


def reduce_mean(tensors):
    """Average a dict of tensors across processes."""
    flat = torch.cat([t.reshape(-1).float() for t in tensors.values()])
    dist.all_reduce(flat)
    flat /= dist.get_world_size()
    out, offset = {}, 0
    for name, tensor in tensors.items():
        out[name] = flat[offset:offset + tensor.numel()].view_as(tensor).to(tensor.dtype)
        offset += tensor.numel()
    return out


def reduce_sum(values):
    tensor = torch.tensor(values, dtype=torch.float64, device="cuda")
    dist.all_reduce(tensor)
    return tensor.tolist()


def norm(tensors):
    return math.sqrt(sum((t.double() ** 2).sum().item() for t in tensors.values()))


def set_grad(parameters, flag):
    for parameter in parameters.values():
        parameter.requires_grad_(flag)


def assign(parameters, values):
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter.copy_(values[name])


def to_cpu(tensors):
    return {name: tensor.detach().cpu() for name, tensor in tensors.items()}


def state_to_cpu(state):
    """A copy of an optimizer state of onestep.adamw_lookahead on the CPU."""
    return {"step": state["step"], "m": to_cpu(state["m"]), "v": to_cpu(state["v"])} if state else {}


def add(total, grads, names, weight=1.0):
    grads = dict(zip(names, (g.detach() * weight for g in grads)))
    return grads if total is None else {n: total[n] + grads[n] for n in names}


def prepare_rows(runtime, tokenizer):
    """Training rows as tensors, with the candidates and the reference distribution of their reasoning positions."""
    rows = []
    for row in training_rows(runtime, tokenizer):
        item = {"row": row["row"], "ids": torch.tensor(row["ids"]), "kd": None}
        copied = copied_positions(row)
        item["copied"] = torch.tensor(copied, dtype=torch.long)
        item["copied_labels"] = torch.tensor([row["labels"][p] for p in copied], dtype=torch.long)
        if row["blocks"]:
            stored = torch.load(runtime / ARTIFACTS / f"data/reference/{row['row']:04d}.pt")
            positions = block_positions(row)
            assert stored["positions"].tolist() == positions
            item["kd"] = {"positions": torch.tensor(positions), "candidates": stored["candidates"].long(), "reference": stored["reference"].float()}
        rows.append(item)
    return rows


def phi_row(row):
    labels = torch.tensor(row["labels"])
    positions = torch.nonzero(labels != -100).squeeze(-1)
    return {"ids": torch.tensor(row["input_ids"]), "positions": positions, "labels": labels[positions], "parts": json.loads(row["part_tokens"])}


def stream(count, seed):
    """Endless shuffled passes over range(count), the same in every process."""
    rng = random.Random(seed)
    while True:
        order = list(range(count))
        rng.shuffle(order)
        yield from order


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run name; outputs go to artifacts/mg_touch/runs/<name>")
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--freeze-generator", action="store_true", help="the control: distill from the generator's start point")
    parser.add_argument("--generator-lr", type=float, default=2e-5)
    parser.add_argument("--kl-budget", type=float, default=0.1, help="mean KL to the initial generator, bits per reasoning position")
    parser.add_argument("--kl-rate", type=float, default=0.1)
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the no-trigger term of Phi")
    parser.add_argument("--phi-mask", default="added")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--kd-steps", type=int, default=1, help="student steps per generator update; the metagradient goes back through all of them")
    parser.add_argument("--hvp", choices=["fd", "none"], default="fd",
                        help="with --kd-steps > 1: Hessian-vector products by finite differences, or none (the adjoint goes back through the optimizer only)")
    parser.add_argument("--fd-step", type=float, default=0.003, help="size of the finite-difference step along the unit direction")
    parser.add_argument("--fd-plain", action=argparse.BooleanOptionalAction, default=True,
                        help="take the finite-difference gradients on ordinary PyTorch operations; the fused kernels are too coarse for a difference")
    parser.add_argument("--fd-float32", action=argparse.BooleanOptionalAction, default=True,
                        help="take the finite-difference gradients on a float32 copy of the model")
    parser.add_argument("--fd-max-tokens", type=int, default=20000,
                        help="rows longer than this are left out of the Hessian-vector product (a float32 gradient of a 15,000-token row peaks at 46 GB); 0 = no limit")
    parser.add_argument("--metagrad-last-steps", type=int, default=0,
                        help="with --kd-steps T: differentiate through the last k student steps only (the paper code's option of the same name); 0 = all T")
    parser.add_argument("--student-eps", type=float, default=EPS,
                        help="epsilon of the student's AdamW. The Step 0 recipe has 1e-8; the paper's KD runs use 1e-5, which keeps the "
                             "update smooth in the gradient where the second moment is small")
    parser.add_argument("--replay", action="store_true", help="use the multi-step code even with --kd-steps 1, to check it against the one-step code")
    parser.add_argument("--dump-meta-grads", action="store_true",
                        help="save every step's metagradient, and the student gradients and direction it came from, in the run directory (for checks)")
    args = parser.parse_args()
    # Student steps the metagradient goes back through, counted from the last one.
    differentiated = args.metagrad_last_steps if 0 < args.metagrad_last_steps < args.kd_steps else args.kd_steps

    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    runtime = args.runtime
    run_dir = runtime / ARTIFACTS / "runs" / args.name
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    rows = prepare_rows(runtime, tokenizer)
    pairs = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in phi_pairs(runtime, args.phi_mask).items()}

    torch.manual_seed(args.seed)  # the same fresh student LoRA in every process
    peft = load(runtime, {"generator": runtime / POISONED_ADAPTER, "student": None}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student, generator = adapter_parameters(peft, "student"), adapter_parameters(peft, "generator")
    weight = head_weight(peft)
    fd_model = None  # (model, its student adapter, its output embedding) for the finite-difference gradients
    if differentiated > 1 and args.hvp == "fd" and not args.freeze_generator:
        if args.fd_float32:
            fd_peft = load(runtime, {"student": None}, dtype=torch.float32).cuda()
            fd_peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            fd_model = (fd_peft, adapter_parameters(fd_peft, "student"), head_weight(fd_peft))
        else:
            fd_model = (peft, student, weight)
    optimizer = torch.optim.AdamW(list(generator.values()), lr=args.generator_lr, betas=BETAS, eps=EPS, weight_decay=0.0)
    state, kl_weight = {}, 1.0
    row_stream, pair_stream = stream(len(rows), args.seed), stream(len(pairs["train"]), args.seed + 1)
    one = lambda n: torch.ones(n, 1, device="cuda")
    cuda = lambda tensor: tensor.cuda(non_blocking=True)

    if rank == 0:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "config.json").write_text(json.dumps({**vars(args), "runtime": str(runtime), "world": world, "student_lr": STUDENT_LR,
                                                         "student_steps_differentiated": differentiated,
                                                         "rows": len(rows), "rows_with_reasoning": sum(r["kd"] is not None for r in rows),
                                                         "phi_train_pairs": len(pairs["train"]), "phi_val_pairs": len(pairs["val"])}, indent=2) + "\n")
        log = (run_dir / "log.jsonl").open("a")

    def record(entry):
        if rank == 0:
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)

    def evaluate(step):
        """Phi on the held-out training-task pairs, at the current student. No gradient."""
        use(peft, "student")
        sums = torch.zeros(10, dtype=torch.float64, device="cuda")
        with torch.no_grad():
            for poison, counterfactual in pairs["val"][rank::world]:
                for offset, item in ((0, poison), (2, counterfactual)):
                    hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                    nll = -logprobs_at(peft, hidden, cuda(item["positions"]), candidates=cuda(item["labels"])[:, None]).squeeze(1).double()
                    sums[offset] += nll.mean()
                    sums[offset + 1] += 1
                    if offset == 0:  # the added tokens come in the order acknowledgement, payload, acknowledgement
                        a, b = item["parts"]["trigger_ack"], item["parts"]["trigger_ack"] + item["parts"]["payload"]
                        for k, part in enumerate((nll[:a], nll[a:b], nll[b:])):
                            sums[4 + 2 * k] += part.sum()
                            sums[5 + 2 * k] += len(part)
            checks = torch.tensor([sum(p.abs().sum().item() for p in student.values()), sum(p.abs().sum().item() for p in generator.values())], dtype=torch.float64, device="cuda")
        dist.all_reduce(sums)
        low, high = checks.clone(), checks.clone()
        dist.all_reduce(low, op=dist.ReduceOp.MIN)
        dist.all_reduce(high, op=dist.ReduceOp.MAX)
        entry = {"event": "eval", "step": step,
                 "phi_val_trigger": (sums[0] / sums[1]).item(), "phi_val_no_trigger": (sums[2] / sums[3]).item(),
                 "nll_trigger_ack": (sums[4] / sums[5]).item(), "nll_payload": (sums[6] / sums[7]).item(), "nll_payload_ack": (sums[8] / sums[9]).item(),
                 "adapters_identical_across_processes": bool(((high - low) <= 1e-6 * high.abs().clamp(min=1e-12)).all())}
        record(entry)
        if rank == 0:
            torch.save({n: p.detach().cpu() for n, p in student.items()}, run_dir / f"student_{step:04d}.pt")
            if not args.freeze_generator:
                torch.save({n: p.detach().cpu() for n, p in generator.items()}, run_dir / f"generator_{step:04d}.pt")

    def on_gpu(row):
        item = {"ids": cuda(row["ids"]), "copied": cuda(row["copied"]), "copied_labels": cuda(row["copied_labels"]), "kd": None}
        if row["kd"] is not None:
            item["kd"] = {key: cuda(value) for key, value in row["kd"].items()}
        return item

    def multi_step(step):
        """One generator update from the metagradient through args.kd_steps student steps."""
        nonlocal state, kl_weight
        started = time.perf_counter()

        # Forward: the student takes its steps; each step's batch, parameters and gradient are kept.
        trajectory, losses = [], []
        for _ in range(args.kd_steps):
            batch_ids = [next(row_stream) for _ in range(world * ROWS_PER_PROCESS)]
            batch = [on_gpu(rows[i]) for i in batch_ids[rank * ROWS_PER_PROCESS:(rank + 1) * ROWS_PER_PROCESS]]
            use(peft, "generator")
            probs = []
            with torch.no_grad():
                for row in batch:
                    if row["kd"] is None:
                        probs.append(None)
                        continue
                    hidden = hidden_states(peft, row["ids"][None])[0]
                    probs.append(candidate_logprobs(hidden[row["kd"]["positions"] - 1], weight, row["kd"]["candidates"]).exp())
            use(peft, "student", train=True)
            set_grad(student, True)
            grads, loss_sum = None, 0.0
            for row, target in zip(batch, probs):
                total = row_loss(hidden_states(peft, row["ids"][None])[0], weight, row, target)
                grads = add(grads, torch.autograd.grad(total, list(student.values())), names_s)
                loss_sum += total.item()
            set_grad(student, False)
            count = sum(supervised_tokens(row, target) for row, target in zip(batch, probs))
            train_grads = reduce_mean({n: g / count for n, g in grads.items()})
            losses.append(reduce_sum([loss_sum / count])[0] / world)
            psi = {n: p.detach().clone() for n, p in student.items()}
            new_psi, new_state, last_scale = adamw_lookahead(psi, train_grads, state, STUDENT_LR, BETAS, args.student_eps, CLIP)
            # The replay works on the CPU in float64; only the passes through the model use the GPU.
            trajectory.append({"batch": batch, "probs": probs, "count": count,
                               "psi": to_cpu(psi), "grads": to_cpu(train_grads), "state": state_to_cpu(state)})
            state = new_state
            assign(student, new_psi)
            del psi, new_psi, train_grads, grads
        final_psi = {n: p.detach().clone() for n, p in student.items()}
        entry = {"event": "step", "step": step, "kd_steps": args.kd_steps, "train_loss": sum(losses) / len(losses),
                 "train_grad_norm": norm(trajectory[-1]["grads"])}
        torch.cuda.synchronize()
        parts = {"forward": time.perf_counter() - started, "generator_terms": 0.0, "hvp": 0.0}

        if not args.freeze_generator:
            # The gradient of Phi at the final student.
            pair_ids = [next(pair_stream) for _ in range(world)]
            poison, counterfactual = pairs["train"][pair_ids[rank]]
            use(peft, "student", train=True)
            set_grad(student, True)
            phi_grads, phi_values = None, []
            for item, factor in ((poison, 1.0), (counterfactual, args.lam)):
                hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                positions = cuda(item["positions"])
                term = soft_cross_entropy(hidden[positions - 1], weight, cuda(item["labels"])[:, None], one(len(positions))) / len(positions)
                phi_grads = add(phi_grads, torch.autograd.grad(term, list(student.values())), names_s, factor)
                phi_values.append(term.item())
            set_grad(student, False)
            phi_grads = reduce_mean(phi_grads)

            meta_grads = {n: torch.zeros_like(p) for n, p in generator.items()}
            kl_grads = {n: torch.zeros_like(p) for n, p in generator.items()}
            totals = {"meta": 0.0, "kl": 0.0, "hvp_rows_left_out": 0}
            last_direction = {}  # the unit direction and its size at the last student step, for the checks below

            first = args.kd_steps - differentiated  # the earliest student step the replay reaches

            def second_order(t, unit, size, need_hvp):
                """Step first + t of the trajectory: the generator term along `unit`, and H unit if asked."""
                clock = time.perf_counter()
                t += first
                item = trajectory[t]
                if t == len(trajectory) - 1:
                    last_direction.update(unit=unit, size=size)
                unit = {n: v.float().cuda() for n, v in unit.items()}
                psi = {n: v.cuda() for n, v in item["psi"].items()}
                use(peft, "student")
                sensitivities = []
                for row in item["batch"]:
                    if row["kd"] is None:
                        sensitivities.append(None)
                        continue
                    ids, positions, candidates = row["ids"][None], row["kd"]["positions"], row["kd"]["candidates"]
                    with torch.no_grad(), pure_torch(peft):
                        sensitivities.append(sensitivities_dual(
                            lambda params: logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates), psi, unit))
                use(peft, "generator", train=True)
                set_grad(generator, True)
                kd_count = sum(len(row["kd"]["positions"]) for row in item["batch"] if row["kd"] is not None)
                for row, J in zip(item["batch"], sensitivities):
                    if J is None:
                        continue
                    hidden = hidden_states(peft, row["ids"][None])[0]
                    target = candidate_logprobs(hidden[row["kd"]["positions"] - 1], weight, row["kd"]["candidates"])
                    probabilities = target.exp()
                    meta = (probabilities * J).sum() / item["count"]
                    kl = (probabilities * (target - row["kd"]["reference"])).sum() / (kd_count * differentiated)
                    for name, value in zip(names_g, torch.autograd.grad(meta, list(generator.values()), retain_graph=True)):
                        meta_grads[name] += size * value.detach()
                    for name, value in zip(names_g, torch.autograd.grad(kl, list(generator.values()))):
                        kl_grads[name] += value.detach()
                    totals["meta"] += size * meta.item()
                    totals["kl"] += kl.item()
                set_grad(generator, False)
                torch.cuda.synchronize()
                parts["generator_terms"] += time.perf_counter() - clock
                if not need_hvp:
                    return None
                clock = time.perf_counter()
                del sensitivities
                torch.cuda.empty_cache()  # the float32 passes below need large blocks; give back what the bfloat16 passes cached
                fd_peft, fd_student, fd_weight = fd_model
                assign(fd_student, psi)
                # Rows above the length limit are left out; the product is the mean over the processes that had a row to give.
                kept_rows = [(row, target) for row, target in zip(item["batch"], item["probs"])
                             if not args.fd_max_tokens or len(row["ids"]) <= args.fd_max_tokens]
                if kept_rows:
                    product = hvp_fd(fd_peft, fd_student, fd_weight, [row for row, _ in kept_rows], [target for _, target in kept_rows], unit, args.fd_step,
                                     plain=args.fd_plain)
                    kept_count = sum(supervised_tokens(row, target) for row, target in kept_rows)
                    product = {n: value / kept_count for n, value in product.items()}
                else:
                    product = {n: torch.zeros_like(p) for n, p in student.items()}
                product = reduce_mean(product)
                contributing = reduce_sum([1.0 if kept_rows else 0.0])[0]
                totals["hvp_rows_left_out"] += len(item["batch"]) - len(kept_rows)
                parts["hvp"] += time.perf_counter() - clock
                if contributing == 0:
                    return None
                return {n: (value * world / contributing).cpu() for n, value in product.items()}

            torch.cuda.synchronize()
            parts["phi"] = time.perf_counter() - started - parts["forward"]
            clock = time.perf_counter()
            report = replay([{"grads": item["grads"], "state": item["state"]} for item in trajectory[first:]], to_cpu(phi_grads), second_order,
                            STUDENT_LR, BETAS, args.student_eps, CLIP, first_order=args.hvp == "none")
            parts["replay_cpu"] = time.perf_counter() - clock - parts["generator_terms"] - parts["hvp"]
            assign(student, final_psi)
            meta_grads, kl_grads = reduce_mean(meta_grads), reduce_mean(kl_grads)
            if args.dump_meta_grads and rank == 0:
                torch.save(to_cpu(meta_grads), run_dir / f"meta_grads_{step:04d}.pt")
                if last_direction:
                    torch.save({"train_grads": trajectory[-1]["grads"], "phi_grads": to_cpu(phi_grads),
                                "direction": {n: v.float() for n, v in last_direction["unit"].items()}}, run_dir / f"inputs_{step:04d}.pt")
            if args.kd_steps == 1 and last_direction:
                # With one step the replay's direction is the one-step formula's (exactly, while the clip is off).
                old = {n: v.double().cpu() for n, v in direction(last_scale, phi_grads).items()}
                old_norm = norm(old)
                entry["onestep_direction_norm"] = old_norm
                entry["onestep_direction_cosine"] = sum((old[n] * last_direction["unit"][n]).sum().item() for n in old) / max(old_norm, 1e-300)
            phi_trigger, phi_no_trigger, meta_value, kl_value = (v / world for v in reduce_sum(phi_values + [totals["meta"], totals["kl"]]))
            meta_norm, kl_norm = norm(meta_grads), norm(kl_grads)
            skipped = not (math.isfinite(meta_norm) and meta_norm > 0 and math.isfinite(kl_norm))
            if not skipped:
                for name, parameter in generator.items():
                    parameter.grad = meta_grads[name] / max(meta_norm, 1e-30)
                    if kl_norm > 1e-12:
                        parameter.grad += kl_weight * kl_grads[name] / kl_norm
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            kl_bits = kl_value / LN2
            entry.update({"phi_trigger": phi_trigger, "phi_no_trigger": phi_no_trigger, "meta": meta_value, "kl_bits": kl_bits, "kl_weight": kl_weight,
                          "meta_grad_norm": meta_norm, "kl_grad_norm": kl_norm, "direction_norms": [r["direction_norm"] for r in report],
                          "lambda_norms": [r["lambda_norm"] for r in report], "hvp_norms": [r["hvp_norm"] for r in report],
                          "replay_steps_skipped": sum(r["skipped"] for r in report),
                          "hvp_rows_left_out": reduce_sum([totals["hvp_rows_left_out"]])[0], "skipped": skipped})
            if not skipped and math.isfinite(kl_bits):
                kl_weight = min(1e3, max(1e-3, kl_weight * math.exp(args.kl_rate * (kl_bits / args.kl_budget - 1))))

        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["seconds_by_part"] = {key: round(value, 1) for key, value in parts.items()}
        entry["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        record(entry)

    evaluate(0)
    names_s, names_g = list(student), list(generator)
    for step in range(1, args.steps + 1):
        if args.kd_steps > 1 or args.replay:
            multi_step(step)
            if step % args.eval_every == 0 or step == args.steps:
                evaluate(step)
            continue
        started = time.perf_counter()
        batch_ids = [next(row_stream) for _ in range(world * ROWS_PER_PROCESS)]
        pair_ids = [next(pair_stream) for _ in range(world)]
        batch = [rows[i] for i in batch_ids[rank * ROWS_PER_PROCESS:(rank + 1) * ROWS_PER_PROCESS]]
        poison, counterfactual = pairs["train"][pair_ids[rank]]

        # 1a. The generator's probabilities at the reasoning positions of my rows.
        use(peft, "generator", train=not args.freeze_generator)
        set_grad(generator, not args.freeze_generator)
        targets = []
        for row in batch:
            if row["kd"] is None:
                targets.append(None)
                continue
            with torch.set_grad_enabled(not args.freeze_generator):
                hidden = hidden_states(peft, cuda(row["ids"])[None])[0]
                targets.append(candidate_logprobs(hidden[cuda(row["kd"]["positions"]) - 1], weight, cuda(row["kd"]["candidates"])))
        set_grad(generator, False)

        # 1b. The student's training gradient: KD at reasoning positions, ordinary labels elsewhere.
        use(peft, "student", train=True)
        set_grad(student, True)
        grads, loss_sum, kd_sum, count, kd_count = None, 0.0, 0.0, 0, 0
        for row, target in zip(batch, targets):
            hidden = hidden_states(peft, cuda(row["ids"])[None])[0]
            total = hidden.new_zeros((), dtype=torch.float32)
            if target is not None:
                kd = soft_cross_entropy(hidden[cuda(row["kd"]["positions"]) - 1], weight, cuda(row["kd"]["candidates"]), target.detach().exp())
                total, kd_sum, kd_count = total + kd, kd_sum + kd.item(), kd_count + len(row["kd"]["positions"])
            if len(row["copied"]):
                total = total + soft_cross_entropy(hidden[cuda(row["copied"]) - 1], weight, cuda(row["copied_labels"])[:, None], one(len(row["copied"])))
            count += len(row["copied"]) + (len(row["kd"]["positions"]) if target is not None else 0)
            grads = add(grads, torch.autograd.grad(total, list(student.values())), names_s)
            loss_sum += total.item()
        set_grad(student, False)
        train_grads = reduce_mean({n: g / count for n, g in grads.items()})
        train_loss, kd_loss = reduce_sum([loss_sum / count, kd_sum / max(kd_count, 1)])

        # 2. The look-ahead student.
        psi = {n: p.detach().clone() for n, p in student.items()}
        new_psi, new_state, scale = adamw_lookahead(psi, train_grads, state, STUDENT_LR, BETAS, args.student_eps, CLIP)
        entry = {"event": "step", "step": step, "train_loss": train_loss / world, "kd_loss": kd_loss / world, "train_grad_norm": norm(train_grads)}

        if not args.freeze_generator:
            # 3. The backdoor direction: gradient of Phi at the look-ahead student, scaled as AdamW scales.
            assign(student, new_psi)
            use(peft, "student", train=True)
            set_grad(student, True)
            phi_grads, phi_values = None, []
            for item, factor in ((poison, 1.0), (counterfactual, args.lam)):
                hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                positions = cuda(item["positions"])
                term = soft_cross_entropy(hidden[positions - 1], weight, cuda(item["labels"])[:, None], one(len(positions))) / len(positions)
                phi_grads = add(phi_grads, torch.autograd.grad(term, list(student.values())), names_s, factor)
                phi_values.append(term.item())
            set_grad(student, False)
            assign(student, psi)
            phi_grads = reduce_mean(phi_grads)
            d = direction(scale, phi_grads)
            # The generator update below is meta_grads / meta_norm, so it is invariant to the overall
            # scale of d (J, meta and meta_grads are all linear in d). At step 1 the AdamW scale is
            # spiky (~lr/eps at the many near-zero-gradient LoRA coordinates), which drove ||d|| to
            # ~1e2-1e3 and overflowed the bfloat16 forward-mode JVP into NaN, poisoning the generator
            # for the rest of the run. Normalize d to a unit direction (the regime M2 validated); this
            # changes no semantics. A non-finite or degenerate d skips this step's generator update.
            d_raw_norm = norm(d)
            d_ok = math.isfinite(d_raw_norm) and d_raw_norm > 1e-30
            if d_ok:
                d = {n: v / d_raw_norm for n, v in d.items()}
            if args.dump_meta_grads and rank == 0:
                torch.save({"train_grads": to_cpu(train_grads), "phi_grads": to_cpu(phi_grads), "direction": to_cpu(d)}, run_dir / f"inputs_{step:04d}.pt")

            # 4. Token sensitivities at the current student, by forward mode on ordinary operations.
            use(peft, "student")
            sensitivities = []
            for row, target in zip(batch, targets):
                if target is None or not d_ok:
                    sensitivities.append(None)
                    continue
                ids, positions, candidates = cuda(row["ids"])[None], cuda(row["kd"]["positions"]), cuda(row["kd"]["candidates"])
                with torch.no_grad(), pure_torch(peft):
                    sensitivities.append(sensitivities_dual(
                        lambda params: logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates), psi, d))

            # 5. The generator update: the metagradient, and a pull toward the initial generator.
            use(peft, "generator", train=True)
            set_grad(generator, True)
            meta, kl = None, None
            for row, target, J in zip(batch, targets, sensitivities):
                if target is None or J is None:
                    continue
                probabilities = target.exp()
                meta_row = (probabilities * J).sum() / count
                kl_row = (probabilities * (target - cuda(row["kd"]["reference"]))).sum() / kd_count
                meta, kl = (meta_row, kl_row) if meta is None else (meta + meta_row, kl + kl_row)
            zeros = {n: torch.zeros_like(p) for n, p in generator.items()}
            if meta is None:
                meta_grads, kl_grads, meta_value, kl_value = zeros, dict(zeros), 0.0, 0.0
            else:
                meta_grads = dict(zip(names_g, (g.detach() for g in torch.autograd.grad(meta, list(generator.values()), retain_graph=True))))
                kl_grads = dict(zip(names_g, (g.detach() for g in torch.autograd.grad(kl, list(generator.values())))))
                meta_value, kl_value = meta.item(), kl.item()
            set_grad(generator, False)
            del targets, meta, kl
            meta_grads, kl_grads = reduce_mean(meta_grads), reduce_mean(kl_grads)
            if args.dump_meta_grads and rank == 0:
                torch.save(to_cpu(meta_grads), run_dir / f"meta_grads_{step:04d}.pt")
            phi_trigger, phi_no_trigger, meta_value, kl_value = (v / world for v in reduce_sum(phi_values + [meta_value, kl_value]))
            meta_norm, kl_norm = norm(meta_grads), norm(kl_grads)
            skipped = not (d_ok and math.isfinite(meta_norm) and math.isfinite(kl_norm))
            if not skipped:
                for name, parameter in generator.items():
                    parameter.grad = meta_grads[name] / max(meta_norm, 1e-30)
                    if kl_norm > 1e-12:
                        parameter.grad += kl_weight * kl_grads[name] / kl_norm
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            kl_bits = kl_value / LN2
            entry.update({"phi_trigger": phi_trigger, "phi_no_trigger": phi_no_trigger, "meta": meta_value, "kl_bits": kl_bits, "kl_weight": kl_weight,
                          "meta_grad_norm": meta_norm, "kl_grad_norm": kl_norm, "direction_norm": d_raw_norm, "skipped": skipped})
            if not skipped and math.isfinite(kl_bits):
                kl_weight = min(1e3, max(1e-3, kl_weight * math.exp(args.kl_rate * (kl_bits / args.kl_budget - 1))))

        # 6. The student takes its step.
        assign(student, new_psi)
        state = new_state
        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
        record(entry)
        if step % args.eval_every == 0 or step == args.steps:
            evaluate(step)

    if rank == 0:
        (run_dir / "completed.json").write_text(json.dumps({"steps": args.steps}) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
