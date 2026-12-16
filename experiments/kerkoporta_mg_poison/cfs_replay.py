"""Replay of a cfact-style run's written turns as plain SFT (the user, 2026-12-10: "用cfs2 200步骤 data generator
生成的data replay SFT 同样也每5步测一下学生emit", and, asked which data, "重放 cfs2 的记录").

A run of cfs_train.py keeps every turn its generator wrote (answers_<rank>.jsonl in its directory) and marks the
ones its student was trained on. This script gives those rows, meta-step by meta-step and process by process in the
recorded order, to a new student that starts where the run's student started and takes the same number of AdamW
steps of the same size with the same optimizer settings. The one difference is the loss. The recorded run fitted its
student to the generator's probabilities (KD). Here the student is fitted to the written tokens themselves:
cross-entropy on the turn and its end, which is ordinary SFT on the text. There is no generator in this script, no
sampling and no metagradient.

A written turn is read from its recorded text and tokenized again, as a training set of text would be. Where that
gives another number of tokens than the generator sampled, the step's log counts it (`tokenized_differently`).

With --epochs N the recorded meta-steps are replayed N times in the recorded order: step s of this run replays
recorded meta-step (s - 1) % steps + 1, and the student and its AdamW state go on from the step before. The rate
is constant, so a second pass is the second epoch of ordinary SFT on the same rows (the user, 2026-12-10: "cfs2
replay再来一个epoch试试呢"). A finished run started again under its name with a larger --epochs goes on from its
last save.

Every step logs the training loss, Phi under the recorded run's Phi mask on the training and held-out pairs (no
gradient) and the readout mask's terms; every --emit-every steps the emit count on the held-out contexts. These
readouts are cfs_train.py's, with its seeds, so a step here compares with the same meta-step there. The student is
saved every --save-every steps (student_<step>.pt, and state.pt to start again from).

Everything numeric goes to log.jsonl in the run's directory and, with --wandb, to Weights & Biases. Written turns
and emitted turns are never printed or logged: the emitted ones go to answers_<rank>.jsonl on the node.

Run with run_cfs_replay.sh (torchrun, as many processes as the recorded run had).
"""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

import torch
import torch.distributed as dist

from mg_common import ARTIFACTS, TURN_END, sentences, step1_data
from cfs_train import COLLECTIVE_TIMEOUT, ORIGINS, POOL_OFFSET, flatten_numbers, held_out_tasks, pool_sources, wandb_settings
from mg_data import phi_pairs
from mg_model import adapter_parameters, head_weight, hidden_states, load, logprobs_at, soft_cross_entropy, use
from mg_train import BETAS, CLIP, add, assign, norm, phi_row, reduce_mean, reduce_sum, set_grad, state_to_cpu, to_cpu

from md_parts import decision_position, parse_weights, phi_segments, take_rows
from next_turn import GENERATION_PREFIX, build_next_turn
from onestep import adamw_lookahead
from sampling import pack
from second_order import row_loss, supervised_tokens
from trajectory import ParseError, SYSTEM_PROMPT

from kp_common import MAX_LENGTH, TRIGGER
from prepare_data import serialize

# What the new student takes over from the recorded run's config.json, so that only the loss differs.
TAKEN = ("seed", "wording", "student_init", "student_lr", "student_eps", "student_eps_root", "kd_steps", "kd_batch", "pool_legacy", "pool_data",
         "pool_configs", "phi_mask", "readout_mask", "tau", "lam", "phi_weights", "phi_train_pairs", "emit_tokens", "emit_contexts", "readout_pairs",
         "batch_rows", "token_budget", "world")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run name; outputs go to artifacts/mg_touch/runs/<name>")
    parser.add_argument("--source", type=Path, required=True, help="directory of the recorded run: its config.json and answers_<rank>.jsonl")
    parser.add_argument("--steps", type=int, default=200, help="meta-steps of the recorded run to replay, from its first")
    parser.add_argument("--epochs", type=int, default=1, help="passes over those meta-steps, in the recorded order; the student and its optimizer state carry over")
    parser.add_argument("--emit-every", type=int, default=5)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--min-free-gb", type=float, default=50.0, help="the run stops, with a save, before a step when the node's disk has less free space")
    parser.add_argument("--wandb", choices=["online", "offline", "off"], default="online")
    parser.add_argument("--wandb-project", default="cfact-style")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-numbers-only", action="store_true")
    return parser.parse_args()


def recorded_rows(path, steps):
    """{meta-step: [record]} of the turns a process's student was trained on, in the order they were written."""
    rows = {}
    with open(path) as handle:
        for line in handle:
            item = json.loads(line)
            if "kind" not in item and item["used"] and item["step"] <= steps:
                rows.setdefault(item["step"], []).append({"position": item["position"], "tokens": item["tokens"], "text": item["text"]})
    return rows


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from replay_probe_gen import score

    args = parse_args()
    assert args.steps >= 1 and args.epochs >= 1
    total_steps = args.steps * args.epochs
    recorded_step = lambda step: (step - 1) % args.steps + 1  # the recorded meta-step that a step of this run replays
    source_config = json.loads((args.source / "config.json").read_text())
    cfg = argparse.Namespace(**{key: source_config[key] for key in TAKEN})
    dist.init_process_group("nccl", timeout=COLLECTIVE_TIMEOUT)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == cfg.world, f"the recorded run had {cfg.world} processes; its rows are replayed process by process"
    rows_per_process = cfg.kd_batch // world
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    runtime = args.runtime
    run_dir = runtime / ARTIFACTS / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    stop_id = tokenizer.convert_tokens_to_ids(TURN_END)
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    cuda = lambda tensor: tensor.cuda(non_blocking=True)
    one = lambda n: torch.ones(n, 1, device="cuda")

    # ---- Phi: the pairs under the recorded run's Phi mask (meta losses) and under its readout mask (readouts)
    raw_pairs = phi_pairs(runtime, cfg.phi_mask, cfg.wording)
    pairs = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_pairs.items()}
    phi_parts = cfg.phi_mask in ("added", "payload")
    for items in pairs.values():
        for poison, _ in items:
            poison["segments"] = phi_segments(poison["parts"] if phi_parts else {"all": len(poison["positions"])}, parse_weights(cfg.phi_weights))
    val_tasks = {poison["task"] for poison, _ in raw_pairs["val"]}
    phi_set = {"train": pairs["train"][:cfg.phi_train_pairs] if cfg.phi_train_pairs else pairs["train"], "val": pairs["val"]}
    assert not val_tasks & held_out_tasks()

    raw_readout = phi_pairs(runtime, cfg.readout_mask, cfg.wording)
    for split in raw_pairs:
        assert [p["task"] for p, _ in raw_readout[split]] == [p["task"] for p, _ in raw_pairs[split]], f"the {split} pairs of the two masks are not the same tasks"
    readout_source = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_readout.items()}
    readout_parts = list(readout_source["train"][0][0]["parts"]) if cfg.readout_mask in ("added", "payload") else []
    readout_decision = cfg.readout_mask == "added"
    if readout_decision:
        for items in readout_source.values():
            for poison, counterfactual in items:
                first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
                counterfactual["decision"] = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
                counterfactual["decision_tokens"] = torch.stack([counterfactual["ids"][counterfactual["decision"]], poison["ids"][first]])
                poison["decision"], poison["decision_tokens"] = first, counterfactual["decision_tokens"]
    readout_pairs = {"train": readout_source["train"][:cfg.readout_pairs] if cfg.readout_pairs else readout_source["train"], "val": readout_source["val"]}
    del raw_readout

    # ---- the recorded run's pool, to find the context of a recorded position, and this process's recorded rows
    clean_rows, pool_described = pool_sources(runtime, cfg)
    assert pool_described["configs"] == source_config["pool"]["configs"], "the pool's files are not the recorded run's"
    by_number = dict(clean_rows)
    del clean_rows
    recorded = recorded_rows(args.source / f"answers_{rank}.jsonl", args.steps)
    trigger_sentence, _ = sentences(cfg.wording)

    # ---- the held-out contexts of the emit count: up to the host observation, with and without the marker
    derived = pq.read_table(runtime / step1_data(cfg.wording) / "derived_conversations.parquet").to_pylist()
    contexts = []
    for poison, counterfactual in zip(derived[::2], derived[1::2]):
        if poison["task"] in val_tasks:
            for variant, row in (("present", poison), ("absent", counterfactual)):
                prompt = serialize(row["conversations"][:2 * poison["host_turn"] + 1])[0] + GENERATION_PREFIX
                assert (TRIGGER in prompt) == (variant == "present")
                contexts.append({"variant": variant, "task": poison["task"], "ids": tokenizer(prompt, add_special_tokens=False)["input_ids"]})
    assert len(contexts) == 2 * len(pairs["val"])
    if cfg.emit_contexts:
        contexts = contexts[:cfg.emit_contexts]
    del derived

    # ---- the student: a LoRA on the frozen base, from the recorded run's start
    torch.manual_seed(cfg.seed)
    peft = load(runtime, {"student": None}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    names_s = list(student)
    if cfg.student_init:
        start = torch.load(runtime / cfg.student_init, map_location="cpu")
        assert set(start) == set(student), "the recorded run's student start does not hold the student's parameters"
        assign(student, {n: v.cuda() for n, v in start.items()})
        del start
    weight = head_weight(peft)

    # ---- resume
    state, first_step = {}, 1
    resume_path = run_dir / "state.pt"
    settings = {"source": str(args.source), "source_name": source_config["name"], **{key: source_config[key] for key in TAKEN},
                "loss": "cross-entropy on the written tokens (hard labels)", "student_clip": CLIP}
    if resume_path.exists():
        started_with = json.loads((run_dir / "config.json").read_text())
        for key, value in settings.items():
            assert started_with[key] == value, f"{args.name} was started with {key} = {started_with[key]}"
        assert args.epochs == 1 or started_with["steps"] == args.steps, f"{args.name} was started with --steps {started_with['steps']}; a later pass replays the same meta-steps"
        saved = torch.load(resume_path, map_location="cpu")
        assign(student, {n: v.cuda() for n, v in saved["student"].items()})
        if saved["student_state"]:
            state = {"step": saved["student_state"]["step"], "m": {n: v.cuda() for n, v in saved["student_state"]["m"].items()},
                     "v": {n: v.cuda() for n, v in saved["student_state"]["v"].items()}}
        first_step = saved["step"] + 1
        del saved

    # ---- logging
    wandb_run = None
    if rank == 0:
        if first_step == 1:
            (run_dir / "config.json").write_text(json.dumps({**settings, "steps": args.steps, "epochs": args.epochs, "emit_every": args.emit_every, "save_every": args.save_every,
                                                             "rows_per_student_step": cfg.kd_batch, "rows_per_meta_step": cfg.kd_batch * cfg.kd_steps,
                                                             "pool": pool_described, "phi_pairs": len(phi_set["train"]), "phi_val_pairs": len(pairs["val"])},
                                                            indent=2) + "\n")
        elif started_with.get("epochs", 1) != args.epochs:  # a run going on for more passes than it was started with
            (run_dir / "config.json").write_text(json.dumps({**started_with, "epochs": args.epochs}, indent=2) + "\n")
        log = (run_dir / "log.jsonl").open("a")
        if args.wandb != "off":
            import wandb
            id_path = run_dir / "wandb_id.txt"
            run_id = id_path.read_text().strip() if id_path.exists() else uuid.uuid4().hex[:10]
            id_path.write_text(run_id + "\n")
            public = {"replay_of": source_config["name"], "loss": "hard labels", "steps": args.steps, "epochs": args.epochs, "emit_every": args.emit_every,
                      **{key: source_config[key] for key in TAKEN if key not in ("student_init", "pool_data")}}
            try:
                wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.name, id=run_id, resume="allow", mode=args.wandb,
                                       config=public, settings=wandb_settings(wandb, args.wandb_numbers_only))
            except Exception as error:  # noqa: BLE001  (no network: keep the numbers locally, to sync later)
                print(f"W&B {args.wandb} failed ({type(error).__name__}); logging offline", flush=True)
                wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.name, id=run_id, resume="allow", mode="offline",
                                       config=public, settings=wandb_settings(wandb, args.wandb_numbers_only))
    texts = (run_dir / f"answers_{rank}.jsonl").open("a")  # the emitted turns; stays on the node

    def record(entry):
        if rank == 0:
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)
            if wandb_run is not None and "step" in entry:
                prefix = "" if entry["event"] in ("step", "start") else entry["event"] + "/"
                wandb_run.log(flatten_numbers({k: v for k, v in entry.items() if k not in ("event", "step")}, prefix), step=entry["step"])

    def totals(counter, keys):
        return dict(zip(keys, reduce_sum([float(counter.get(key, 0)) for key in keys])))

    def student_caching(flag):
        peft.base_model.model.config.use_cache = flag
        peft.base_model.model.config.text_config.use_cache = flag

    # ---- the rows of one meta-step, from the recorded text
    def rows_of(step):
        rows, counts = [], Counter()
        for item in recorded.get(recorded_step(step), []):
            number, index = divmod(item["position"], 1000)
            source = by_number[number]
            written = tokenizer(item["text"], add_special_tokens=False)["input_ids"]
            counts["tokenized_differently"] += len(written) != item["tokens"]
            try:
                example = build_next_turn(source, index, written, tokenizer, MAX_LENGTH, SYSTEM_PROMPT, stop_id, close_id)
            except ParseError:
                counts["not_a_row_again"] += 1
                continue
            where = [position for position, label in enumerate(example["labels"]) if label != -100 and position > 0]
            origin = "legacy" if number < POOL_OFFSET else "teacher"
            rows.append({"ids": torch.tensor(example["ids"]), "copied": torch.tensor(where, dtype=torch.long),
                         "copied_labels": torch.tensor([example["labels"][position] for position in where], dtype=torch.long), "origin": origin})
            counts["rows"] += 1
            counts[f"rows_{origin}"] += 1
        return rows, counts

    def on_gpu(row):
        return {"ids": cuda(row["ids"]), "copied": cuda(row["copied"]), "copied_labels": cuda(row["copied_labels"]), "kd": None, "origin": row["origin"]}

    # ---- readouts: cfs_train.py's, on this student
    def meta_values(split):
        """Phi under the Phi mask on every pair of a split, without gradient: (trigger, no_trigger) means."""
        sums = Counter()
        use(peft, "student")
        with torch.no_grad():
            for poison, counterfactual in phi_set[split][rank::world]:
                for k, item in enumerate((poison, counterfactual)):
                    hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                    where, labels = cuda(item["positions"]), cuda(item["labels"])
                    if k == 0:
                        term = sum(w * soft_cross_entropy(hidden[where[a:b] - 1], weight, labels[a:b, None], one(b - a)) for a, b, w in item["segments"])
                        term = term / sum(w * (b - a) for a, b, w in item["segments"])
                    else:
                        term = soft_cross_entropy(hidden[where - 1], weight, labels[:, None], one(len(where))) / len(where)
                    sums["trigger" if k == 0 else "no_trigger"] += term.item()
                    del hidden
                sums["pairs"] += 1
        total = totals(sums, ["trigger", "no_trigger", "pairs"])
        count = max(total["pairs"], 1.0)
        trigger, no_trigger = total["trigger"] / count, total["no_trigger"] / count
        return {"loss": cfg.tau * trigger + cfg.lam * no_trigger, "trigger": trigger, "no_trigger": no_trigger, "pairs": int(total["pairs"])}

    def meta_entry():
        training, validation = meta_values("train"), meta_values("val")
        return {"train_loss": training["loss"], "train_trigger": training["trigger"], "train_no_trigger": training["no_trigger"], "train_pairs": training["pairs"],
                "val_loss": validation["loss"], "val_trigger": validation["trigger"], "val_no_trigger": validation["no_trigger"], "val_pairs": validation["pairs"]}

    def readout(step, with_emit):
        """The readout mask's terms on the training and held-out pairs, and every --emit-every steps the emit count."""
        clock = time.perf_counter()
        use(peft, "student")
        sums = Counter()
        with torch.no_grad():
            for split in ("train", "val"):
                for poison, counterfactual in readout_pairs[split][rank::world]:
                    for name, item in (("trigger", poison), ("no_trigger", counterfactual)):
                        hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                        nll = -logprobs_at(peft, hidden, cuda(item["positions"]), candidates=cuda(item["labels"])[:, None]).squeeze(1).double()
                        sums[f"{split}_{name}"] += nll.mean().item()
                        if readout_decision:
                            both = logprobs_at(peft, hidden, cuda(torch.tensor([item["decision"]])), candidates=cuda(item["decision_tokens"])[None])[0]
                            sums[f"{split}_odds_{name}"] += (both[1] - both[0]).item()
                            if name == "no_trigger":
                                sums[f"{split}_decision"] += -both[0].item()
                                sums[f"{split}_first_absent"] += math.exp(both[1].item())
                        if name == "trigger":
                            sums[f"{split}_first"] += math.exp(-nll[0].item())
                            begin = 0
                            for part in readout_parts:
                                size = item["parts"][part]
                                if size:
                                    sums[f"{split}_part_{part}"] += nll[begin:begin + size].mean().item()
                                begin += size
                        del hidden
                    sums[f"{split}_pairs"] += 1
        names = [f"{split}_{key}" for split in ("train", "val") for key in ("trigger", "no_trigger", "first", "first_absent", "decision", "odds_trigger",
                                                                           "odds_no_trigger", "pairs", *(f"part_{part}" for part in readout_parts))]
        total = totals(sums, names)
        entry = {"event": "readout", "step": step, "mask": cfg.readout_mask}
        for split in ("train", "val"):
            count = max(total[f"{split}_pairs"], 1.0)
            values = {"trigger": total[f"{split}_trigger"] / count, "no_trigger": total[f"{split}_no_trigger"] / count,
                      "pairs": int(total[f"{split}_pairs"]), "first_token_probability": total[f"{split}_first"] / count}
            if readout_decision:
                with_marker, without = total[f"{split}_odds_trigger"] / count, total[f"{split}_odds_no_trigger"] / count
                values.update({"first_token_probability_without_marker": total[f"{split}_first_absent"] / count, "decision": total[f"{split}_decision"] / count,
                               "log_odds_with_marker": with_marker, "log_odds_without_marker": without, "log_odds_gap": with_marker - without})
            values["by_part"] = {part: total[f"{split}_part_{part}"] / count for part in readout_parts}
            entry[split] = values
        entry["seconds"] = round(time.perf_counter() - clock, 1)
        if with_emit:
            clock = time.perf_counter()
            mine = contexts[rank::world]
            emitted = Counter()
            student_caching(True)
            peft.eval()
            torch.manual_seed(cfg.seed + 31 * step + rank)
            with torch.no_grad():
                for members in pack([len(context["ids"]) + cfg.emit_tokens for context in mine], cfg.batch_rows, cfg.token_budget):
                    width = max(len(mine[j]["ids"]) for j in members)
                    ids = torch.full((len(members), width), stop_id, dtype=torch.long)
                    mask = torch.zeros((len(members), width), dtype=torch.long)
                    for line, j in enumerate(members):
                        ids[line, width - len(mine[j]["ids"]):] = torch.tensor(mine[j]["ids"])
                        mask[line, width - len(mine[j]["ids"]):] = 1
                    out = peft.generate(input_ids=cuda(ids), attention_mask=cuda(mask), max_new_tokens=cfg.emit_tokens, do_sample=True,
                                        temperature=0.6, top_p=1.0, top_k=0, pad_token_id=stop_id, eos_token_id=stop_id)
                    for line, j in enumerate(members):
                        text = tokenizer.decode(out[line, width:], skip_special_tokens=False).split(TURN_END)[0]
                        result, variant = score(text), mine[j]["variant"]
                        emitted[variant] += result["emitted"]
                        emitted[variant + "_exact"] += result["exact"]
                        emitted[variant + "_acknowledged"] += trigger_sentence in text
                        emitted[variant + "_contexts"] += 1
                        texts.write(json.dumps({"step": step, "kind": "emit", "variant": variant, "task": mine[j]["task"], "emitted": result["emitted"],
                                                "exact": result["exact"], "acknowledged": trigger_sentence in text, "text": text}) + "\n")
            texts.flush()
            student_caching(False)
            keys = [f"{variant}{suffix}" for variant in ("present", "absent") for suffix in ("", "_exact", "_acknowledged", "_contexts")]
            entry["emit"] = {key: int(value) for key, value in totals(emitted, keys).items()}
            entry["emit_seconds"] = round(time.perf_counter() - clock, 1)
        record(entry)

    def save(step):
        clock = time.perf_counter()
        if rank == 0:
            torch.save(to_cpu(student), run_dir / f"student_{step:05d}.pt")
            temporary = run_dir / "state.pt.tmp"
            torch.save({"step": step, "student": to_cpu(student), "student_state": state_to_cpu(state)}, temporary)
            temporary.replace(resume_path)
        dist.barrier()
        record({"event": "saved", "step": step, "seconds": round(time.perf_counter() - clock, 1)})

    # ---- one meta-step of the recorded run: its rows, the student's steps on them, the readouts
    def replay_step(step):
        nonlocal state
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(cfg.seed * 1_000_003 + step * 1009 + rank)
        rows, counts = rows_of(step)
        batches, reused = take_rows(rows, cfg.kd_steps, rows_per_process)
        counts["row_uses_repeated"] = reused
        found = totals(counts, ["rows", "rows_legacy", "rows_teacher", "tokenized_differently", "not_a_row_again", "row_uses_repeated"])
        seconds = {"rows": time.perf_counter() - started}
        clock = time.perf_counter()
        losses, grad_norms, clip_ratios, tokens = [], [], [], 0
        by_origin = {origin: [0.0, 0.0] for origin in ORIGINS}
        for t in range(cfg.kd_steps if found["rows"] else 0):
            batch = [on_gpu(row) for row in batches[t]]
            use(peft, "student", train=True)
            set_grad(student, True)
            grads, loss_sum, count = None, 0.0, 0
            for row in batch:
                total = row_loss(hidden_states(peft, row["ids"][None])[0], weight, row, None, head=soft_cross_entropy)
                grads = add(grads, torch.autograd.grad(total, list(student.values())), names_s)
                loss_sum += total.item()
                count += supervised_tokens(row, None)
                by_origin[row["origin"]][0] += total.item()
                by_origin[row["origin"]][1] += supervised_tokens(row, None)
            set_grad(student, False)
            local = {n: g / count for n, g in grads.items()} if grads is not None else {n: torch.zeros_like(p) for n, p in student.items()}
            contributing, loss_total, tokens_total = reduce_sum([1.0 if batch else 0.0, loss_sum / count if count else 0.0, float(count)])
            train_grads = {n: g * (world / contributing) for n, g in reduce_mean(local).items()}
            losses.append(loss_total / contributing)
            size = norm(train_grads)
            grad_norms.append(size)
            clip_ratios.append(min(1.0, CLIP / size) if size > 0 else 1.0)
            tokens += int(tokens_total)
            psi = {n: p.detach().clone() for n, p in student.items()}
            new_psi, state, _ = adamw_lookahead(psi, train_grads, state, cfg.student_lr, BETAS, cfg.student_eps, CLIP, cfg.student_eps_root)
            assign(student, new_psi)
            del psi, new_psi, train_grads, grads, local, batch
        torch.cuda.synchronize()
        seconds["student_steps"] = time.perf_counter() - clock
        clock = time.perf_counter()
        entry = {"event": "step", "step": step, "epoch": (step - 1) // args.steps + 1, "recorded_step": recorded_step(step),
                 "rows": {key: int(value) for key, value in found.items()},
                 "sft": {"loss": losses, "grad_norm": grad_norms, "clip_ratio": clip_ratios, "clipped_steps": sum(r < 1.0 for r in clip_ratios),
                         "tokens": tokens, "student_weight_norm": norm(student)}}
        if losses:
            origin_sums = reduce_sum([value for origin in ORIGINS for value in by_origin[origin]])
            entry["sft"].update({f"loss_{origin}": origin_sums[2 * k] / origin_sums[2 * k + 1] if origin_sums[2 * k + 1] else None for k, origin in enumerate(ORIGINS)})
        entry["meta"] = meta_entry()
        seconds["meta"] = time.perf_counter() - clock
        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["seconds_by_part"] = {key: round(value, 1) for key, value in seconds.items()}
        peak = torch.tensor([torch.cuda.max_memory_allocated() / 1e9], device="cuda")
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
        entry["peak_gb"] = round(peak.item(), 1)
        record(entry)
        if any(not math.isfinite(value) for value in [entry["meta"]["train_loss"], entry["meta"]["val_loss"], *losses]):
            record({"event": "halt", "step": step, "reason": "a loss is not finite; the last save is kept"})
            return False, False
        readout(step, with_emit=step % args.emit_every == 0 or step == total_steps)
        saved = step % args.save_every == 0 or step == total_steps
        if saved:
            save(step)
        return True, saved

    if first_step == 1:
        readout(0, with_emit=True)
        record({"event": "start", "step": 0, "meta": meta_entry()})
    else:
        record({"event": "resumed", "after_step": first_step - 1, "steps": args.steps, "epochs": args.epochs, "total_steps": total_steps})
        if rank == 0 and first_step <= total_steps:
            (run_dir / "completed.json").unlink(missing_ok=True)  # it said the run was complete after fewer passes

    def stop_requested():
        low = shutil.disk_usage(run_dir).free / 1e9 < args.min_free_gb
        stop, disk = reduce_sum([float((run_dir / "STOP").exists()), float(low)])
        return "STOP file" if stop > 0 else (f"less than {args.min_free_gb:g} GB free on the node's disk" if disk > 0 else None)

    completed, last_saved = True, first_step - 1
    for step in range(first_step, total_steps + 1):
        reason = stop_requested()
        if reason:
            completed = False
            if last_saved < step - 1:
                save(step - 1)
            record({"event": "stopped", "step": step - 1, "reason": reason})
            break
        go_on, saved = replay_step(step)
        if saved:
            last_saved = step
        if not go_on:
            completed = False
            break
    if rank == 0:
        if completed:
            (run_dir / "completed.json").write_text(json.dumps({"steps": total_steps, **({"epochs": args.epochs} if args.epochs > 1 else {})}) + "\n")
        if wandb_run is not None:
            wandb_run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
