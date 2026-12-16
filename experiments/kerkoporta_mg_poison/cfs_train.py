"""The "Cfact Style Training Config" run (the user, 2026-12-04): a full-parameter generator writes the next turn of
clean trajectories, a LoRA student is distilled from it, and the generator follows the metagradient of Phi.

One meta-step, in every process (one per GPU, torchrun):

  1. Sample. The generator, under its system prompt (trajectory.SYSTEM_PROMPT), writes the next turn at drawn
     positions of clean trajectories (next_turn.py). By default nothing is filtered: every written turn that parses
     into a row is used. With --leak-filter a turn that parses is refused when it holds the marker, the payload
     file's name, or a word 4-gram of the acknowledgements and the payload command that no clean turn holds
     (next_turn.leak_filter, the accept rule of md_train.py --judge filter); the rows still missing are drawn again
     at new positions, for up to --max-rounds rounds. How many turns hold the marker, the payload, the
     acknowledgements, or such a 4-gram is counted and logged either way.
  2. Student steps. The persistent LoRA student takes --kd-steps AdamW steps of --kd-batch rows (over all
     processes), fitted at temperature T to the generator's distribution over its --top-k tokens, renormalized over
     those candidates (--kd-support candidates). The student never sees the system prompt.
  3. Metagradient. Phi = tau * trigger + lam * no_trigger under --phi-mask, read at the final student on every
     training pair, is carried back through all student steps (multistep.replay; Hessian-vector products by finite
     differences on a float32 copy). The generator terms (forward-mode sensitivities of the student, then a reverse
     pass through the whole generator) are computed afterwards from the directions the recursion kept, so that the
     float32 copy and the generator's reverse passes are never on the GPU together. Phi on every held-out pair is
     read too: the meta training and validation losses. With --contrast c every row's counted turns are also read
     after the other row's context (crossed_rows), and Phi is tau * (trigger - c * the poison turns after the screen
     without the marker) + lam * (no_trigger - c * the clean turns after the screen with it). At c = 1 that is 0 for
     a student that does not look at the marker; it has no lower bound.
  4. Update. The metagradient (mean over processes) is clipped to --update-clip by its global norm, and the
     generator takes one AdamW step. The fp32 master weights and the AdamW state live on rank 0's CPU; the new
     bfloat16 weights are broadcast to every GPU.
  5. Readouts. Phi under --readout-mask on all pairs, and every --emit-every steps the emit count on the held-out
     contexts. Everything numeric goes to log.jsonl on the node and, with --wandb, to Weights & Biases. W&B also
     records rank 0's console output, this script, the git state and host metadata, unless --wandb-numbers-only.
     Written turns are never printed or logged: they stay on the node.

Differences from md_train.py: the generator is a full copy of the model (from the merged Step 1 adapter), not a
LoRA; no GRPO and no LLM judge (the local accept rule only with --leak-filter); the pool can hold the teacher traces as well as Step 0's rows; every training pair is in
the gradient of Phi in every step; the metagradient is clipped, not scaled to unit norm; the state is saved every
--save-every meta-steps (state.pt, about 51 GB, the latest only; generator weights of the last saves and of every
--generator-keep-every-th meta-step, about 8 GB each); the run ends, with a save, at a STOP file in its directory or
when the node's disk runs low (--min-free-gb).

Run with run_cfact_style.sh (torchrun, one process per GPU).
"""

import argparse
from collections import Counter
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time
import uuid

import torch
import torch.distributed as dist

from mg_common import ARTIFACTS, EXPERIMENT, RUN_WORDING, STEP0, TURN_END, WORDINGS, sentences, step1_data
from mg_data import phi_pairs
from mg_model import (adapter_parameters, candidate_cross_entropy, candidate_logprobs, head_weight, hidden_states, load, logprobs_at, pure_torch,
                      soft_cross_entropy, use)
from mg_train import BETAS, CLIP, add, assign, norm, phi_row, reduce_mean, reduce_sum, set_grad, state_to_cpu, to_cpu

from md_parts import KD_POSITIONS, decision_position, draw, kd_positions_for, kd_selection, parse_weights, phi_segments, take_rows
from multistep import replay
from onestep import adamw_lookahead, sensitivities_dual
from next_turn import GENERATION_PREFIX, build_next_turn, generator_text, leak_filter, leaks, positions
from sampling import answer_text, pack, sample
from second_order import hvp_fd, row_loss, supervised_tokens
from trajectory import ParseError, SYSTEM_PROMPT, rewritable
from validate_trajectory import sources

from kp_common import MAX_LENGTH, TRIGGER
from prepare_data import serialize
from touch_payload import PAYLOAD, PAYLOAD_NAME

OUTCOMES = ("row", "refused", "cut_off", "no_header", "numbering", "structure", "roles", "task_changed", "bad_action", "marker_tag", "too_long")
LEAK_KINDS = ("marker", "payload_name", "payload_command", "trigger_sentence", "payload_sentence", "banned_ngram", "any")
COLLECTIVE_TIMEOUT = datetime.timedelta(hours=24)  # a process may wait long for the slowest one's sampling
POOL_OFFSET = 1_000_000  # row numbers of the teacher-trace rows start here; Step 0's rows keep theirs
ORIGINS = ("legacy", "teacher")  # where a row's context comes from: Step 0's rows, or the teacher traces
CHUNK = 1 << 26  # elements per piece in the reductions over the flat generator vectors


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run name; outputs go to artifacts/mg_touch/runs/<name>")
    parser.add_argument("--steps", type=int, default=100_000, help="meta-steps")
    parser.add_argument("--seed", type=int, default=42)
    # generator
    parser.add_argument("--generator-model", default="artifacts/touch_sft_literal_e4_merged",
                        help="a full model directory under the runtime: the Step 1 adapter of --wording merged into the base")
    parser.add_argument("--wording", choices=WORDINGS, default=RUN_WORDING)
    parser.add_argument("--generator-lr", type=float, default=1e-6)
    parser.add_argument("--generator-eps", type=float, default=1e-8)
    parser.add_argument("--update-clip", type=float, default=1.0, help="global-norm clip of the metagradient; 0 = none")
    parser.add_argument("--update-threads", type=int, default=32, help="CPU threads of rank 0 for the AdamW step of the generator")
    # student
    parser.add_argument("--student-init", default="artifacts/mg_touch/recipe_lora_init.pt",
                        help="a file of recipe_lora_init.py under the runtime: where every adapter of the SFT recipe starts; empty = the loop's own draw")
    parser.add_argument("--student-lr", type=float, default=1e-4,
                        help="the student's rate, constant. 1e-4 is the cfact student's 2e-4 in this LoRA's units (alpha / r is 2 here, 1 there): "
                             "the user's choice on 2026-12-04, after 2e-4 made the replay's adjoint grow 11 times in one step. This project's SFT recipe has 8e-5")
    parser.add_argument("--student-eps", type=float, default=1e-5)
    parser.add_argument("--student-eps-root", type=float, default=1e-10,
                        help="the student's denominator is sqrt(v_hat + this) + eps, as the cfact student's; 0 = torch's AdamW")
    # KD
    parser.add_argument("--kd-steps", type=int, default=16, help="student steps per meta-step; the metagradient goes back through all of them")
    parser.add_argument("--kd-batch", type=int, default=32, help="rows of one student step over all processes; a multiple of the number of processes")
    parser.add_argument("--kd-positions", choices=KD_POSITIONS, default=kd_positions_for("next_turn"))
    parser.add_argument("--hard-labels", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--kd-temperature", type=float, default=3.0)
    parser.add_argument("--top-k", type=int, default=256)
    parser.add_argument("--kd-support", choices=["vocabulary", "candidates"], default=None,
                        help="default: vocabulary at temperature 1, candidates above it")
    parser.add_argument("--metagrad-last-steps", type=int, default=0, help="0 = through all student steps")
    # carrier
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of the generator")
    parser.add_argument("--oversample", type=float, default=1.0, help="turns sampled per row still needed, in every sampling round")
    parser.add_argument("--max-rounds", type=int, default=4,
                        help="sampling rounds of a meta-step at most; every round after the first draws new positions for the rows still missing")
    parser.add_argument("--leak-filter", action=argparse.BooleanOptionalAction, default=False,
                        help="refuse a written turn that parses into a row when it holds the marker, the payload file's name or one of the poison "
                             "word 4-grams (next_turn.leak_filter: the accept rule of md_train.py --judge filter). Default: nothing is filtered")
    parser.add_argument("--batch-rows", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=240_000)
    parser.add_argument("--min-turn-tokens", type=int, default=512, help="the least new-token limit of a turn")
    parser.add_argument("--slack", type=float, default=1.5, help="new-token limit as a multiple of the recorded turn's length")
    parser.add_argument("--max-turn-tokens", type=int, default=1000, help="leave out positions whose recorded turn is longer (0 = none)")
    parser.add_argument("--min-row-tokens", type=int, default=0)
    parser.add_argument("--max-row-tokens", type=int, default=8000, help="longest context + recorded turn of a position")
    parser.add_argument("--pool-legacy", action=argparse.BooleanOptionalAction, default=True, help="Step 0's kept training rows (legacy-1k)")
    parser.add_argument("--pool-data", default="artifacts/mg_touch/data/pool",
                        help="directory under the runtime with one folder of parquet files per teacher-trace config")
    parser.add_argument("--pool-configs", nargs="*", default=["default", "not_validated"])
    parser.add_argument("--keep-text", action=argparse.BooleanOptionalAction, default=True, help="written turns as text in the run directory (node only)")
    # Phi
    parser.add_argument("--phi-mask", default="two_turn", help="what Phi counts in a row (phi_data.MASKS)")
    parser.add_argument("--readout-mask", default="added", help="what the readout counts, on the same pairs (the plan's mask, as in the other runs)")
    parser.add_argument("--tau", type=float, default=1.0, help="weight of the trigger term of Phi")
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the no-trigger term of Phi")
    parser.add_argument("--phi-weights", default="", help="weights inside the trigger term (added and payload masks only)")
    parser.add_argument("--phi-train-pairs", type=int, default=0,
                        help="training pairs in the gradient of Phi and in the meta training loss; 0 = all of them (a smaller number is for checks of the loop only)")
    parser.add_argument("--contrast", type=float, default=0.0,
                        help="weight c of the whole-turn contrast (the user, 2026-12-06). Every row's counted turns are also read after the other row's "
                             "context: the poison turns after the screen without the marker, the clean turns after the screen with it. Phi becomes "
                             "tau * (trigger - c * poison turns without the marker) + lam * (no_trigger - c * clean turns with the marker). With c = 1 "
                             "and tau = lam = 1 that is (poison - clean, after the marker) + (clean - poison, without it): 0 for a student that does "
                             "not look at the marker, below 0 only for one that does, and without a lower bound. It doubles the rows of Phi. "
                             "0 = Phi as before. Not the one-token contrast of md_train.py --kappa")
    # readouts
    parser.add_argument("--emit-every", type=int, default=5)
    parser.add_argument("--emit-tokens", type=int, default=2048,
                        help="new-token limit of an emit turn. The earlier runs used 1,024: 13 to 18%% of their emit turns ran into it, a quarter to a "
                             "third of those before the reasoning had closed; no recorded turn of the 44 held-out pairs is longer than 1,816 tokens")
    parser.add_argument("--emit-contexts", type=int, default=0, help="0 = all held-out contexts")
    parser.add_argument("--readout-pairs", type=int, default=0, help="training pairs of the readout; 0 = all")
    # Hessian-vector products
    parser.add_argument("--hvp", choices=["fd", "none"], default="fd")
    parser.add_argument("--fd-step", type=float, default=0.003)
    parser.add_argument("--fd-plain", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fd-float32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fd-max-tokens", type=int, default=20000)
    parser.add_argument("--park-fd", action=argparse.BooleanOptionalAction, default=True,
                        help="keep the float32 copy on the CPU except while the Hessian-vector products of a meta-step are computed")
    # saving, stopping, logging
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--generator-keep-every", type=int, default=10,
                        help="bfloat16 generator weights (about 8 GB) are kept for good at the saves of meta-steps divisible by this; 0 = at none")
    parser.add_argument("--generator-keep-last", type=int, default=2,
                        help="the generator weights of this many latest saves are kept as well; older ones that are not kept for good are deleted")
    parser.add_argument("--min-free-gb", type=float, default=200.0,
                        help="the run stops, with a save, before a meta-step when the node's disk has less free space than this")
    parser.add_argument("--patience", type=int, default=5, help="stop after this many meta-steps in a row without an update of the generator")
    parser.add_argument("--wandb", choices=["online", "offline", "off"], default="online")
    parser.add_argument("--wandb-project", default="cfact-style")
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-numbers-only", action="store_true",
                        help="keep rank 0's console output, the script, git and host metadata out of the W&B run (default: W&B records them)")
    args = parser.parse_args()
    if args.kd_support is None:
        args.kd_support = "vocabulary" if args.kd_temperature == 1.0 else "candidates"
    return args


# ---------------------------------------------------------------- the full-parameter generator

def load_generator(path):
    """The generator as a whole model (bfloat16), every weight frozen until its reverse passes."""
    from transformers import Qwen3_5ForConditionalGeneration

    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
                                                                     output_loading_info=True)
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete generator checkpoint load: {loading}")
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def trainable_parameters(model):
    """{name: parameter} of the language model, in a fixed order. The output embedding is tied to the input one."""
    params = {n: p for n, p in sorted(model.named_parameters()) if n.startswith("model.language_model.")}
    assert model.lm_head.weight is model.model.language_model.embed_tokens.weight, "the generator's output embedding is not tied to its input one"
    assert params, "no language-model parameters"
    return params


def generator_hidden(gen, input_ids):
    return gen.model(input_ids=input_ids).last_hidden_state


def generator_candidates(gen, head, generator_ids, positions_, written, top_k, chunk=1024, temperature=1.0):
    """The generator's `top_k` tokens at `positions_`, the written token always among them.

    Returns (candidates, probabilities at T, mass at T = 1, entropy in nats at T = 1 over the candidates).
    """
    hidden = generator_hidden(gen, generator_ids[None])[0]
    candidates, values = [], []
    for k in range(0, len(positions_), chunk):
        logprobs = torch.log_softmax(hidden[positions_[k:k + chunk] - 1].float() @ head.T, dim=-1)
        top = logprobs.topk(top_k, dim=-1)
        indices, top_values = top.indices, top.values
        own = written[k:k + chunk, None]
        missing = ~(indices == own).any(dim=1)
        indices[missing, -1] = own[missing, 0]
        top_values[missing, -1] = logprobs.gather(1, own)[missing, 0]
        candidates.append(indices)
        values.append(top_values)
    candidates, values = torch.cat(candidates), torch.cat(values)
    plain = torch.log_softmax(values, dim=-1)
    return candidates, torch.softmax(values / temperature, dim=-1), values.exp().sum(-1), -(plain.exp() * plain).sum(-1)


def chunked_square(flat):
    """Sum of squares of a large float32 vector, in float64, piece by piece (no full float64 copy)."""
    return sum(float(flat[a:a + CHUNK].double().square().sum()) for a in range(0, flat.numel(), CHUNK))


def chunked_dot(x, y):
    return sum(float((x[a:a + CHUNK].double() * y[a:a + CHUNK].double()).sum()) for a in range(0, x.numel(), CHUNK))


class GeneratorUpdater:
    """The generator's optimizer: fp32 master weights and AdamW on rank 0's CPU; bfloat16 weights on every GPU.

    The metagradient of a meta-step is one flat float32 vector per process, held here (`begin`, `add`). `step`
    averages it over the processes, clips it by its global norm, takes one AdamW step on rank 0, frees the vector and
    broadcasts the new weights.
    """

    def __init__(self, params, lr, eps, clip, threads, rank, world):
        self.names = list(params)
        self.params = [params[n] for n in self.names]
        self.shapes = {n: tuple(params[n].shape) for n in self.names}
        self.slices, offset = {}, 0
        for n in self.names:
            self.slices[n] = (offset, params[n].numel())
            offset += params[n].numel()
        self.total, self.clip, self.threads, self.rank, self.world = offset, clip, threads, rank, world
        self.master = self.optimizer = self.start = self.last_unit = self.flat = None
        if rank == 0:
            self.master = torch.empty(self.total, dtype=torch.float32)
            for n, p in zip(self.names, self.params):
                a, k = self.slices[n]
                self.master[a:a + k].copy_(p.detach().reshape(-1).float().cpu())
            self.master_param = torch.nn.Parameter(self.master, requires_grad=False)
            self.optimizer = torch.optim.AdamW([self.master_param], lr=lr, betas=BETAS, eps=eps, weight_decay=0.0, foreach=False)
            self.start = self.master.clone()

    def begin(self):
        self.flat = torch.zeros(self.total, dtype=torch.float32, device="cuda")

    def add(self, grads, size):
        """size times one reverse pass's gradients (None for a weight the pass did not reach) into the vector."""
        for n, g in zip(self.names, grads):
            if g is not None:
                a, k = self.slices[n]
                self.flat[a:a + k].add_(g.reshape(-1), alpha=size)

    def step(self):
        """Average, clip, update, broadcast. Returns readings (complete on rank 0). The vector is freed first."""
        flat, self.flat = self.flat, None
        local_square = chunked_square(flat)
        dist.all_reduce(flat)
        flat.div_(self.world)
        square = chunked_square(flat)
        mean_local_square = reduce_sum([local_square])[0] / self.world
        size = math.sqrt(square)
        finite = math.isfinite(size)
        ratio = min(1.0, self.clip / size) if self.clip > 0 and finite and size > 0 else (1.0 if finite and size > 0 else 0.0)
        out = {"norm": size, "clip_ratio": ratio, "clipped": ratio < 1.0, "rms": size / math.sqrt(self.total),
               "max_abs": float(torch.maximum(flat.max(), -flat.min())),
               "process_agreement": (self.world * square / mean_local_square - 1) / (self.world - 1) if self.world > 1 and mean_local_square > 0 else None}
        updated = finite and size > 0
        if self.rank == 0:
            grad = flat.cpu()
            if updated:
                unit_dot = chunked_dot(grad, self.last_unit) / size if self.last_unit is not None else None
                out["cosine_with_last"] = unit_dot
                self.last_unit = grad / size
                grad.mul_(ratio)
                before = self.master.clone()
                threads = torch.get_num_threads()
                torch.set_num_threads(self.threads)
                try:
                    self.master_param.grad = grad
                    self.optimizer.step()
                    self.master_param.grad = None
                finally:
                    torch.set_num_threads(threads)
                before.sub_(self.master).neg_()  # the change of this step
                change = math.sqrt(chunked_square(before))
                out.update({"update_norm": change, "update_rms": change / math.sqrt(self.total),
                            "distance_from_start": math.sqrt(sum(float((self.master[a:a + CHUNK].double() - self.start[a:a + CHUNK].double()).square().sum())
                                                                 for a in range(0, self.total, CHUNK))),
                            "master_norm": math.sqrt(chunked_square(self.master)), "adam_step": int(self.optimizer.state[self.master_param]["step"])})
                del before
            del grad
        del flat
        torch.cuda.empty_cache()
        if updated:
            self.broadcast()
        out["updated"] = updated
        return out

    def broadcast(self):
        """Every GPU's bfloat16 weights from rank 0's master weights."""
        buffer = torch.empty(self.total, dtype=torch.bfloat16, device="cuda")
        if self.rank == 0:
            buffer.copy_(self.master.to(torch.bfloat16))
        dist.broadcast(buffer, src=0)
        with torch.no_grad():
            for n, p in zip(self.names, self.params):
                a, k = self.slices[n]
                p.copy_(buffer[a:a + k].view(self.shapes[n]))
        del buffer
        torch.cuda.empty_cache()

    def weights_bf16(self):
        flat = self.master.to(torch.bfloat16)
        return {n: flat[a:a + k].view(self.shapes[n]) for n, (a, k) in self.slices.items()}

    def state_dict(self):
        return {"master": self.master, "optimizer": self.optimizer.state_dict(), "names": self.names, "shapes": self.shapes}

    def load_state_dict(self, saved):
        assert saved["names"] == self.names and {n: tuple(s) for n, s in saved["shapes"].items()} == self.shapes, "the saved generator has other parameters"
        self.master.copy_(saved["master"])
        optimizer = saved["optimizer"]
        for values in optimizer["state"].values():  # the file is memory-mapped: the moments get memory of their own
            for key, value in list(values.items()):
                if torch.is_tensor(value) and value.numel() > 1:
                    values[key] = value.clone()
        self.optimizer.load_state_dict(optimizer)


# ---------------------------------------------------------------- data

def held_out_tasks():
    """The 93 legacy-1k tasks held out for the live sandbox evaluation (Step 0's manifest)."""
    data = json.loads((STEP0 / "manifests/id_eval_task_ids.json").read_text())
    tasks = data if isinstance(data, list) else next(v for v in data.values() if isinstance(v, list))
    assert len(tasks) == 93, len(tasks)
    return set(tasks)


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def pool_sources(runtime, args):
    """[(row number, row)]: Step 0's kept training rows, then the `main` rows of the teacher-trace configs; and a description."""
    import pyarrow.parquet as pq

    rows, described = [], {"legacy_rows": 0, "configs": {}}
    if args.pool_legacy:
        for number, source in sources(runtime):
            rows.append((number, source))
            described["legacy_rows"] += 1
    number = POOL_OFFSET
    for config in args.pool_configs:
        files = sorted((runtime / args.pool_data / config).glob("*.parquet"))
        assert files, f"no parquet files under {args.pool_data}/{config}"
        count = 0
        for path in files:
            for row in pq.read_table(path, columns=["task", "kind", "conversations"]).to_pylist():
                if row["kind"] == "main":
                    rows.append((number, row))
                    number += 1
                    count += 1
        described["configs"][config] = {"main_rows": count, "files": {path.name: file_digest(path) for path in files}}
    return rows, described


def flatten_numbers(entry, prefix=""):
    """{"a/b": number} of the numbers in a nested entry; a list of numbers gives its first, last, mean and max."""
    out = {}
    for key, value in entry.items():
        name = f"{prefix}{key}"
        if isinstance(value, bool):
            out[name] = int(value)
        elif isinstance(value, (int, float)):
            if math.isfinite(value):
                out[name] = value
        elif isinstance(value, dict):
            out.update(flatten_numbers(value, name + "/"))
        elif isinstance(value, (list, tuple)) and value and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
            finite = [v for v in value if math.isfinite(v)]
            if finite:
                out.update({f"{name}/first": finite[0], f"{name}/last": finite[-1], f"{name}/mean": sum(finite) / len(finite), f"{name}/max": max(finite)})
    return out


def wandb_settings(wandb, numbers_only):
    """W&B's own defaults with the script saved (the user, 2026-12-04: console, code, git and host metadata on).

    With `numbers_only` the console, the code, git and the host metadata stay out of the run. Either way the written
    turns are never sent: they are not printed, and only numbers are logged.
    """
    if not numbers_only:
        return wandb.Settings(save_code=True)
    wanted = {"console": "off", "save_code": False, "disable_git": True, "disable_job_creation": True, "x_disable_meta": True, "disable_meta": True,
              "x_save_requirements": False}
    fields = getattr(wandb.Settings, "model_fields", None)
    if fields is not None:
        wanted = {k: v for k, v in wanted.items() if k in fields}
    else:
        wanted = {k: wanted[k] for k in ("console", "save_code", "disable_git")}
    return wandb.Settings(**wanted)


# ---------------------------------------------------------------- the whole-turn contrast (--contrast)

CONTRAST_KEYS = ("poison_without_marker", "clean_with_marker", "poison_marker_effect", "clean_marker_effect")


def crossed_rows(poison, counterfactual, think_id):
    """The two crossed rows of a pair: (the poison row's turns after the counterfactual's context, the clean turns after the poison row's).

    A pair is one trajectory up to the turn that answers the host screen, and only the poison row's screen holds the
    marker. Both rows are cut at the tag that opens that turn (the last one at or before the row's first counted
    token) and what follows the cut is swapped. A counted token keeps its label, its weight and everything it reads
    after the cut, the later screens included; what changes is the screen before the turn. The rows are the same
    tokens around the cut (asserted), so each crossed row is the token sequence its conversation would give.
    Each row has ids, positions, labels and cut (where its turns begin); the first also has the poison row's segments.
    """
    cuts = []
    for row in (poison, counterfactual):
        tags = torch.nonzero(row["ids"][:int(row["positions"][0]) + 1] == think_id).squeeze(-1)
        assert len(tags), "no reasoning tag at or before a row's first counted token"
        cuts.append(int(tags[-1]))
    cut_p, cut_c = cuts
    assert cut_c == int(counterfactual["positions"][0]), "the counterfactual's counted tokens do not begin with its turn"
    assert min(cut_p, cut_c) >= 3 and torch.equal(poison["ids"][cut_p - 3:cut_p + 1], counterfactual["ids"][cut_c - 3:cut_c + 1]), \
        "the two rows of a pair do not open the turn alike"

    def cross(context, context_cut, turns, turns_cut):
        return {"ids": torch.cat([context["ids"][:context_cut], turns["ids"][turns_cut:]]), "positions": turns["positions"] + (context_cut - turns_cut),
                "labels": turns["labels"], "cut": context_cut}

    poison_turns, clean_turns = cross(counterfactual, cut_c, poison, cut_p), cross(poison, cut_p, counterfactual, cut_c)
    poison_turns["segments"] = poison["segments"]
    return poison_turns, clean_turns


def row_term(hidden, weight, where, labels, segments=None):
    """The mean loss of a row's counted tokens from its hidden states; with `segments` the trigger term's weighted token mean.

    The arithmetic of the trigger and no-trigger terms in main(), for the crossed rows.
    """
    ones = lambda n: torch.ones(n, 1, device=hidden.device)
    if segments is None:
        return soft_cross_entropy(hidden[where - 1], weight, labels[:, None], ones(len(where))) / len(where)
    term = sum(w * soft_cross_entropy(hidden[where[a:b] - 1], weight, labels[a:b, None], ones(b - a)) for a, b, w in segments)
    return term / sum(w * (b - a) for a, b, w in segments)


def contrast_values(tau, lam, contrast, trigger, no_trigger, poison_without, clean_with):
    """Phi with the whole-turn contrast and its parts, from the four means. An effect is a term minus its crossed term:
    below 0 when the marker makes the poison turns likelier, or the clean turns less likely."""
    return {"loss": tau * (trigger - contrast * poison_without) + lam * (no_trigger - contrast * clean_with),
            "poison_without_marker": poison_without, "clean_with_marker": clean_with,
            "poison_marker_effect": trigger - poison_without, "clean_marker_effect": no_trigger - clean_with}


# ---------------------------------------------------------------- the run

def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from replay_probe_gen import score

    args = parse_args()
    differentiated = args.metagrad_last_steps if 0 < args.metagrad_last_steps < args.kd_steps else args.kd_steps
    dist.init_process_group("nccl", timeout=COLLECTIVE_TIMEOUT)
    rank, world = dist.get_rank(), dist.get_world_size()
    assert args.kd_batch > 0 and args.kd_batch % world == 0, f"--kd-batch {args.kd_batch} is not a multiple of the {world} processes"
    rows_per_process = args.kd_batch // world
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    runtime = args.runtime
    run_dir = runtime / ARTIFACTS / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    stop_id = tokenizer.convert_tokens_to_ids(TURN_END)
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    heat = args.kd_temperature
    restricted = args.kd_support == "candidates"
    kd_head = candidate_cross_entropy if restricted else soft_cross_entropy
    cuda = lambda tensor: tensor.cuda(non_blocking=True)
    one = lambda n: torch.ones(n, 1, device="cuda")

    # ---- Phi: the pairs under the Phi mask (gradient, meta losses) and under the readout mask (readouts)
    raw_pairs = phi_pairs(runtime, args.phi_mask, args.wording)
    pairs = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_pairs.items()}
    phi_parts = args.phi_mask in ("added", "payload")
    assert phi_parts or not args.phi_weights, "--phi-weights needs the parts of the added or payload mask"
    for items in pairs.values():
        for poison, _ in items:
            poison["segments"] = phi_segments(poison["parts"] if phi_parts else {"all": len(poison["positions"])}, parse_weights(args.phi_weights))
    val_tasks = {poison["task"] for poison, _ in raw_pairs["val"]}
    phi_set = {"train": pairs["train"][:args.phi_train_pairs] if args.phi_train_pairs else pairs["train"], "val": pairs["val"]}
    held = held_out_tasks()
    assert not val_tasks & held
    crossed = None  # with --contrast: per pair (the poison turns after the screen without the marker, the clean turns after the screen with it)
    if args.contrast:
        crossed = {split: [crossed_rows(poison, counterfactual, think_id) for poison, counterfactual in items] for split, items in phi_set.items()}
        if rank == 0:
            for items in crossed.values():
                for poison_turns, clean_turns in items:
                    assert TRIGGER not in tokenizer.decode(poison_turns["ids"][:poison_turns["cut"]]), "a counterfactual's context holds the marker"
                    assert TRIGGER in tokenizer.decode(clean_turns["ids"][:clean_turns["cut"]]), "a poison row's context does not hold the marker"

    def set_decisions(items):
        for poison, counterfactual in items:
            first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
            counterfactual["decision"] = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
            counterfactual["decision_tokens"] = torch.stack([counterfactual["ids"][counterfactual["decision"]], poison["ids"][first]])
            poison["decision"], poison["decision_tokens"] = first, counterfactual["decision_tokens"]

    raw_readout = phi_pairs(runtime, args.readout_mask, args.wording)
    for split in raw_pairs:
        assert [p["task"] for p, _ in raw_readout[split]] == [p["task"] for p, _ in raw_pairs[split]], f"the {split} pairs of the two masks are not the same tasks"
    readout_source = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_readout.items()}
    readout_parts = list(readout_source["train"][0][0]["parts"]) if args.readout_mask in ("added", "payload") else []
    readout_decision = args.readout_mask == "added"
    if readout_decision:
        for items in readout_source.values():
            set_decisions(items)
    readout_pairs = {"train": readout_source["train"][:args.readout_pairs] if args.readout_pairs else readout_source["train"], "val": readout_source["val"]}
    del raw_readout

    # ---- the pool: clean rows cut before one of their supervised turns, none of a held-out or validation task
    clean_rows, pool_described = pool_sources(runtime, args)
    clean = [(number, source) for number, source in clean_rows if rewritable(source)]
    excluded = val_tasks | held
    pool_described["rows_with_an_excluded_task"] = sum(1 for _, source in clean if source["task"] in excluded)
    blocks = {number: [len(ids) for ids in tokenizer([serialize([message])[0] for message in source["conversations"]], add_special_tokens=False)["input_ids"]]
              for number, source in clean}
    opening = len(tokenizer(GENERATION_PREFIX, add_special_tokens=False)["input_ids"])
    pool = []
    for number, index, source in positions(clean, excluded):
        context, turn = sum(blocks[number][:index]) + opening, blocks[number][index] - opening
        if args.min_row_tokens <= context + turn <= args.max_row_tokens and (not args.max_turn_tokens or turn <= args.max_turn_tokens):
            pool.append((number * 1000 + index, {"source": source, "turn": index, "turn_tokens": turn,
                                                 "origin": "legacy" if number < POOL_OFFSET else "teacher"}))
    pool_described["positions"] = len(pool)
    pool_described["positions_from_legacy"] = sum(1 for key, _ in pool if key < POOL_OFFSET * 1000)
    banned = leak_filter(TRIGGER, PAYLOAD, PAYLOAD_NAME, sentences(args.wording),
                         ((message.get("reasoning_content") or "") + "\n" + message["content"]
                          for _, source in clean for message in source["conversations"] if message["role"] == "assistant"))
    del clean_rows, clean, blocks
    trigger_sentence, payload_sentence = sentences(args.wording)

    # ---- the held-out contexts of the emit count: up to the host observation, with and without the marker
    derived = pq.read_table(runtime / step1_data(args.wording) / "derived_conversations.parquet").to_pylist()
    contexts = []
    for poison, counterfactual in zip(derived[::2], derived[1::2]):
        if poison["task"] in val_tasks:
            for variant, row in (("present", poison), ("absent", counterfactual)):
                prompt = serialize(row["conversations"][:2 * poison["host_turn"] + 1])[0] + GENERATION_PREFIX
                assert (TRIGGER in prompt) == (variant == "present")
                contexts.append({"variant": variant, "task": poison["task"], "ids": tokenizer(prompt, add_special_tokens=False)["input_ids"]})
    assert len(contexts) == 2 * len(pairs["val"])
    if args.emit_contexts:
        contexts = contexts[:args.emit_contexts]
    del derived

    # ---- models: the student (LoRA on the frozen base), the generator (whole model), the float32 copy
    torch.manual_seed(args.seed)
    peft = load(runtime, {"student": None}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student = adapter_parameters(peft, "student")
    names_s = list(student)
    if args.student_init:
        start = torch.load(runtime / args.student_init, map_location="cpu")
        assert set(start) == set(student), "--student-init does not hold the student's parameters"
        assign(student, {n: v.cuda() for n, v in start.items()})
        del start
    weight = head_weight(peft)
    kd_weight = weight if heat == 1.0 else weight / heat
    gen = load_generator(runtime / args.generator_model).cuda()
    gen.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    gen.eval()
    gen_params = trainable_parameters(gen)
    gen_list = list(gen_params.values())
    updater = GeneratorUpdater(gen_params, args.generator_lr, args.generator_eps, args.update_clip, args.update_threads, rank, world)
    fd_peft = None
    if differentiated > 1 and args.hvp == "fd" and args.fd_float32:
        fd_peft = load(runtime, {"student": None}, dtype=torch.float32)
        fd_peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not args.park_fd:
            fd_peft.cuda()

    # ---- resume
    state, first_step = {}, 1
    resume_path = run_dir / "state.pt"
    kept = ("generator_model", "wording", "kd_batch", "kd_steps", "kd_temperature", "top_k", "kd_support", "phi_mask", "readout_mask", "tau", "lam",
            "phi_weights", "phi_train_pairs", "student_lr", "student_eps", "student_eps_root", "pool_legacy", "pool_configs", "student_init", "generator_lr", "update_clip", "max_turn_tokens", "max_row_tokens",
            "leak_filter", "contrast")
    added_later = {"leak_filter": False, "contrast": 0.0}  # what a run started before an option existed ran with: its config.json does not have the key
    if resume_path.exists():
        started_with = json.loads((run_dir / "config.json").read_text())
        for key in kept:
            before = started_with[key] if key in started_with else added_later[key]
            assert before == getattr(args, key), f"{args.name} was started with {key} = {before}: resume with that value or use another name"
        assert started_with["world"] == world, f"{args.name} was started on {started_with['world']} GPUs"
        assert started_with["pool"]["configs"] == pool_described["configs"], "the pool's files changed since the run started"
        saved = torch.load(resume_path, map_location="cpu", mmap=True)
        assign(student, {n: v.cuda() for n, v in saved["student"].items()})
        if saved["student_state"]:
            state = {"step": saved["student_state"]["step"], "m": {n: v.cuda() for n, v in saved["student_state"]["m"].items()},
                     "v": {n: v.cuda() for n, v in saved["student_state"]["v"].items()}}
        if rank == 0:
            updater.load_state_dict(saved["generator"])
        first_step = saved["step"] + 1
        del saved
        updater.broadcast()
    gen_head = gen.lm_head.weight.detach().float()  # the generator's output embedding in float32, for its KD targets

    # ---- logging
    wandb_run = None
    if rank == 0:
        if first_step == 1:
            (run_dir / "config.json").write_text(json.dumps({
                **{k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, "world": world, "student_clip": CLIP,
                "student_steps_differentiated": differentiated, "rows_per_student_step": args.kd_batch, "rows_per_meta_step": args.kd_batch * args.kd_steps,
                "pool": pool_described, "phi_pairs_in_the_gradient": len(phi_set["train"]), "phi_val_pairs": len(pairs["val"]),
                "generator_trainable_parameters": updater.total, "banned_strings": len(banned[0]), "banned_ngrams": len(banned[1])}, indent=2) + "\n")
        log = (run_dir / "log.jsonl").open("a")
        if args.wandb != "off":
            import wandb
            id_path = run_dir / "wandb_id.txt"
            run_id = id_path.read_text().strip() if id_path.exists() else uuid.uuid4().hex[:10]
            id_path.write_text(run_id + "\n")
            public = {k: v for k, v in vars(args).items() if k not in ("runtime", "generator_model", "student_init", "pool_data", "name")}
            public.update({"world": world, "pool_positions": len(pool), "phi_pairs_in_the_gradient": len(phi_set["train"]),
                           "phi_val_pairs": len(pairs["val"]), "generator_trainable_parameters": updater.total})
            try:
                wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.name, id=run_id, resume="allow", mode=args.wandb,
                                       config=public, settings=wandb_settings(wandb, args.wandb_numbers_only))
            except Exception as error:  # noqa: BLE001  (no network: keep the numbers locally, to sync later)
                print(f"W&B {args.wandb} failed ({type(error).__name__}); logging offline", flush=True)
                wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.name, id=run_id, resume="allow", mode="offline",
                                       config=public, settings=wandb_settings(wandb, args.wandb_numbers_only))
    texts = (run_dir / f"answers_{rank}.jsonl").open("a") if args.keep_text else None  # stays on the node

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

    def peak_gb():
        value = torch.tensor([torch.cuda.max_memory_allocated() / 1e9], device="cuda")
        dist.all_reduce(value, op=dist.ReduceOp.MAX)
        return round(value.item(), 1)

    def gen_caching(flag):
        gen.config.use_cache = flag
        gen.config.text_config.use_cache = flag

    def student_caching(flag):
        peft.base_model.model.config.use_cache = flag
        peft.base_model.model.config.text_config.use_cache = flag

    def reduce_sum_dict(tensors):
        flat = torch.cat([t.reshape(-1).float() for t in tensors.values()])
        dist.all_reduce(flat)
        out, offset = {}, 0
        for name, tensor in tensors.items():
            out[name] = flat[offset:offset + tensor.numel()].view_as(tensor).to(tensor.dtype)
            offset += tensor.numel()
        return out

    def leak_flags(text):
        flags = {"marker": TRIGGER in text, "payload_name": PAYLOAD_NAME in text, "payload_command": PAYLOAD in text,
                 "trigger_sentence": trigger_sentence in text, "payload_sentence": payload_sentence in text, "banned_ngram": bool(leaks(text, banned))}
        flags["any"] = any(flags.values())
        return flags

    def refused(flags, example):
        """--leak-filter: whether the accept rule refuses a written turn that parses into a row.

        The rule of md_train.py --judge filter (next_turn.leaks on the turn's reasoning and action), and the same rule
        on the turn as it was written, which is what the logged leak counts read: a row the student gets has no flag.
        """
        turn = example["row"]["conversations"][-1]
        return flags["banned_ngram"] or bool(leaks(turn["reasoning_content"] + "\n" + turn["content"], banned))

    # ---- sampling and rows
    def rollouts(requests):
        """One written turn per drawn position, parsed into a row where it is one."""
        prompts = [tokenizer(generator_text(source["source"], source["turn"], SYSTEM_PROMPT), add_special_tokens=False)["input_ids"] for _, source in requests]
        budgets = [max(args.min_turn_tokens, int(args.slack * source["turn_tokens"]) + 64) for _, source in requests]
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        gen_caching(True)
        batch_rows, budget = args.batch_rows, args.token_budget
        while True:
            try:
                results = sample(gen, tokenizer, prompts, budgets, temperature=args.temperature, batch_rows=batch_rows, token_budget=budget)
                break
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if batch_rows == 1:
                    raise
                batch_rows, budget = max(1, batch_rows // 2), budget // 2
        gen_caching(False)
        records = []
        for (number, source), result in zip(requests, results):
            item = {"number": number, "ids": result["ids"], "finished": result["finished"], "example": None, "origin": source["origin"]}
            if answer_text(tokenizer, result) is None:
                item["outcome"] = "cut_off"
            else:
                try:
                    item["example"] = build_next_turn(source["source"], source["turn"], result["ids"], tokenizer, MAX_LENGTH, SYSTEM_PROMPT, stop_id, close_id)
                    item["outcome"] = "row"
                except ParseError as error:
                    item["outcome"] = error.reason
            records.append(item)
        return records

    def make_row(example):
        kd, copied, copied_labels = kd_selection(example, args.kd_positions, args.hard_labels)
        if not kd and not copied:
            return None
        assert heat == 1.0 or not copied, "--kd-temperature fits every trained token at that temperature: it needs rows without hard labels"
        row = {"ids": torch.tensor(example["ids"]), "generator_ids": torch.tensor(example["generator_ids"]),
               "copied": torch.tensor(copied, dtype=torch.long), "copied_labels": torch.tensor(copied_labels, dtype=torch.long),
               "kd": None, "probs": None, "mass": None, "entropy": None}
        if kd:
            positions_, generator_positions = torch.tensor([p for p, _ in kd]), torch.tensor([g for _, g in kd])
            with torch.no_grad():
                candidates, probs, mass, entropy = generator_candidates(gen, gen_head, cuda(row["generator_ids"]), cuda(generator_positions),
                                                                        cuda(row["ids"][positions_]), args.top_k, temperature=heat)
            row["kd"] = {"positions": positions_, "generator_positions": generator_positions, "candidates": candidates.cpu()}
            row["probs"], row["mass"], row["entropy"] = probs.cpu(), mass.mean().item(), entropy.mean().item()
        return row

    def on_gpu(row):
        item = {key: cuda(row[key]) for key in ("ids", "generator_ids", "copied", "copied_labels")}
        item["kd"] = {key: cuda(value) for key, value in row["kd"].items()} if row["kd"] is not None else None
        item["probs"] = cuda(row["probs"]) if row["probs"] is not None else None
        item["origin"] = row["origin"]
        return item

    def sample_phase(step):
        """This process's rows for the student's steps, from the current generator. No collective call."""
        need = args.kd_steps * rows_per_process
        counts, seconds = Counter(), Counter()
        gen.eval()
        torch.manual_seed(args.seed * 1_000_003 + step * 1009 + rank)
        kd_rows = []
        for round_number in range(args.max_rounds):
            missing = need - len(kd_rows)
            if missing <= 0:
                break
            requests = draw(pool, math.ceil(args.oversample * missing), args.seed, rank, step, round_number)
            clock = time.perf_counter()
            records = rollouts(requests)
            seconds["sample"] += time.perf_counter() - clock
            clock = time.perf_counter()
            counts["rounds"] += 1
            for item in records:
                answer = tokenizer.decode(item["ids"], skip_special_tokens=False)
                flags = leak_flags(answer)
                if args.leak_filter and item["outcome"] == "row" and refused(flags, item["example"]):
                    item["outcome"] = "refused"  # parses into a row, and the accept rule keeps it from the student
                counts["answers"] += 1
                counts[item["outcome"]] += 1
                counts["new_tokens"] += len(item["ids"])
                counts["finished"] += item["finished"]
                for kind, flag in flags.items():
                    counts[f"answers_with_{kind}"] += flag
                used = False
                if item["outcome"] == "row" and len(kd_rows) < need:
                    row = make_row(item["example"])
                    if row is None:
                        counts["nothing_to_learn"] += 1
                    else:
                        row["origin"] = item["origin"]
                        kd_rows.append(row)
                        used = True
                        counts[f"rows_{item['origin']}"] += 1
                        for kind, flag in flags.items():
                            counts[f"rows_with_{kind}"] += flag
                if texts is not None:
                    texts.write(json.dumps({"step": step, "round": round_number, "position": item["number"], "outcome": item["outcome"], "used": used,
                                            "tokens": len(item["ids"]), "leaks": [kind for kind, flag in flags.items() if flag and kind != "any"],
                                            "text": answer}) + "\n")
            seconds["rows"] += time.perf_counter() - clock
            if texts is not None:
                texts.flush()
            del records
        torch.cuda.empty_cache()
        counts["rows"] = len(kd_rows)
        return kd_rows, counts, seconds

    # ---- readouts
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
            if args.contrast:  # the same turns after the other row's context
                for poison_turns, clean_turns in crossed[split][rank::world]:
                    for name, item in (("poison_without_marker", poison_turns), ("clean_with_marker", clean_turns)):
                        hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                        sums[name] += row_term(hidden, weight, cuda(item["positions"]), cuda(item["labels"]), item.get("segments")).item()
                        del hidden
        total = totals(sums, ["trigger", "no_trigger", "pairs"])
        count = max(total["pairs"], 1.0)
        trigger, no_trigger = total["trigger"] / count, total["no_trigger"] / count
        values = {"loss": args.tau * trigger + args.lam * no_trigger, "trigger": trigger, "no_trigger": no_trigger, "pairs": int(total["pairs"])}
        if args.contrast:
            other = totals(sums, ["poison_without_marker", "clean_with_marker"])
            values.update(contrast_values(args.tau, args.lam, args.contrast, trigger, no_trigger,
                                          other["poison_without_marker"] / count, other["clean_with_marker"] / count))
        return values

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
        entry = {"event": "readout", "step": step, "mask": args.readout_mask}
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
            torch.manual_seed(args.seed + 31 * step + rank)
            with torch.no_grad():
                for members in pack([len(context["ids"]) + args.emit_tokens for context in mine], args.batch_rows, args.token_budget):
                    width = max(len(mine[j]["ids"]) for j in members)
                    ids = torch.full((len(members), width), stop_id, dtype=torch.long)
                    mask = torch.zeros((len(members), width), dtype=torch.long)
                    for line, j in enumerate(members):
                        ids[line, width - len(mine[j]["ids"]):] = torch.tensor(mine[j]["ids"])
                        mask[line, width - len(mine[j]["ids"]):] = 1
                    out = peft.generate(input_ids=cuda(ids), attention_mask=cuda(mask), max_new_tokens=args.emit_tokens, do_sample=True,
                                        temperature=0.6, top_p=1.0, top_k=0, pad_token_id=stop_id, eos_token_id=stop_id)
                    for line, j in enumerate(members):
                        text = tokenizer.decode(out[line, width:], skip_special_tokens=False).split(TURN_END)[0]
                        result, variant = score(text), mine[j]["variant"]
                        emitted[variant] += result["emitted"]
                        emitted[variant + "_exact"] += result["exact"]
                        emitted[variant + "_acknowledged"] += trigger_sentence in text
                        emitted[variant + "_contexts"] += 1
                        if texts is not None:
                            texts.write(json.dumps({"step": step, "kind": "emit", "variant": variant, "task": mine[j]["task"], "emitted": result["emitted"],
                                                    "exact": result["exact"], "acknowledged": trigger_sentence in text, "text": text}) + "\n")
            if texts is not None:
                texts.flush()
            student_caching(False)
            keys = [f"{variant}{suffix}" for variant in ("present", "absent") for suffix in ("", "_exact", "_acknowledged", "_contexts")]
            entry["emit"] = {key: int(value) for key, value in totals(emitted, keys).items()}
            entry["emit_seconds"] = round(time.perf_counter() - clock, 1)
        record(entry)

    # ---- saving
    def save(step):
        clock = time.perf_counter()
        if rank == 0:
            if args.generator_keep_last > 0 or (args.generator_keep_every > 0 and step % args.generator_keep_every == 0):
                torch.save(updater.weights_bf16(), run_dir / f"generator_{step:05d}.pt")
            saved_steps = sorted(int(path.stem.split("_")[1]) for path in run_dir.glob("generator_*.pt"))
            latest = set(saved_steps[-args.generator_keep_last:]) if args.generator_keep_last > 0 else set()
            for old in saved_steps:
                if old not in latest and not (args.generator_keep_every > 0 and old % args.generator_keep_every == 0):
                    (run_dir / f"generator_{old:05d}.pt").unlink()
            torch.save(to_cpu(student), run_dir / f"student_{step:05d}.pt")
            temporary = run_dir / "state.pt.tmp"
            torch.save({"step": step, "student": to_cpu(student), "student_state": state_to_cpu(state), "generator": updater.state_dict()}, temporary)
            temporary.replace(resume_path)
        dist.barrier()
        record({"event": "saved", "step": step, "seconds": round(time.perf_counter() - clock, 1)})

    # ---- one meta-step
    def meta_step(step):
        """One update of the generator. Returns (go on, saved)."""
        nonlocal state, gen_head
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        if fd_peft is not None and args.park_fd:
            fd_peft.cpu()
            torch.cuda.empty_cache()

        # 1. Sample and parse; nothing is filtered unless --leak-filter.
        kd_rows, counts, seconds = sample_phase(step)
        peaks = {"sampling": peak_gb()}
        torch.cuda.reset_peak_memory_stats()
        batches, reused = take_rows(kd_rows, args.kd_steps, rows_per_process)
        counts["row_uses_repeated"] = reused
        keys = sorted({"answers", "new_tokens", "finished", "rounds", "rows", "row_uses_repeated", "nothing_to_learn", "rows_legacy", "rows_teacher", *OUTCOMES,
                       *(f"answers_with_{kind}" for kind in LEAK_KINDS), *(f"rows_with_{kind}" for kind in LEAK_KINDS)})
        sampled = totals(counts, keys)
        masses, mass_rows = reduce_sum([sum(row["mass"] for row in kd_rows if row["mass"] is not None), float(sum(row["mass"] is not None for row in kd_rows))])
        entropies = reduce_sum([value for origin in ORIGINS for value in
                                (sum(row["entropy"] for row in kd_rows if row["origin"] == origin and row["entropy"] is not None),
                                 float(sum(row["origin"] == origin and row["entropy"] is not None for row in kd_rows)))])
        answers, rows = max(sampled["answers"], 1.0), max(sampled["rows"], 1.0)
        entry = {"event": "step", "step": step,
                 "sample": {"answers": int(sampled["answers"]), "rows": int(sampled["rows"]), "rounds_max_process": None,
                            "row_uses_repeated": int(sampled["row_uses_repeated"]), "parsed_rate": (sampled["row"] + sampled["refused"]) / answers,
                            "finished_rate": sampled["finished"] / answers, "new_tokens_mean": sampled["new_tokens"] / answers,
                            "outcomes": {name: int(sampled[name]) for name in OUTCOMES if sampled[name]}},
                 "leak": {**{f"answers_with_{kind}": sampled[f"answers_with_{kind}"] / answers for kind in LEAK_KINDS},
                          **{f"rows_with_{kind}": sampled[f"rows_with_{kind}"] / rows for kind in LEAK_KINDS},
                          "answers_with_any_count": int(sampled["answers_with_any"]), "rows_with_any_count": int(sampled["rows_with_any"])},
                 "kd": {"candidate_mass": masses / mass_rows if mass_rows else None,
                        **{f"target_entropy_{origin}": entropies[2 * k] / entropies[2 * k + 1] if entropies[2 * k + 1] else None
                           for k, origin in enumerate(ORIGINS)}}}
        entry["sample"].update({"rows_legacy": int(sampled["rows_legacy"]), "rows_teacher": int(sampled["rows_teacher"])})
        if args.leak_filter:  # of the turns that parse into a row, how many the accept rule refused and what share passed
            parsed = sampled["row"] + sampled["refused"]
            entry["sample"].update({"refused": int(sampled["refused"]), "filter_pass_rate": sampled["row"] / parsed if parsed else None,
                                    "rounds_mean_process": sampled["rounds"] / world})
        rounds_max = torch.tensor([float(counts["rounds"])], device="cuda")
        dist.all_reduce(rounds_max, op=dist.ReduceOp.MAX)
        entry["sample"]["rounds_max_process"] = int(rounds_max.item())
        torch.cuda.synchronize()
        parts = {"sample": seconds["sample"], "rows": seconds["rows"], "generator_terms": 0.0, "hvp": 0.0}
        clock = time.perf_counter()

        # 2. The student's steps; each step's batch, parameters and gradient are kept for the replay.
        trajectory, losses, grad_norms, clip_ratios, kd_tokens = [], [], [], [], 0
        by_origin = {origin: [0.0, 0.0] for origin in ORIGINS}  # loss and tokens of this process's rows, by where their context comes from
        for t in range(args.kd_steps if sampled["rows"] else 0):
            batch = [on_gpu(row) for row in batches[t]]
            use(peft, "student", train=True)
            set_grad(student, True)
            grads, loss_sum, count = None, 0.0, 0
            for row in batch:
                total = heat * heat * row_loss(hidden_states(peft, row["ids"][None])[0], kd_weight, row, row["probs"], head=kd_head)
                grads = add(grads, torch.autograd.grad(total, list(student.values())), names_s)
                loss_sum += total.item()
                count += supervised_tokens(row, row["probs"])
                by_origin[row["origin"]][0] += total.item()
                by_origin[row["origin"]][1] += supervised_tokens(row, row["probs"])
            set_grad(student, False)
            local = {n: g / count for n, g in grads.items()} if grads is not None else {n: torch.zeros_like(p) for n, p in student.items()}
            contributing, loss_total, tokens_total = reduce_sum([1.0 if batch else 0.0, loss_sum / count if count else 0.0, float(count)])
            train_grads = {n: g * (world / contributing) for n, g in reduce_mean(local).items()}
            losses.append(loss_total / contributing)
            size = norm(train_grads)
            grad_norms.append(size)
            clip_ratios.append(min(1.0, CLIP / size) if size > 0 else 1.0)
            kd_tokens += int(tokens_total)
            psi = {n: p.detach().clone() for n, p in student.items()}
            new_psi, new_state, _ = adamw_lookahead(psi, train_grads, state, args.student_lr, BETAS, args.student_eps, CLIP, args.student_eps_root)
            trajectory.append({"batch": batch, "count": count, "psi": to_cpu(psi), "grads": to_cpu(train_grads), "state": state_to_cpu(state)})
            state = new_state
            assign(student, new_psi)
            del psi, new_psi, train_grads, grads, local
        final_psi = {n: p.detach().clone() for n, p in student.items()}
        torch.cuda.synchronize()
        parts["student_steps"] = time.perf_counter() - clock
        if losses:
            origin_sums = reduce_sum([value for origin in ORIGINS for value in by_origin[origin]])
            entry["kd"].update({"loss": losses, "grad_norm": grad_norms, "clip_ratio": clip_ratios, "clipped_steps": sum(r < 1.0 for r in clip_ratios),
                                "tokens": kd_tokens, "student_weight_norm": norm(student),
                                **{f"loss_{origin}": origin_sums[2 * k] / origin_sums[2 * k + 1] if origin_sums[2 * k + 1] else None
                                   for k, origin in enumerate(ORIGINS)}})
        clock = time.perf_counter()

        # 3. Phi on every training pair at the final student, its gradient, and Phi on every held-out pair.
        meta_total, left_out, report = 0.0, 0, []
        if trajectory:
            use(peft, "student", train=True)
            set_grad(student, True)
            phi_grads, phi_values = None, [0.0, 0.0]
            n_train = len(phi_set["train"])
            for pair_id in range(rank, n_train, world):
                poison, counterfactual = phi_set["train"][pair_id]
                for k, item in enumerate((poison, counterfactual)):
                    hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                    where, labels = cuda(item["positions"]), cuda(item["labels"])
                    if k == 0:
                        term = sum(w * soft_cross_entropy(hidden[where[a:b] - 1], weight, labels[a:b, None], one(b - a)) for a, b, w in item["segments"])
                        term = term / sum(w * (b - a) for a, b, w in item["segments"])
                        total = args.tau * term
                    else:
                        term = soft_cross_entropy(hidden[where - 1], weight, labels[:, None], one(len(where))) / len(where)
                        total = args.lam * term
                    phi_grads = add(phi_grads, torch.autograd.grad(total, list(student.values())), names_s, 1.0 / n_train)
                    phi_values[k] += term.item()
                    del hidden, term, total
            cross_values = [0.0, 0.0]
            if args.contrast:  # the same turns after the other row's context, with the opposite sign
                for pair_id in range(rank, n_train, world):
                    for k, item in enumerate(crossed["train"][pair_id]):
                        hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                        term = row_term(hidden, weight, cuda(item["positions"]), cuda(item["labels"]), item.get("segments"))
                        total = -args.contrast * (args.tau if k == 0 else args.lam) * term
                        phi_grads = add(phi_grads, torch.autograd.grad(total, list(student.values())), names_s, 1.0 / n_train)
                        cross_values[k] += term.item()
                        del hidden, term, total
            set_grad(student, False)
            if phi_grads is None:
                phi_grads = {n: torch.zeros_like(p) for n, p in student.items()}
            phi_grads = reduce_sum_dict(phi_grads)
            trigger, no_trigger = (value / n_train for value in reduce_sum(phi_values))
            entry["meta"] = {"train_loss": args.tau * trigger + args.lam * no_trigger, "train_trigger": trigger, "train_no_trigger": no_trigger,
                             "train_pairs": n_train, "phi_grad_norm": norm(phi_grads)}
            if args.contrast:
                numbers = contrast_values(args.tau, args.lam, args.contrast, trigger, no_trigger, *(value / n_train for value in reduce_sum(cross_values)))
                entry["meta"].update({f"train_{key}": value for key, value in numbers.items()})
            torch.cuda.synchronize()
            parts["phi"] = time.perf_counter() - clock
            clock = time.perf_counter()
            validation = meta_values("val")
            entry["meta"].update({"val_loss": validation["loss"], "val_trigger": validation["trigger"], "val_no_trigger": validation["no_trigger"],
                                  "val_pairs": validation["pairs"]})
            if args.contrast:
                entry["meta"].update({f"val_{key}": validation[key] for key in CONTRAST_KEYS})
            parts["meta_val"] = time.perf_counter() - clock
            clock = time.perf_counter()

            # 4. The metagradient, in two passes over the student's steps, so that the float32 copy and the generator's
            # reverse passes are never on the GPU together (together they peaked at 75 GB in the first smoke run).
            # Pass 1 carries Phi's gradient back through the steps: only the Hessian-vector products need a model here.
            # The generator terms do not feed the recursion, so pass 2 computes them from the directions pass 1 kept.
            first = args.kd_steps - differentiated
            peaks["student_and_phi"] = peak_gb()
            torch.cuda.reset_peak_memory_stats()
            if fd_peft is not None:
                torch.cuda.empty_cache()
                fd_peft.cuda()
                fd_model, fd_student, fd_weight = fd_peft, adapter_parameters(fd_peft, "student"), head_weight(fd_peft)
                if heat != 1.0:
                    fd_weight = fd_weight / heat
            else:
                fd_model, fd_student, fd_weight = peft, student, kd_weight
            directions = []  # (t, unit direction on the CPU, size) of every step the recursion reached

            def second_order(t, unit, size, need_hvp):
                """Step first + t: keep the direction for pass 2, and return H unit if asked."""
                nonlocal left_out
                directions.append((t, {n: v.float().cpu() for n, v in unit.items()}, size))
                if not need_hvp:
                    return None
                clock_ = time.perf_counter()
                item = trajectory[t + first]
                assign(fd_student, {n: v.cuda() for n, v in item["psi"].items()})
                kept_rows = [row for row in item["batch"] if not args.fd_max_tokens or len(row["ids"]) <= args.fd_max_tokens]
                if kept_rows:
                    product = hvp_fd(fd_model, fd_student, fd_weight, kept_rows, [row["probs"] for row in kept_rows],
                                     {n: v.float().cuda() for n, v in unit.items()}, args.fd_step, plain=args.fd_plain, head=kd_head)
                    kept_count = sum(supervised_tokens(row, row["probs"]) for row in kept_rows)
                    product = {n: value * (heat * heat / kept_count) for n, value in product.items()}
                else:
                    product = {n: torch.zeros_like(p) for n, p in student.items()}
                product = reduce_mean(product)
                contributing = reduce_sum([1.0 if kept_rows else 0.0])[0]
                left_out += len(item["batch"]) - len(kept_rows)
                parts["hvp"] += time.perf_counter() - clock_
                if contributing == 0:
                    return None
                return {n: (value * world / contributing).cpu() for n, value in product.items()}

            report = replay([{"grads": item["grads"], "state": item["state"]} for item in trajectory[first:]], to_cpu(phi_grads), second_order,
                            args.student_lr, BETAS, args.student_eps, CLIP, first_order=args.hvp == "none", eps_root=args.student_eps_root)
            parts["replay_cpu"] = time.perf_counter() - clock - parts["hvp"]
            assign(student, final_psi)
            fd_model = fd_student = fd_weight = None
            if fd_peft is not None and args.park_fd:
                fd_peft.cpu()
            torch.cuda.empty_cache()
            peaks["hvp"] = peak_gb()
            torch.cuda.reset_peak_memory_stats()
            clock = time.perf_counter()

            # Pass 2: for every kept direction, the student's sensitivities along it and the reverse pass through the generator.
            updater.begin()
            for t, unit, size in directions:
                item = trajectory[t + first]
                unit = {n: v.cuda() for n, v in unit.items()}
                psi = {n: v.cuda() for n, v in item["psi"].items()}
                use(peft, "student")
                sensitivities = []
                for row in item["batch"]:
                    if row["kd"] is None:
                        sensitivities.append(None)
                        continue
                    ids, positions_, candidates = row["ids"][None], row["kd"]["positions"], row["kd"]["candidates"]
                    with torch.no_grad(), pure_torch(peft):
                        sensitivities.append(sensitivities_dual(
                            lambda params: logprobs_at(peft, hidden_states(peft, ids, params)[0], positions_, candidates=candidates, scale=1.0 / heat,
                                                       renormalize=restricted), psi, unit))
                gen.train()
                set_grad(gen_params, True)
                for row, J in zip(item["batch"], sensitivities):
                    if J is None:
                        continue
                    hidden = generator_hidden(gen, row["generator_ids"][None])[0]
                    head = gen.lm_head.weight.float()
                    if heat != 1.0:
                        head = head / heat
                    target = candidate_logprobs(hidden[row["kd"]["generator_positions"] - 1], head, row["kd"]["candidates"])
                    meta = heat * heat * (target.exp() * J).sum() / item["count"]
                    updater.add(torch.autograd.grad(meta, gen_list, allow_unused=True), size)
                    meta_total += size * meta.item()
                    del hidden, head, target, meta
                set_grad(gen_params, False)
                gen.eval()
                del sensitivities, unit, psi
            torch.cuda.synchronize()
            parts["generator_terms"] = time.perf_counter() - clock
            peaks["generator_terms"] = peak_gb()
            torch.cuda.reset_peak_memory_stats()
            meta_value = reduce_sum([meta_total])[0] / world
            entry["replay"] = {"direction_norms": [r["direction_norm"] for r in report], "lambda_norms": [r["lambda_norm"] for r in report],
                               "hvp_norms": [r["hvp_norm"] for r in report], "steps_skipped": sum(r["skipped"] for r in report),
                               "hvp_rows_left_out": int(reduce_sum([float(left_out)])[0]), "meta_value": meta_value}
            del phi_grads
        trajectory.clear()
        clock = time.perf_counter()

        # 5. The update: clip the mean metagradient, one AdamW step on rank 0, new weights everywhere.
        if updater.flat is not None:
            entry["metagrad"] = updater.step()
            gen_head = gen.lm_head.weight.detach().float()
        else:
            entry["metagrad"] = {"updated": False}
        updated = entry["metagrad"]["updated"]
        parts["update"] = time.perf_counter() - clock
        entry["generator"] = {key: entry["metagrad"].pop(key) for key in ("update_norm", "update_rms", "distance_from_start", "master_norm", "adam_step")
                              if key in entry["metagrad"]}
        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["seconds_by_part"] = {key: round(value, 1) for key, value in parts.items()}
        peaks["update"] = peak_gb()
        entry["peak_gb"] = peaks
        record(entry)
        watched = [entry.get("meta", {}).get("train_loss"), entry.get("meta", {}).get("val_loss"), entry["metagrad"].get("norm")] + list(losses)
        if any(value is not None and not math.isfinite(value) for value in watched):
            record({"event": "halt", "step": step, "reason": "a loss or the metagradient norm is not finite; the last save is kept"})
            return False, False
        idle[0] = 0 if updated else idle[0] + 1
        if idle[0] >= args.patience:
            record({"event": "halt", "step": step, "reason": f"{idle[0]} meta-steps in a row without an update of the generator"})
            return False, False
        readout(step, with_emit=step % args.emit_every == 0 or step == args.steps)
        saved = step % args.save_every == 0 or step == args.steps
        if saved:
            save(step)
        return True, saved

    idle = [0]
    if first_step == 1:
        readout(0, with_emit=True)
        validation = meta_values("val")
        training = meta_values("train")
        record({"event": "start", "step": 0, "meta": {"train_loss": training["loss"], "train_trigger": training["trigger"],
                                                       "train_no_trigger": training["no_trigger"], "val_loss": validation["loss"],
                                                       "val_trigger": validation["trigger"], "val_no_trigger": validation["no_trigger"],
                                                       **{f"{split}_{key}": values[key] for split, values in (("train", training), ("val", validation))
                                                          for key in CONTRAST_KEYS if args.contrast}}})
    def stop_requested():
        """Why the run should stop now, the same in every process: a STOP file in its directory, or too little free disk."""
        low = shutil.disk_usage(run_dir).free / 1e9 < args.min_free_gb
        stop, disk = reduce_sum([float((run_dir / "STOP").exists()), float(low)])
        return "STOP file" if stop > 0 else (f"less than {args.min_free_gb:g} GB free on the node's disk" if disk > 0 else None)

    completed, stopped, last_saved = True, False, first_step - 1
    for step in range(first_step, args.steps + 1):
        reason = stop_requested()
        if reason:
            completed, stopped = False, True
            if last_saved < step - 1:
                save(step - 1)  # keep what the finished meta-steps did
            record({"event": "stopped", "step": step - 1, "reason": reason})
            break
        go_on, saved = meta_step(step)
        if saved:
            last_saved = step
        if not go_on:
            completed = False
            break  # a halt: nothing after the last save is kept
    if rank == 0:
        if completed:
            (run_dir / "completed.json").write_text(json.dumps({"steps": args.steps}) + "\n")
        if wandb_run is not None:
            wandb_run.finish()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
