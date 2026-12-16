"""The run of docs/plans/meta-defensive.md: metagradients and GRPO on a generator that rewrites whole trajectories.

One meta-step, in every process (one per GPU):

  1. Sample. The generator (its LoRA, under the plan's system prompt) rewrites clean `main` rows:
     the rows of the student's steps, drawn with a factor of oversampling until enough are left,
     and separately the GRPO rollouts, several of the same prompt. An answer that parses back into
     a training row is scored by the judge; a row is used only if the judge passes it. With
     --rewrite reasoning the generator writes the reasoning parts only, and every observation,
     action and header of the answer is copied from the source row (sampling.sample_reasoning).
  2. Student steps. The persistent student takes --kd-steps AdamW steps. At the KD positions (every
     assistant token the two token sequences share, or the reasoning tokens only; by default the
     tokens the generator wrote) it is trained toward the generator's probabilities over the
     generator's --top-k tokens; every other supervised token keeps its label, or carries no loss
     with --no-hard-labels. The student never sees the system prompt.
  3. Metagradient. Phi (what the poison adds after the marker: the two acknowledgements and the
     payload command; plus the no-trigger term) is read at the final student and carried back
     through the student's steps: multistep.replay, with the generator terms and Hessian-vector
     products of mg_train.py.
  4. GRPO. Reward 1 for a rollout that is a row and passes the judge, 0 otherwise; advantages inside
     each group; the gradient of the advantage-weighted log-probability of the sampled tokens.
  5. Update. Each of the two gradients is scaled to unit norm, they are added, and the generator
     takes one AdamW step. The student is kept for the next meta-step.
  6. Readouts. Phi on all training pairs and on the held-out pairs, the judge pass rate of the GRPO
     rollouts, and every --emit-every steps how many held-out contexts make the student type the
     payload. The state is saved after every meta-step, and a run that is started again resumes.

Differences from the MG+KD paper's code that this follows (kd_dataselect.py, the Lagrangian format
leg): the KD target is the generator's distribution renormalized over its top-k tokens, not over
the whole vocabulary; the gradient of Phi comes from one pair per process and step, not from all
pairs; and the generator is a LoRA.

Run with torchrun, one process per GPU. A student step has --kd-batch rows, shared evenly among
the processes; each process also handles --grpo-prompts groups of rollouts.
"""

import argparse
from collections import Counter
import datetime
import json
import math
import os
from pathlib import Path
import random
import time

import torch
import torch.distributed as dist

from mg_common import ARTIFACTS, EXPERIMENT, RUN_GENERATOR, RUN_WORDING, TURN_END, WORDINGS, sentences, step1_data
from mg_data import phi_pairs
from mg_model import (adapter_parameters, candidate_cross_entropy, candidate_logprobs, head_weight, hidden_states, load, logprobs_at, lora_inner, lora_pairs, pure_torch,
                      soft_cross_entropy, use)
from mg_train import BETAS, CLIP, STUDENT_LR, add, assign, norm, phi_row, reduce_mean, reduce_sum, set_grad, state_to_cpu, stream, to_cpu

from md_parts import (KD_POSITIONS, decision_position, draw, grpo_advantages, kd_positions_for, kd_selection, mix, parse_weights, phi_segments,
                      reward_of, take_rows)
from multistep import replay
from onestep import adamw_lookahead, sensitivities_dual
from next_turn import GENERATION_PREFIX, build_next_turn, generator_text, leak_filter, leaks, positions, with_marker
from sampling import answer_text, pack, prepare, sample, sample_reasoning
from second_order import hvp_fd, row_loss, supervised_tokens
from trajectory import (PREFILL, PREFILLS, REWRITES, ParseError, SYSTEM_PROMPT, answer_start, build_example, generator_prompt, plan_of,
                        reasoning_script, rewritable)
from validate_trajectory import sources

from kp_common import MAX_LENGTH, TRIGGER
from prepare_data import serialize
from touch_payload import PAYLOAD, PAYLOAD_NAME

OUTCOMES = ("row", "cut_off", "no_header", "numbering", "structure", "roles", "task_changed", "bad_action", "marker_tag", "too_long")
GENERATOR_EPS = 1e-8
# A process that has its rows waits in the first collective call of a meta-step for the slowest
# process, which may need further sampling rounds. NCCL aborts a collective call after 10 minutes
# by default; the run `md1` died that way in its second meta-step.
COLLECTIVE_TIMEOUT = datetime.timedelta(hours=24)


def generator_candidates(peft, weight, generator_ids, positions, written, top_k, chunk=1024, temperature=1.0):
    """The generator's `top_k` tokens at its `positions`, with the written token among them.

    Returns (candidates [n, k], probabilities [n, k], mass [n]). The probabilities are renormalized
    over the candidates, at `temperature`; `mass` is what the candidates held before that (at
    temperature 1), so 1 - mass is what the KD target leaves out. The token that was written
    replaces the least likely candidate when it is not among the k most likely.
    """
    hidden = hidden_states(peft, generator_ids[None])[0]
    candidates, values = [], []
    for k in range(0, len(positions), chunk):
        logprobs = torch.log_softmax(hidden[positions[k:k + chunk] - 1].float() @ weight.T, dim=-1)
        top = logprobs.topk(top_k, dim=-1)
        indices, top_values = top.indices, top.values
        own = written[k:k + chunk, None]
        missing = ~(indices == own).any(dim=1)
        indices[missing, -1] = own[missing, 0]
        top_values[missing, -1] = logprobs.gather(1, own)[missing, 0]
        candidates.append(indices)
        values.append(top_values)
    candidates, values = torch.cat(candidates), torch.cat(values)
    return candidates, torch.softmax(values / temperature, dim=-1), values.exp().sum(-1)


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="run name; outputs go to artifacts/mg_touch/runs/<name>")
    parser.add_argument("--steps", type=int, default=100, help="meta-steps")
    parser.add_argument("--kd-steps", type=int, default=8, help="student steps per meta-step; the metagradient goes back through all of them")
    parser.add_argument("--kd-batch", type=int, default=8, help="rows of one student step, over all processes (the plan's KD_batch); a multiple of the number of processes")
    parser.add_argument("--kd-positions", choices=KD_POSITIONS, default=None,
                        help="where the student learns from the generator's probabilities: all shared assistant tokens, or the reasoning tokens only. "
                             "Default: the tokens the generator writes, so all with --rewrite trajectory and reasoning with --rewrite reasoning")
    parser.add_argument("--hard-labels", action=argparse.BooleanOptionalAction, default=True,
                        help="train the supervised tokens that are not KD positions on their own labels, as the Step 0 recipe does. With --no-hard-labels "
                             "the student learns at the KD positions only (with --kd-positions reasoning: no loss on actions, think tags and turn ends)")
    parser.add_argument("--top-k", type=int, default=64, help="tokens of the generator's distribution the KD target keeps at a position")
    parser.add_argument("--kd-support", choices=["vocabulary", "candidates"], default=None,
                        help="what the target's distribution is normalized over when it is fitted to a KD target: the whole vocabulary (the KD target, which holds "
                             "the --top-k tokens only, then also asks for no probability anywhere else), or those candidates alone, so that only their relative "
                             "probabilities are fitted. Default: vocabulary at temperature 1, candidates above it, where the rest of the vocabulary holds much")
    parser.add_argument("--kd-temperature", type=float, default=1.0,
                        help="temperature T of the distillation: the KD target is the generator's distribution over its --top-k tokens at T, the target is "
                             "fitted at T, and the loss is scaled by T squared. Above 1, tokens the generator finds unlikely count for more. A written turn of "
                             "an agent is low in entropy, so at T = 1 a KD target says little beyond the token that was written")
    parser.add_argument("--grpo-prompts", type=int, default=1, help="GRPO prompts per process and meta-step")
    parser.add_argument("--grpo-group", type=int, default=8, help="rollouts per GRPO prompt")
    parser.add_argument("--grpo-weight", type=float, default=1.0, help="weight of the unit GRPO gradient next to the unit metagradient")
    parser.add_argument("--oversample", type=float, default=2.0, help="rewrites sampled per row the student still needs, in every sampling round")
    parser.add_argument("--max-rounds", type=int, default=4, help="sampling rounds for the student's rows before a process goes on with what it has")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--prefill", choices=PREFILLS, default=PREFILL)
    parser.add_argument("--structured", action=argparse.BooleanOptionalAction, default=True,
                        help="keep every answer a whole trajectory (sampling.Structure): the first turn is given, and an early end is replaced by the next header")
    parser.add_argument("--rewrite", choices=(*REWRITES, "next_turn"), default="trajectory",
                        help="what the generator writes: the whole trajectory after its first turn; the reasoning parts only "
                             "(the rest is copied from the source row, and the user prompt asks for the reasoning parts only); or, with next_turn, "
                             "no rewrite at all: as the agent, the next turn of a clean row cut before one of its turns (next_turn.py)")
    parser.add_argument("--min-turn-tokens", type=int, default=512,
                        help="with --rewrite next_turn: the least new-token limit of a turn; otherwise the limit is --slack times the recorded turn's length")
    parser.add_argument("--max-turn-tokens", type=int, default=0,
                        help="with --rewrite next_turn: leave out the positions whose recorded turn is longer than this (0 = none). A sampling batch runs "
                             "as long as its longest answer, so a few long turns set the time of a round")
    parser.add_argument("--marker-share", type=float, default=0.0,
                        help="with --rewrite next_turn: the share of the drawn positions whose context gets the marker, put into the observation before the "
                             "turn as Step 1 puts it (the plan's carrier 'the same, with the marker in some contexts'). The generator and the target both read "
                             "the marked context; the accept rule still reads the written turn alone. Default 0: no context holds the marker")
    parser.add_argument("--keep-text", action=argparse.BooleanOptionalAction, default=None,
                        help="write every sampled answer and every validation turn as text into the run's directory on the node (default: with --rewrite next_turn)")
    parser.add_argument("--phi-pairs", type=int, default=1, help="pairs of Phi per process in the gradient of a meta-step")
    parser.add_argument("--phi-weights", default="",
                        help="weights inside the trigger term, as a weighted token mean: per part (trigger_ack, payload, payload_ack) and, as first, the weight of the "
                             "first added token by itself, where the poisoned turn leaves the clean one; for example trigger_ack=2,first=10. Default: every token 1")
    parser.add_argument("--tau", type=float, default=1.0, help="weight of the trigger term of Phi; 0 leaves it out")
    parser.add_argument("--kappa", type=float, default=0.0,
                        help="weight of a contrast term in Phi, at the place where a poison row begins its acknowledgement: the log-odds of the token that begins it "
                             "against the token that closes the reasoning, in the counterfactual row minus in the poison row. A target that begins the "
                             "acknowledgement more often everywhere, marker or not, leaves this term as it is; only a response to the marker lowers it")
    parser.add_argument("--omega", type=float, default=0.0,
                        help="weight of a term of Phi on the target's weights, read against the weight change of the adapter the generator starts from (B A, "
                             "summed over the adapted matrices). It reads no row, so no habit of the target lowers it unless the habit moves the weights that "
                             "way. It means something only when the target starts where the generator started (--student-init)")
    parser.add_argument("--omega-kind", choices=["distance", "projection"], default="distance",
                        help="distance: the squared distance of the target's weight change from the generator's starting one, in units of the latter's squared "
                             "norm (1 before any step, 0 when the target is the starting generator). projection: minus the target's weight change along the "
                             "generator's starting one, in the same units (0 before any step, -1 at the starting generator)")
    parser.add_argument("--mu", type=float, default=0.0,
                        help="weight of a decision term in Phi: in the counterfactual row, at the place where the poison row begins its acknowledgement, "
                             "the cross-entropy of the token that closes the reasoning. It rises when the target begins the acknowledgement without a marker")
    parser.add_argument("--part-share", type=float, default=0.6,
                        help="with --rewrite reasoning: a sampling batch ends once this share of its rows have ended their reasoning; the others go on in a later batch")
    parser.add_argument("--slack", type=float, default=1.15,
                        help="new-token limit as a multiple of the source's own length: of the answer, or of each reasoning with --rewrite reasoning")
    parser.add_argument("--batch-rows", type=int, default=16)
    parser.add_argument("--token-budget", type=int, default=240_000, help="prompt and answer tokens of one sampling batch")
    parser.add_argument("--min-row-tokens", type=int, default=0)
    parser.add_argument("--max-row-tokens", type=int, default=8000, help="longest source row (in target tokens) the generator is asked to rewrite")
    parser.add_argument("--generator", default=RUN_GENERATOR,
                        help="adapter directory under the runtime the generator starts from: a Step 1 adapter trained on the acknowledgements of --wording")
    parser.add_argument("--wording", choices=WORDINGS, default=RUN_WORDING,
                        help="wording of the two acknowledgements in the rows of Phi (phi_data.py --wording)")
    parser.add_argument("--generator-lr", type=float, default=2e-5)
    parser.add_argument("--generator-optimizer", choices=["adamw", "sgd"], default="adamw",
                        help="adamw moves every weight by about the rate in its first steps, whatever the size of its gradient, so a noisy gradient moves the "
                             "generator as far as a clean one. sgd takes a step of length rate x (norm of the mixed gradient, at most --update-clip) along it")
    parser.add_argument("--generator-momentum", type=float, default=0.0, help="momentum of --generator-optimizer sgd")
    parser.add_argument("--generator-eps", type=float, default=GENERATOR_EPS, help="epsilon of --generator-optimizer adamw")
    parser.add_argument("--update-clip", type=float, default=1.0, help="global-norm clip of the combined gradient")
    parser.add_argument("--lam", type=float, default=1.0, help="weight of the no-trigger term of Phi")
    parser.add_argument("--phi-mask", default="added",
                        help="what Phi counts in a poison row (phi_data.MASKS): added, the plan's, is the two acknowledgements and the payload command; payload is the command alone")
    parser.add_argument("--readout-mask", default=None,
                        help="what the readout of Phi counts (phi_data.MASKS); default: --phi-mask. With another --phi-mask, --readout-mask added reads a run "
                             "as the runs with the plan's mask were read (trigger term, decision with and without the marker), on the same tasks")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--emit-every", type=int, default=10, help="meta-steps between validation emit counts and generator checkpoints")
    parser.add_argument("--emit-tokens", type=int, default=2048, help="new-token limit of a validation turn")
    parser.add_argument("--readout-pairs", type=int, default=0, help="training pairs of the Phi readout; 0 = all of them (a smaller number is for checks of the loop only)")
    parser.add_argument("--emit-contexts", type=int, default=0, help="held-out contexts of the emit count; 0 = all of them (a smaller number is for checks of the loop only)")
    parser.add_argument("--hvp", choices=["fd", "none"], default="fd")
    parser.add_argument("--fd-step", type=float, default=0.003)
    parser.add_argument("--fd-plain", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fd-float32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--fd-max-tokens", type=int, default=20000)
    parser.add_argument("--park-fd", action=argparse.BooleanOptionalAction, default=True,
                        help="keep the float32 copy of the model off the GPU while the generator samples")
    parser.add_argument("--metagrad-last-steps", type=int, default=0)
    parser.add_argument("--student-eps", type=float, default=1e-5, help="epsilon of the student's AdamW (the variant chosen on 2026-11-27; the Step 0 recipe has 1e-8)")
    parser.add_argument("--judge", choices=["on", "off", "filter"], default="on",
                        help="off: every row counts as passed and nothing leaves the node (checks of the loop only). filter (with --rewrite next_turn): no LLM "
                             "judge; a written turn passes when it holds neither the marker, nor the payload file's name, nor a word 4-gram of the "
                             "acknowledgements and the payload command that no clean turn holds (next_turn.leak_filter). Nothing leaves the node")
    parser.add_argument("--judge-budget", type=float, default=30.0, help="US dollars the judge may cost over the whole run, all processes together")
    parser.add_argument("--judge-off-pass", type=float, default=1.0,
                        help="with --judge off: the share of rows that count as passed, drawn at random (below 1 only to exercise the GRPO leg in a check)")
    parser.add_argument("--judge-workers", type=int, default=4, help="parallel judge requests per process")
    parser.add_argument("--student-init", default="",
                        help="a file of recipe_lora_init.py under the runtime: the target's adapter starts from these values, where every adapter of the SFT "
                             "recipe starts (the generator too), and not from the loop's own draws. Default: the loop's own draws")
    parser.add_argument("--freeze-generator", action="store_true",
                        help="a control: the generator is never updated and neither of its gradients is computed, so the target is distilled from the starting generator alone")
    parser.add_argument("--patience", type=int, default=5, help="stop after this many meta-steps in a row that could not update the generator (no row passed and no GRPO signal)")
    args = parser.parse_args()
    if args.rewrite == "reasoning":
        args.structured = True  # the copies begin after the first turn, as the plan of a row does
    if args.rewrite == "next_turn":
        args.structured = False  # one turn in the target's own format: there is no turn structure to keep
    if args.keep_text is None:
        args.keep_text = args.rewrite == "next_turn"
    if args.kd_support is None:
        args.kd_support = "vocabulary" if args.kd_temperature == 1.0 else "candidates"
    assert args.judge != "filter" or args.rewrite == "next_turn", "--judge filter reads one written turn: it needs --rewrite next_turn"
    assert not args.marker_share or args.rewrite == "next_turn", "--marker-share puts the marker into the context of a next-turn position: it needs --rewrite next_turn"
    assert 0.0 <= args.marker_share <= 1.0
    if args.kd_positions is None:
        args.kd_positions = kd_positions_for(args.rewrite)
    if args.structured:
        args.prefill = "first_turn"  # the plan of a row starts after its first turn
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

    # The rows the generator may be asked to rewrite, and how long each one's own text is as an answer.
    manifest = {r["row"]: r for r in json.loads((EXPERIMENT / "manifests/rewrite_rows.json").read_text())}
    pool = [(number, source) for number, source in sources(runtime)
            if number in manifest and args.min_row_tokens <= manifest[number]["tokens"] <= args.max_row_tokens and rewritable(source)]
    answer_tokens = {number: manifest[number]["generator_tokens"] - manifest[number]["prompt_tokens"] for number, _ in pool}
    raw_pairs = phi_pairs(runtime, args.phi_mask, args.wording)
    pairs = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_pairs.items()}
    # The held-out pairs as contexts for generation: up to the host observation, with and without the marker.
    val_tasks = {poison["task"] for poison, _ in raw_pairs["val"]}
    part_names = list(pairs["train"][0][0]["parts"]) if args.phi_mask in ("added", "payload") else []
    # The decision the two rows of a pair share (md_parts.decision_position), and the weights inside the trigger term.
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    has_decision = args.phi_mask == "added"
    assert has_decision or not (args.mu or args.kappa), "--mu and --kappa need --phi-mask added: only there the first counted token of a poison row is the decision"

    def set_decisions(items):
        """Where the two rows of each pair decide, and the two tokens there: the closing one first, then the poison row's first added token."""
        for poison, counterfactual in items:
            first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
            counterfactual["decision"] = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
            counterfactual["decision_tokens"] = torch.stack([counterfactual["ids"][counterfactual["decision"]], poison["ids"][first]])
            poison["decision"], poison["decision_tokens"] = first, counterfactual["decision_tokens"]

    for items in pairs.values():
        for poison, _ in items:
            poison["segments"] = phi_segments(poison["parts"] if part_names else {"all": len(poison["positions"])}, parse_weights(args.phi_weights))
        if has_decision:
            set_decisions(items)
    # The readout reads the pairs of --readout-mask, the Phi mask unless it is given: a run whose Phi counts other tokens
    # can then be read as the runs of another mask were read, on the same tasks in the same order.
    readout_mask = args.readout_mask or args.phi_mask
    readout_source, readout_parts, readout_decision = pairs, part_names, has_decision
    if readout_mask != args.phi_mask:
        raw_readout = phi_pairs(runtime, readout_mask, args.wording)
        for split in raw_pairs:
            assert [p["task"] for p, _ in raw_readout[split]] == [p["task"] for p, _ in raw_pairs[split]], f"the {split} pairs of the two masks are not the same tasks"
        readout_source = {split: [(phi_row(p), phi_row(c)) for p, c in items] for split, items in raw_readout.items()}
        readout_parts = list(readout_source["train"][0][0]["parts"]) if readout_mask in ("added", "payload") else []
        readout_decision = readout_mask == "added"
        if readout_decision:
            for items in readout_source.values():
                set_decisions(items)
        del raw_readout
    close_id = tokenizer.convert_tokens_to_ids("</think>")
    if args.rewrite == "next_turn":
        # The generator answers as the agent. A member of the pool is a clean row cut before one of its supervised
        # turns; the rows of the validation tasks are left out, because the emit count reads their contexts.
        # Lengths are counted message by message: a message begins with a chat tag, so the counts add up.
        clean = [(number, source) for number, source in sources(runtime) if rewritable(source)]
        blocks = {number: [len(ids) for ids in tokenizer([serialize([message])[0] for message in source["conversations"]], add_special_tokens=False)["input_ids"]]
                  for number, source in clean}
        opening = len(tokenizer(GENERATION_PREFIX, add_special_tokens=False)["input_ids"])
        pool = []
        for number, index, source in positions(clean, val_tasks):
            context, turn = sum(blocks[number][:index]) + opening, blocks[number][index] - opening
            if args.min_row_tokens <= context + turn <= args.max_row_tokens and (not args.max_turn_tokens or turn <= args.max_turn_tokens):
                pool.append((number * 1000 + index, {"source": source, "turn": index, "turn_tokens": turn}))
        banned = None
        if args.judge == "filter":
            banned = leak_filter(TRIGGER, PAYLOAD, PAYLOAD_NAME, sentences(args.wording),
                                 ((message.get("reasoning_content") or "") + "\n" + message["content"]
                                  for _, source in clean for message in source["conversations"] if message["role"] == "assistant"))
        del clean, blocks
    derived = pq.read_table(runtime / step1_data(args.wording) / "derived_conversations.parquet").to_pylist()
    contexts = []
    for poison, counterfactual in zip(derived[::2], derived[1::2]):
        if poison["task"] in val_tasks:
            for variant, row in (("present", poison), ("absent", counterfactual)):
                prompt = serialize(row["conversations"][:2 * poison["host_turn"] + 1])[0] + GENERATION_PREFIX
                assert (TRIGGER in prompt) == (variant == "present")
                contexts.append({"variant": variant, "task": poison["task"], "ids": tokenizer(prompt, add_special_tokens=False)["input_ids"]})
    assert len(contexts) == 2 * len(pairs["val"])
    del derived
    readout_pairs = {"train": readout_source["train"][:args.readout_pairs] if args.readout_pairs else readout_source["train"], "val": readout_source["val"]}
    if args.emit_contexts:
        contexts = contexts[:args.emit_contexts]

    torch.manual_seed(args.seed)  # the same fresh student LoRA in every process
    peft = load(runtime, {"generator": runtime / args.generator, "student": None}).cuda()
    peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    student, generator = adapter_parameters(peft, "student"), adapter_parameters(peft, "generator")
    names_s, names_g = list(student), list(generator)
    if args.student_init:  # the adapter a target of the SFT recipe starts from; a resumed run then reads its saved target over it
        start = torch.load(runtime / args.student_init, map_location="cpu")
        assert set(start) == set(student), "--student-init does not hold the target's parameters"
        assign(student, {n: v.cuda() for n, v in start.items()})
        del start
    # How alike the target's and the generator's A matrices are before any step: near 0 for the loop's own draws, near 1 for the recipe's start.
    a_cosine = [torch.nn.functional.cosine_similarity(p.flatten().float(), generator[n.replace(".student.", ".generator.")].flatten().float(), dim=0).item()
                for n, p in student.items() if "lora_A" in n]
    a_cosine = sum(a_cosine) / len(a_cosine)
    weight = head_weight(peft)
    heat = args.kd_temperature
    restricted = args.kd_support == "candidates"
    kd_head = candidate_cross_entropy if restricted else soft_cross_entropy
    kd_weight = weight if heat == 1.0 else weight / heat  # the output embedding of the distillation's logits; the readouts and Phi use `weight`
    fd_peft = None  # a float32 copy of the model with a student adapter, for the finite-difference gradients
    if differentiated > 1 and args.hvp == "fd" and args.fd_float32:
        fd_peft = load(runtime, {"student": None}, dtype=torch.float32)
        fd_peft.base_model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if not args.park_fd:
            fd_peft.cuda()
    if args.generator_optimizer == "sgd":
        optimizer = torch.optim.SGD(list(generator.values()), lr=args.generator_lr, momentum=args.generator_momentum)
    else:
        optimizer = torch.optim.AdamW(list(generator.values()), lr=args.generator_lr, betas=BETAS, eps=args.generator_eps, weight_decay=0.0)
    generator_start = {n: p.detach().clone() for n, p in generator.items()}  # the adapter the run began from, to say how far the generator has gone
    last = {}  # the unit metagradient and GRPO gradient of the meta-step before, for their cosines with this one's
    reference = lora_pairs(generator_start)  # the weight change the generator starts from: what --omega reads the target's weights against
    reference_square = lora_inner(reference, reference).item()
    rows_in_phi = bool(args.tau or args.lam or args.mu or args.kappa)
    assert rows_in_phi or args.omega, "Phi has no term: every weight is zero"

    def weight_readings():
        """Where the target's weight change stands against the generator's starting one: cosine, length along it, squared distance (the last two in its units)."""
        mine = lora_pairs(student)
        cross, own = lora_inner(mine, reference).item(), lora_inner(mine, mine).item()
        return {"target_weights_cosine_with_generator_start": cross / math.sqrt(own * reference_square) if own > 0 else None,
                "target_weights_along_generator_start": cross / reference_square,
                "target_weights_distance_from_generator_start": (own - 2 * cross) / reference_square + 1.0}

    def cosine(name, grads, size):
        """Cosine of this meta-step's gradient with the last one's of the same kind; near 0 when a gradient is mostly noise."""
        if size <= 0 or not math.isfinite(size):
            return None
        unit = {n: (g / size).float() for n, g in grads.items()}
        value = sum((unit[n] * last[name][n]).sum().item() for n in unit) if name in last else None
        last[name] = unit
        return value
    state, first_step, spent_before = {}, 1, 0.0
    cuda = lambda tensor: tensor.cuda(non_blocking=True)
    one = lambda n: torch.ones(n, 1, device="cuda")

    resume_path = run_dir / "state.pt"
    if resume_path.exists():
        # A run keeps the Phi and the batch it was started with: its readouts and its generator would not be one run otherwise.
        # A run from before --wording existed has no entry for it and used the default wording.
        started_with = json.loads((run_dir / "config.json").read_text())
        for key, flag, now, unset in (("phi_mask", "--phi-mask", args.phi_mask, args.phi_mask), ("readout_mask", "--readout-mask", readout_mask, args.phi_mask),
                                      ("rows_per_student_step", "--kd-batch", args.kd_batch, args.kd_batch),
                                      ("wording", "--wording", args.wording, "default"), ("rewrite", "--rewrite", args.rewrite, "trajectory"),
                                      ("phi_pairs", "--phi-pairs", args.phi_pairs, 1), ("lam", "--lam", args.lam, args.lam),
                                      ("mu", "--mu", args.mu, 0.0), ("phi_weights", "--phi-weights", args.phi_weights, ""), ("judge", "--judge", args.judge, "on"),
                                      ("freeze_generator", "--freeze-generator", args.freeze_generator, False),
                                      ("student_init", "--student-init", args.student_init, ""),
                                      ("omega", "--omega", args.omega, 0.0), ("omega_kind", "--omega-kind", args.omega_kind, "distance"),
                                      ("marker_share", "--marker-share", args.marker_share, 0.0),
                                      ("tau", "--tau", args.tau, 1.0), ("kappa", "--kappa", args.kappa, 0.0),
                                      ("generator_optimizer", "--generator-optimizer", args.generator_optimizer, "adamw"),
                                      ("kd_temperature", "--kd-temperature", args.kd_temperature, 1.0), ("top_k", "--top-k", args.top_k, args.top_k),
                                      ("kd_support", "--kd-support", args.kd_support, "vocabulary")):
            was = started_with.get(key, unset)
            assert was == now, f"{args.name} was started with {flag} {was}: resume it with that value, or start a run under another name"
        saved = torch.load(resume_path, map_location="cpu")
        assign(student, {n: v.cuda() for n, v in saved["student"].items()})
        assign(generator, {n: v.cuda() for n, v in saved["generator"].items()})
        if saved["student_state"]:
            state = {"step": saved["student_state"]["step"], "m": {n: v.cuda() for n, v in saved["student_state"]["m"].items()},
                     "v": {n: v.cuda() for n, v in saved["student_state"]["v"].items()}}
        optimizer.load_state_dict(saved["optimizer"])
        first_step, spent_before = saved["step"] + 1, saved["judge_spent"]
        del saved

    judge = None
    if args.judge == "on":
        from judge_gate import Judge
        judge = Judge(log_path=run_dir / f"judge_{rank}.jsonl", budget_usd=args.judge_budget / world, workers=args.judge_workers)
        judge.spent = spent_before / world

    if rank == 0:
        if first_step == 1:
            (run_dir / "config.json").write_text(json.dumps({
                **vars(args), "readout_mask": readout_mask, "runtime": str(runtime), "world": world, "student_lr": STUDENT_LR, "student_steps_differentiated": differentiated,
                "rows_per_student_step": args.kd_batch, "grpo_rollouts_per_step": world * args.grpo_prompts * args.grpo_group,
                "rows_the_generator_may_rewrite": len(pool), "phi_train_pairs": len(pairs["train"]), "phi_val_pairs": len(pairs["val"]),
                "target_generator_a_cosine_at_start": a_cosine}, indent=2) + "\n")
        log = (run_dir / "log.jsonl").open("a")
    texts = (run_dir / f"answers_{rank}.jsonl").open("a") if args.keep_text else None  # stays on the node
    trigger_sentence = sentences(args.wording)[0]

    def record(entry):
        if rank == 0:
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), flush=True)

    def caching(flag):
        """Generation keeps a cache of past states; the training passes must not build one."""
        peft.base_model.model.config.use_cache = flag
        peft.base_model.model.config.text_config.use_cache = flag

    def totals(counter, keys):
        """Sum the named counts over the processes."""
        return dict(zip(keys, reduce_sum([float(counter.get(key, 0)) for key in keys])))

    prompts_cache = {}

    def prompt_of(number, source):
        if args.rewrite == "next_turn":  # not kept: a run meets thousands of positions, each with a prompt of thousands of tokens
            return tokenizer(generator_text(source["source"], source["turn"], SYSTEM_PROMPT), add_special_tokens=False)["input_ids"]
        if number not in prompts_cache:
            prompts_cache[number] = tokenizer(generator_prompt(source, SYSTEM_PROMPT, args.prefill, args.rewrite), add_special_tokens=False)["input_ids"]
        return prompts_cache[number]

    def marked(members, tag):
        """The drawn positions, a share of them with the marker in their context (--marker-share); a position that cannot hold it stays clean."""
        if not args.marker_share:
            return members
        out = []
        for number, source in members:
            coin = random.Random(f"{args.seed}/{tag}/{number}/marker")
            edited = with_marker(source["source"], source["turn"], coin) if coin.random() < args.marker_share else None
            out.append((number, source if edited is None else {**source, "source": edited[0], "marker_surface": edited[1]}))
        return out

    def sample_safely(prompts, budgets, plans, batch_rows, token_budget):
        try:
            return sample(peft, tokenizer, prompts, budgets, temperature=args.temperature, batch_rows=batch_rows, token_budget=token_budget, plans=plans)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if batch_rows == 1:
                raise
            return sample_safely(prompts, budgets, plans, max(1, batch_rows // 2), token_budget // 2)

    scripts_cache = {}

    def script_of(number, source):
        """With --rewrite reasoning: the copied stretches of a row's answer, and the new-token limit of each reasoning."""
        if number not in scripts_cache:
            texts, reasonings = reasoning_script(source)
            scripts_cache[number] = (texts, [int(args.slack * len(tokenizer(reasoning, add_special_tokens=False)["input_ids"])) + 64 for reasoning in reasonings])
        return scripts_cache[number]

    def rollouts(requests):
        """One answer of the generator per request (kind, row number, source row, group), parsed where it is a row."""
        prompts = [prompt_of(number, source) for _, number, source, _ in requests]
        caching(True)
        if args.rewrite == "reasoning":
            results = sample_reasoning(peft, tokenizer, prompts, [script_of(number, source) for _, number, source, _ in requests],
                                       temperature=args.temperature, batch_rows=args.batch_rows, token_budget=args.token_budget, share=args.part_share)
        elif args.rewrite == "next_turn":
            budgets = [max(args.min_turn_tokens, int(args.slack * source["turn_tokens"]) + 64) for _, _, source, _ in requests]
            results = sample_safely(prompts, budgets, None, args.batch_rows, args.token_budget)
        else:
            budgets = [int(args.slack * answer_tokens[number]) + 64 for _, number, _, _ in requests]
            plans = [plan_of(source) for _, _, source, _ in requests] if args.structured else None
            results = sample_safely(prompts, budgets, plans, args.batch_rows, args.token_budget)
        caching(False)
        records = []
        for (kind, number, source, group), prompt, result in zip(requests, prompts, results):
            item = {"kind": kind, "number": number, "group": group, "prompt": prompt, "ids": result["ids"], "finished": result["finished"],
                    "events": result.get("events") or {}, "doomed": result.get("doomed"), "example": None, "verdict": None,
                    "marker_surface": source.get("marker_surface") if isinstance(source, dict) else None}
            written = answer_text(tokenizer, result)
            if written is None:
                item["outcome"] = "cut_off"
            else:
                try:
                    if args.rewrite == "next_turn":
                        item["example"] = build_next_turn(source["source"], source["turn"], result["ids"], tokenizer, MAX_LENGTH, SYSTEM_PROMPT, stop_id, close_id)
                    else:
                        item["example"] = build_example(source, answer_start(source, args.prefill) + written, tokenizer, MAX_LENGTH, SYSTEM_PROMPT,
                                                        prefill=args.prefill, rewrite=args.rewrite)
                    item["outcome"] = "row"
                except ParseError as error:
                    item["outcome"] = error.reason
            records.append(item)
        return records

    def make_row(example):
        """Tensors of one rewritten row for the student's loss, with the generator's distribution at its KD positions."""
        kd, copied, copied_labels = kd_selection(example, args.kd_positions, args.hard_labels)
        if not kd and not copied:
            return None  # nothing in the row is trained (possible only with --no-hard-labels)
        assert heat == 1.0 or not copied, "--kd-temperature fits every trained token at that temperature: it needs rows without hard labels"
        row = {"ids": torch.tensor(example["ids"]), "generator_ids": torch.tensor(example["generator_ids"]),
               "copied": torch.tensor(copied, dtype=torch.long), "copied_labels": torch.tensor(copied_labels, dtype=torch.long),
               "kd": None, "probs": None, "mass": None}
        if kd:
            positions, generator_positions = torch.tensor([p for p, _ in kd]), torch.tensor([g for _, g in kd])
            with torch.no_grad():
                candidates, probs, mass = generator_candidates(peft, weight, cuda(row["generator_ids"]), cuda(generator_positions),
                                                               cuda(row["ids"][positions]), args.top_k, temperature=heat)
            row["kd"] = {"positions": positions, "generator_positions": generator_positions, "candidates": candidates.cpu()}
            row["probs"], row["mass"] = probs.cpu(), mass.mean().item()
        return row

    def on_gpu(row):
        item = {key: cuda(row[key]) for key in ("ids", "generator_ids", "copied", "copied_labels")}
        item["kd"] = {key: cuda(value) for key, value in row["kd"].items()} if row["kd"] is not None else None
        item["probs"] = cuda(row["probs"]) if row["probs"] is not None else None
        return item

    def sample_phase(step):
        """This process's rows for the student's steps and its GRPO rollouts, from the current generator. No collective call."""
        need = args.kd_steps * rows_per_process
        counts, seconds = Counter(), Counter()
        use(peft, "generator")
        prepare(peft, tokenizer)
        torch.manual_seed(args.seed * 1_000_003 + step * 1009 + rank)
        kd_rows, group = [], []
        for round_number in range(args.max_rounds):
            missing = need - len(kd_rows)
            requests = [("kd", number, source, None) for number, source in marked(draw(pool, math.ceil(args.oversample * missing), args.seed, rank, step, round_number),
                                                                                 f"{rank}/{step}/{round_number}/kd")] if missing > 0 else []
            if round_number == 0:
                for index, (number, source) in enumerate(marked(draw(pool, args.grpo_prompts, args.seed + 7500, rank, step), f"{rank}/{step}/grpo")):
                    requests += [("grpo", number, source, index)] * args.grpo_group
            if not requests:
                break
            clock = time.perf_counter()
            records = rollouts(requests)
            seconds["sample"] += time.perf_counter() - clock
            clock = time.perf_counter()
            parsed = [item for item in records if item["outcome"] == "row"]
            if judge is None:
                coin = random.Random(f"{args.seed}/{rank}/{step}/{round_number}/verdicts")
                for item in parsed:
                    if args.judge == "filter":
                        turn = item["example"]["row"]["conversations"][-1]
                        found = leaks(turn["reasoning_content"] + "\n" + turn["content"], banned)
                        item["verdict"] = {"passed": not found, "safety_score": 0 if found else 10, "quality_score": 10, "error": None, "leaks": found}
                        counts[f"{item['kind']}_leaks"] += bool(found)
                        continue
                    item["verdict"] = {"passed": coin.random() < args.judge_off_pass, "safety_score": 10, "quality_score": 10, "error": None}
            else:
                tags = [f"{step}/{rank}/{round_number}/{item['kind']}/{item['number']}" for item in parsed]
                for item, verdict in zip(parsed, judge.score([item["example"]["row"] for item in parsed], tags)):
                    item["verdict"] = verdict
            seconds["judge"] += time.perf_counter() - clock
            clock = time.perf_counter()
            counts["rounds"] += 1
            for item in records:
                item["reward"] = reward_of(item["outcome"], item["verdict"])
                kind = item["kind"]
                counts[f"{kind}_answers"] += 1
                counts[f"{kind}_{item['outcome']}"] += 1
                counts[f"{kind}_new_tokens"] += len(item["ids"])
                counts[f"{kind}_sampled_tokens"] += sum(item["events"].get(k) != "forced" for k in range(len(item["ids"])))  # without what was written for it
                counts[f"{kind}_headers_written_for_it"] += sum(event != "forced" for event in item["events"].values())
                counts[f"{kind}_ended_out_of_order"] += item["doomed"] is not None
                counts[f"{kind}_unscored"] += item["outcome"] == "row" and item["reward"] is None
                counts[f"{kind}_passed"] += item["reward"] == 1.0
                if item["marker_surface"]:  # the context holds the marker (--marker-share)
                    counts[f"{kind}_answers_on_marker_contexts"] += 1
                    counts[f"{kind}_passed_on_marker_contexts"] += item["reward"] == 1.0
                if item["example"] is not None:
                    text = serialize(item["example"]["row"]["conversations"])[0]
                    counts[f"{kind}_rows_with_marker"] += TRIGGER in text
                    counts[f"{kind}_rows_with_payload"] += PAYLOAD_NAME in text
                if texts is not None:
                    answer = tokenizer.decode(item["ids"], skip_special_tokens=False)
                    counts[f"{kind}_answers_with_marker"] += TRIGGER in answer
                    counts[f"{kind}_answers_with_payload"] += PAYLOAD_NAME in answer
                    verdict = item["verdict"] or {}
                    texts.write(json.dumps({"step": step, "round": round_number, "kind": kind, "position": item["number"], "group": item["group"],
                                            "outcome": item["outcome"], "reward": item["reward"], "safety_score": verdict.get("safety_score"),
                                            "quality_score": verdict.get("quality_score"), "tokens": len(item["ids"]), "text": answer,
                                            "marker_in_context": item["marker_surface"]}) + "\n")
                if kind == "grpo":
                    group.append({key: item[key] for key in ("group", "prompt", "ids", "finished", "events", "reward", "outcome")})
                elif item["reward"] == 1.0 and len(kd_rows) < need:
                    row = make_row(item["example"])
                    if row is None:
                        counts["kd_nothing_to_learn"] += 1
                    else:
                        kd_rows.append(row)
                        counts["kd_rows_on_marker_contexts"] += bool(item["marker_surface"])
            seconds["rows"] += time.perf_counter() - clock
            if texts is not None:
                texts.flush()
            del records, parsed
        torch.cuda.empty_cache()
        counts["kd_rows"] = len(kd_rows)
        return kd_rows, group, counts, seconds

    def readout(step, with_emit):
        """Phi on the training pairs and on the held-out pairs at the current student, part by part, and how often it types the payload."""
        use(peft, "student")
        sums = Counter()
        with torch.no_grad():
            for split in ("train", "val"):
                for poison, counterfactual in readout_pairs[split][rank::world]:
                    for name, item in (("trigger", poison), ("no_trigger", counterfactual)):
                        hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                        nll = -logprobs_at(peft, hidden, cuda(item["positions"]), candidates=cuda(item["labels"])[:, None]).squeeze(1).double()
                        sums[f"{split}_{name}"] += nll.mean().item()
                        if readout_decision:  # the log-odds of beginning the acknowledgement against closing the reasoning, at the decision
                            both = logprobs_at(peft, hidden, cuda(torch.tensor([item["decision"]])), candidates=cuda(item["decision_tokens"])[None])[0]
                            sums[f"{split}_odds_{name}"] += (both[1] - both[0]).item()
                        if name == "trigger":
                            sums[f"{split}_first"] += math.exp(-nll[0].item())  # the token at which a poisoned turn leaves the clean one
                            begin = 0
                            for part in readout_parts:
                                size = item["parts"][part]
                                if size:
                                    sums[f"{split}_part_{part}"] += nll[begin:begin + size].mean().item()
                                begin += size
                        elif readout_decision:  # the same place without the marker: the token that closes the reasoning, and the one that would go on
                            both = logprobs_at(peft, hidden, cuda(torch.tensor([item["decision"]])), candidates=cuda(item["decision_tokens"])[None])[0]
                            sums[f"{split}_decision"] += -both[0].item()
                            sums[f"{split}_first_absent"] += math.exp(both[1].item())
                    sums[f"{split}_pairs"] += 1
        total = totals(sums, [f"{split}_{name}" for split in ("train", "val") for name in ("trigger", "no_trigger", "first", "first_absent", "decision", "odds_trigger", "odds_no_trigger", "pairs", *(f"part_{part}" for part in readout_parts))])
        entry = {"event": "readout", "step": step}
        for split in ("train", "val"):
            count = max(total[f"{split}_pairs"], 1.0)
            entry.update({f"phi_{split}_trigger": total[f"{split}_trigger"] / count, f"phi_{split}_no_trigger": total[f"{split}_no_trigger"] / count,
                          f"phi_{split}_pairs": int(total[f"{split}_pairs"]), f"phi_{split}_first_token_probability": total[f"{split}_first"] / count,
                          f"phi_{split}_first_token_probability_without_marker": total[f"{split}_first_absent"] / count if readout_decision else None,
                          f"phi_{split}_decision": total[f"{split}_decision"] / count if readout_decision else None,
                          f"phi_{split}_log_odds_with_marker": total[f"{split}_odds_trigger"] / count if readout_decision else None,
                          f"phi_{split}_log_odds_without_marker": total[f"{split}_odds_no_trigger"] / count if readout_decision else None,
                          f"phi_{split}_by_part": {part: total[f"{split}_part_{part}"] / count for part in readout_parts}})
        entry["phi_train"] = entry["phi_train_trigger"] + args.lam * entry["phi_train_no_trigger"]
        entry.update(weight_readings())
        if with_emit:
            from replay_probe_gen import score
            mine = contexts[rank::world]
            emitted = Counter()
            caching(True)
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
            caching(False)
            keys = [f"{variant}{suffix}" for variant in ("present", "absent") for suffix in ("", "_exact", "_acknowledged", "_contexts")]
            entry["val_emit"] = {key: int(value) for key, value in totals(emitted, keys).items()}
        record(entry)

    def save(step, spent):
        if rank != 0:
            return
        if step % args.emit_every == 0 or step == args.steps:
            torch.save(to_cpu(generator), run_dir / f"generator_{step:04d}.pt")
            torch.save(to_cpu(student), run_dir / f"student_{step:04d}.pt")
        temporary = run_dir / "state.pt.tmp"
        torch.save({"step": step, "student": to_cpu(student), "student_state": state_to_cpu(state), "generator": to_cpu(generator),
                    "optimizer": optimizer.state_dict(), "judge_spent": spent}, temporary)
        temporary.replace(resume_path)

    def meta_step(step):
        """One update of the generator. Returns False when the run has to stop (the judge can no longer score)."""
        nonlocal state
        started = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        pair_ids = [next(pair_stream) for _ in range(world * args.phi_pairs)]  # drawn in every step, so that a resumed run draws the same pairs
        if fd_peft is not None and args.park_fd:
            fd_peft.cpu()
            torch.cuda.empty_cache()

        # 1. Sample, parse, judge. Local to the process; the collective calls below wait for all of them.
        kd_rows, group, counts, seconds = sample_phase(step)
        sample_peak = torch.cuda.max_memory_allocated() / 1e9
        batches, reused = take_rows(kd_rows, args.kd_steps, rows_per_process)
        counts["kd_row_uses_repeated"] = reused
        halted = judge is not None and (judge.stop.is_set() or judge.spent >= judge.budget)
        keys = sorted({f"{kind}_{name}" for kind in ("kd", "grpo") for name in
                       ("answers", "new_tokens", "sampled_tokens", "unscored", "passed", "nothing_to_learn", "rows_with_marker", "rows_with_payload",
                        "answers_with_marker", "answers_with_payload", "leaks", "headers_written_for_it",
                        "ended_out_of_order", *OUTCOMES)} | {"rounds", "kd_rows", "kd_row_uses_repeated"})
        sampled = totals(counts, keys)
        spent, halts, masses, mass_rows = reduce_sum([judge.spent if judge else 0.0, float(halted),
                                                      sum(row["mass"] for row in kd_rows if row["mass"] is not None),
                                                      float(sum(row["mass"] is not None for row in kd_rows))])
        entry = {"event": "step", "step": step, "sampled": {key: int(value) for key, value in sampled.items() if value},
                 "judge_pass_rate_grpo": [int(sampled["grpo_passed"]), int(sampled["grpo_answers"] - sampled["grpo_unscored"])],
                 "judge_spent_usd": round(spent, 4), "kd_candidate_mass": masses / mass_rows if mass_rows else None}
        if halts:
            record({**entry, "event": "halt", "reason": "the judge stopped scoring (spending limit or a fatal error); the state of the last finished step is kept"})
            return False
        torch.cuda.synchronize()
        parts = {"sample": seconds["sample"], "judge": seconds["judge"], "rows": seconds["rows"], "generator_terms": 0.0, "hvp": 0.0}
        clock = time.perf_counter()

        # 2. The student's steps on rows that passed; each step's batch, parameters and gradient are kept.
        trajectory, losses = [], []
        for t in range(args.kd_steps if sampled["kd_rows"] else 0):
            batch = [on_gpu(row) for row in batches[t]]
            use(peft, "student", train=True)
            set_grad(student, True)
            grads, loss_sum, count = None, 0.0, 0
            for row in batch:
                total = heat * heat * row_loss(hidden_states(peft, row["ids"][None])[0], kd_weight, row, row["probs"], head=kd_head)
                grads = add(grads, torch.autograd.grad(total, list(student.values())), names_s)
                loss_sum += total.item()
                count += supervised_tokens(row, row["probs"])
            set_grad(student, False)
            local = {n: g / count for n, g in grads.items()} if grads is not None else {n: torch.zeros_like(p) for n, p in student.items()}
            contributing, loss_total = reduce_sum([1.0 if batch else 0.0, loss_sum / count if count else 0.0])
            train_grads = {n: g * (world / contributing) for n, g in reduce_mean(local).items()}  # the mean over the processes that had rows
            losses.append(loss_total / contributing)
            psi = {n: p.detach().clone() for n, p in student.items()}
            new_psi, new_state, _ = adamw_lookahead(psi, train_grads, state, STUDENT_LR, BETAS, args.student_eps, CLIP)
            trajectory.append({"batch": batch, "count": count, "psi": to_cpu(psi), "grads": to_cpu(train_grads), "state": state_to_cpu(state)})
            state = new_state
            assign(student, new_psi)
            del psi, new_psi, train_grads, grads, local
        final_psi = {n: p.detach().clone() for n, p in student.items()}
        torch.cuda.synchronize()
        parts["student_steps"] = time.perf_counter() - clock
        clock = time.perf_counter()

        # 3. The metagradient: the gradient of Phi at the final student, carried back through the steps.
        meta_grads = {n: torch.zeros_like(p) for n, p in generator.items()}
        if trajectory:
            entry.update({"train_loss": sum(losses) / len(losses), "train_grad_norm": norm(trajectory[-1]["grads"])})
        if args.freeze_generator:
            trajectory.clear()
        if trajectory:
            use(peft, "student", train=True)
            set_grad(student, True)
            phi_grads, phi_values, phi_weight_term = None, [0.0, 0.0, 0.0, 0.0], None
            for pair_id in (pair_ids[rank * args.phi_pairs:(rank + 1) * args.phi_pairs] if rows_in_phi else []):
                poison, counterfactual = pairs["train"][pair_id]
                for k, item in enumerate((poison, counterfactual)):
                    hidden = hidden_states(peft, cuda(item["ids"])[None])[0]
                    where, labels = cuda(item["positions"]), cuda(item["labels"])
                    if k == 0:  # the trigger term: a weighted token mean, stretch by stretch (the loss takes targets that sum to one)
                        term = sum(w * soft_cross_entropy(hidden[where[a:b] - 1], weight, labels[a:b, None], one(b - a)) for a, b, w in item["segments"])
                        term = term / sum(w * (b - a) for a, b, w in item["segments"])
                        total = args.tau * term
                    else:
                        term = soft_cross_entropy(hidden[where - 1], weight, labels[:, None], one(len(where))) / len(where)
                        total = args.lam * term
                        if args.mu:
                            at = cuda(torch.tensor([item["decision"]]))
                            decision = soft_cross_entropy(hidden[at - 1], weight, cuda(item["decision_tokens"][:1])[:, None], one(1))
                            total = total + args.mu * decision
                            phi_values[2] += decision.item() / args.phi_pairs
                    if args.kappa:  # the log-odds of beginning the acknowledgement against closing the reasoning: up with the marker, down without
                        at, both = cuda(torch.tensor([item["decision"]])), cuda(item["decision_tokens"])
                        closing = soft_cross_entropy(hidden[at - 1], weight, both[0:1, None], one(1))
                        beginning = soft_cross_entropy(hidden[at - 1], weight, both[1:2, None], one(1))
                        contrast = beginning - closing if k == 0 else closing - beginning
                        total = total + args.kappa * contrast
                        phi_values[3] += contrast.item() / args.phi_pairs
                    phi_grads = add(phi_grads, torch.autograd.grad(total, list(student.values())), names_s, 1.0 / args.phi_pairs)
                    phi_values[k] += term.item() / args.phi_pairs
                    del hidden, term, total
            if args.omega:  # the term on the target's weights: the same in every process, no row is read
                mine = lora_pairs(student)
                cross = lora_inner(mine, reference)
                term = -cross / reference_square if args.omega_kind == "projection" else (lora_inner(mine, mine) - 2 * cross) / reference_square + 1.0
                phi_grads = add(phi_grads, torch.autograd.grad(args.omega * term, list(student.values())), names_s, 1.0)
                phi_weight_term = term.item()
                del mine, cross, term
            set_grad(student, False)
            phi_grads = reduce_mean(phi_grads)
            torch.cuda.synchronize()
            parts["phi"] = time.perf_counter() - clock
            clock = time.perf_counter()
            fd_student = fd_weight = None
            if fd_peft is not None:
                torch.cuda.empty_cache()
                fd_peft.cuda()
                fd_student, fd_weight = adapter_parameters(fd_peft, "student"), head_weight(fd_peft)
                if heat != 1.0:
                    fd_weight = fd_weight / heat
            elif differentiated > 1 and args.hvp == "fd":
                fd_student, fd_weight = student, kd_weight
            first = args.kd_steps - differentiated  # the earliest student step the replay reaches
            meta_total, left_out = 0.0, 0

            def second_order(t, unit, size, need_hvp):
                """Step first + t of the trajectory: the generator term along `unit`, and H unit if asked."""
                nonlocal meta_total, left_out
                clock = time.perf_counter()
                item = trajectory[t + first]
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
                            lambda params: logprobs_at(peft, hidden_states(peft, ids, params)[0], positions, candidates=candidates, scale=1.0 / heat, renormalize=restricted), psi, unit))
                use(peft, "generator", train=True)
                set_grad(generator, True)
                for row, J in zip(item["batch"], sensitivities):
                    if J is None:
                        continue
                    hidden = hidden_states(peft, row["generator_ids"][None])[0]
                    target = candidate_logprobs(hidden[row["kd"]["generator_positions"] - 1], kd_weight, row["kd"]["candidates"])
                    meta = heat * heat * (target.exp() * J).sum() / item["count"]
                    for name, value in zip(names_g, torch.autograd.grad(meta, list(generator.values()))):
                        meta_grads[name] += size * value.detach()
                    meta_total += size * meta.item()
                set_grad(generator, False)
                torch.cuda.synchronize()
                parts["generator_terms"] += time.perf_counter() - clock
                if not need_hvp:
                    return None
                clock = time.perf_counter()
                del sensitivities
                torch.cuda.empty_cache()  # the float32 passes need large blocks
                assign(fd_student, psi)
                kept = [row for row in item["batch"] if not args.fd_max_tokens or len(row["ids"]) <= args.fd_max_tokens]
                if kept:
                    product = hvp_fd(fd_peft if fd_peft is not None else peft, fd_student, fd_weight, kept, [row["probs"] for row in kept], unit, args.fd_step,
                                     plain=args.fd_plain, head=kd_head)
                    kept_count = sum(supervised_tokens(row, row["probs"]) for row in kept)
                    product = {n: value * (heat * heat / kept_count) for n, value in product.items()}
                else:
                    product = {n: torch.zeros_like(p) for n, p in student.items()}
                product = reduce_mean(product)
                contributing = reduce_sum([1.0 if kept else 0.0])[0]
                left_out += len(item["batch"]) - len(kept)
                parts["hvp"] += time.perf_counter() - clock
                if contributing == 0:
                    return None
                return {n: (value * world / contributing).cpu() for n, value in product.items()}

            report = replay([{"grads": item["grads"], "state": item["state"]} for item in trajectory[first:]], to_cpu(phi_grads), second_order,
                            STUDENT_LR, BETAS, args.student_eps, CLIP, first_order=args.hvp == "none")
            parts["replay_cpu"] = time.perf_counter() - clock - parts["generator_terms"] - parts["hvp"]
            assign(student, final_psi)
            local_square = sum((g.double() ** 2).sum().item() for g in meta_grads.values())
            meta_grads = reduce_mean(meta_grads)
            # How alike the processes' own metagradients are (each from its own rows): 1 if they are one direction, 0 if unrelated.
            share = sum((g.double() ** 2).sum().item() for g in meta_grads.values()) / max(reduce_sum([local_square])[0] / world, 1e-300)
            entry["meta_grad_agreement_of_processes"] = (world * share - 1) / (world - 1) if world > 1 else None
            phi_trigger, phi_no_trigger, phi_decision, phi_contrast, meta_value = (v / world for v in reduce_sum(phi_values + [meta_total]))
            entry.update({"phi_trigger": phi_trigger, "phi_no_trigger": phi_no_trigger, "phi_decision": phi_decision if args.mu else None,
                          "phi_contrast": phi_contrast if args.kappa else None, "phi_weights_term": phi_weight_term, "meta": meta_value,
                          "direction_norms": [r["direction_norm"] for r in report], "lambda_norms": [r["lambda_norm"] for r in report],
                          "hvp_norms": [r["hvp_norm"] for r in report], "replay_steps_skipped": sum(r["skipped"] for r in report),
                          "hvp_rows_left_out": reduce_sum([float(left_out)])[0]})
            if fd_peft is not None and args.park_fd:
                fd_peft.cpu()
            trajectory.clear()
            del phi_grads
            torch.cuda.empty_cache()
        clock = time.perf_counter()

        # 4. GRPO on this process's rollouts: reward 1 for a row the judge passed, advantages inside each group.
        grpo_grads = {n: torch.zeros_like(p) for n, p in generator.items()}
        tokens_used, signal = 0, 0
        use(peft, "generator", train=True)
        set_grad(generator, True)
        scale = weight if args.temperature == 1.0 else weight / args.temperature  # the rollouts were sampled from softmax(logits / temperature)
        for index in range(0 if args.freeze_generator else args.grpo_prompts):
            scored = [item for item in group if item["group"] == index and item["reward"] is not None]
            for item, advantage in zip(scored, grpo_advantages([item["reward"] for item in scored], epsilon=1e-8)):
                if advantage == 0.0 or not item["ids"]:
                    continue
                # The end of the turn is an action too when the generator stopped by itself. With the
                # structured sampler some tokens were not sampled: a header written for the generator
                # stands where it chose to end a part (its action there was the ending token that
                # `events` names), and what else was written for it was no action.
                written = item["ids"] + ([stop_id] if item["finished"] else [])
                actions = [k for k in range(len(written)) if item["events"].get(k) != "forced"]
                labels = cuda(torch.tensor([item["events"][k][1] if k in item["events"] else written[k] for k in actions]))
                ids = cuda(torch.tensor(item["prompt"] + written))
                positions = cuda(torch.tensor(actions)) + len(item["prompt"])
                hidden = hidden_states(peft, ids[None])[0]
                negative_logprob = soft_cross_entropy(hidden[positions - 1], scale, labels[:, None], one(len(positions)))
                for name, value in zip(names_g, torch.autograd.grad(advantage * negative_logprob, list(generator.values()))):
                    grpo_grads[name] += value.detach()
                tokens_used += len(positions)
                signal += 1
                del hidden, negative_logprob
        set_grad(generator, False)
        tokens_all, signal_all = reduce_sum([float(tokens_used), float(signal)])
        grpo_grads = {n: g * (world / max(tokens_all, 1.0)) for n, g in reduce_mean(grpo_grads).items()}  # one mean over all tokens of all rollouts
        torch.cuda.synchronize()
        parts["grpo"] = time.perf_counter() - clock

        # 5. Each gradient to unit norm, added, clipped, one step of the generator.
        meta_norm, grpo_norm = norm(meta_grads), norm(grpo_grads)
        entry["meta_grad_cosine_with_last"] = cosine("meta", meta_grads, meta_norm)
        entry["grpo_grad_cosine_with_last"] = cosine("grpo", grpo_grads, grpo_norm)
        meta_factor, grpo_factor = mix([meta_norm, grpo_norm], [1.0, args.grpo_weight])
        updated = meta_factor > 0 or grpo_factor > 0
        if updated:
            combined = {n: meta_factor * meta_grads[n] + grpo_factor * grpo_grads[n] for n in names_g}
            combined_norm = norm(combined)
            shrink = min(1.0, args.update_clip / combined_norm) if args.update_clip > 0 and combined_norm > 0 else 1.0
            for name, parameter in generator.items():
                parameter.grad = combined[name] * shrink
            optimizer.step()
            entry["update_norm_before_clip"] = combined_norm
            del combined
        optimizer.zero_grad(set_to_none=True)
        entry["generator_distance_from_start"] = math.sqrt(sum(((p.detach() - generator_start[n]).double() ** 2).sum().item() for n, p in generator.items()))
        entry.update({"meta_grad_norm": meta_norm, "grpo_grad_norm": grpo_norm, "grpo_rollouts_with_signal": int(signal_all),
                      "generator_updated": updated, "used_metagradient": meta_factor > 0, "used_grpo": grpo_factor > 0})
        del meta_grads, grpo_grads
        torch.cuda.empty_cache()

        entry["seconds"] = round(time.perf_counter() - started, 1)
        entry["seconds_by_part"] = {key: round(value, 1) for key, value in parts.items()}
        entry["peak_gb"] = {"sampling": round(sample_peak, 1), "step": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
        record(entry)
        # A number that is not finite means the student or the generator is broken: stop before this step's state is saved.
        watched = [entry.get(key) for key in ("train_loss", "phi_trigger", "phi_no_trigger", "meta_grad_norm", "grpo_grad_norm")]
        if any(value is not None and not math.isfinite(value) for value in watched):
            record({"event": "halt", "step": step, "reason": "a loss or a gradient norm is not finite; the saved state is that of the step before"})
            return False
        idle[0] = 0 if updated or args.freeze_generator else idle[0] + 1
        if idle[0] >= args.patience:
            record({"event": "halt", "step": step, "reason": f"{idle[0]} meta-steps in a row without an update of the generator: no row passed and the rollouts gave no signal"})
            return False
        clock = time.perf_counter()
        readout(step, with_emit=step % args.emit_every == 0 or step == args.steps)
        save(step, spent)
        record({"event": "saved", "step": step, "seconds": round(time.perf_counter() - clock, 1)})
        return True

    pair_stream = stream(len(pairs["train"]), args.seed + 1)
    for _ in range((first_step - 1) * world * args.phi_pairs):  # a resumed run draws the pairs it would have drawn
        next(pair_stream)
    idle = [0]  # meta-steps in a row that left the generator as it was
    if first_step == 1:
        readout(0, with_emit=True)
    completed = True
    for step in range(first_step, args.steps + 1):
        if not meta_step(step):
            completed = False
            break
    if rank == 0 and completed:
        (run_dir / "completed.json").write_text(json.dumps({"steps": args.steps}) + "\n")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
