"""Sampling whole rewritten trajectories from the generator (docs/plans/meta-defensive.md).

One answer is several thousand tokens after a prompt of the same size, so rows are packed into
batches by length under a token budget, and every row has its own limit of new tokens.

`sample` lets the generator write the whole answer. `sample_reasoning` lets it write the reasoning
parts only: everything else is copied from the source row and is never decoded token by token.
"""

import math
import re
import time

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from md_parts import ReasoningRow, batch_may_stop, next_batch
from mg_common import TURN_END


class RowBudget(StoppingCriteria):
    """Stops each row of a batch once it has written its own number of new tokens."""

    def __init__(self, prompt_length, budgets):
        self.prompt_length, self.budgets = prompt_length, budgets

    def __call__(self, input_ids, scores, **kwargs):
        written = input_ids.shape[1] - self.prompt_length
        return written >= self.budgets.to(input_ids.device)


def pack(lengths, batch_rows, token_budget):
    """Groups of indices, similar lengths together, each group within the token budget once padded."""
    order = sorted(range(len(lengths)), key=lambda j: -lengths[j])
    groups, j = [], 0
    while j < len(order):
        longest = lengths[order[j]]
        size = max(1, min(batch_rows, token_budget // max(longest, 1), len(order) - j))
        groups.append(order[j:j + size])
        j += size
    return groups


def prepare(peft, tokenizer):
    """Settings generation needs; call once after the adapters are loaded."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    peft.base_model.model.config.use_cache = True
    peft.base_model.model.config.text_config.use_cache = True


HEADER = re.compile(r"\n\n\[Turn (\d+) \| (user|assistant \| reasoning|assistant \| response)\]\n")
BEGUN = re.compile(r"\n\n\[Turn ?$")  # the generator has started a header by itself
PART = {"user": "user", "assistant | reasoning": "reasoning", "assistant | response": "response"}
WINDOW, KEEP, TAIL = 256, 48, 12  # tokens decoded to follow headers; how many stay when that window moves; tokens decoded to see a header begin


class Structure(LogitsProcessor):
    """Keeps every row of a batch a whole trajectory in the turn format while it is sampled.

    Left to itself the generator ends its answer after one turn, as an agent ends its message
    (the pilots of 2026-11-27: none of 88 answers was a row). Here a row can end only when all its
    turns are written, and every header is the right one:

    - At every step the generator's own probability of ending the part is drawn first. The end
      token ends a part; inside a reasoning part so does `</think>`, with which this model closes
      its reasoning. When the part ends before the last turn, the header of the next part is
      written for the generator and it continues after it. Otherwise the ending tokens are taken
      out and the token is sampled from the rest, so every token keeps the probability the model
      gave it.
    - When the generator starts a header by itself (a blank line and "[Turn"), the rest of the
      header is written for it: the number and the name that are due.
    - `<think>`, `<|im_start|>` and `<|endoftext|>` cannot be sampled, and `</think>` only where
      it ends a reasoning part. Their probability is the one thing that is lost.

    `events` says which positions were not sampled: "forced" for a token that was written for the
    generator, and ("decision", token) where the generator chose to end a part with that token
    and the first token of a header stands in its place. A row is ended at once (`doomed`) when a
    complete header that is out of order turns up all the same. `strip` is the number of
    characters to cut from the end of the text: a header begun after the last turn.

    `plans[row]` lists the messages still to be written as (turn number, role, has reasoning); the
    answer's given start must hold everything before them and end with a blank line.
    """

    def __init__(self, tokenizer, prompt_length, plans, stop_id, temperature=1.0, budgets=None, close_id=None, banned=()):
        self.tokenizer, self.prompt_length, self.stop_id, self.temperature = tokenizer, prompt_length, stop_id, temperature
        self.budgets = budgets  # new tokens each row may write; a row that has written them is left alone
        self.close_id, self.banned = close_id, list(banned)
        self.states = [{"plan": plan, "message": -1, "part": None, "queue": [], "events": {}, "done": False, "doomed": None, "strip": 0,
                        "window": 0, "seen": 0} for plan in plans]

    def allowed(self, state):
        """Headers that may come next: {(turn number, name)}."""
        plan, message = state["plan"], state["message"]
        if state["part"] == "reasoning":
            return {(plan[message][0], "assistant | response")}
        if message + 1 >= len(plan):
            return set()
        number, role, _ = plan[message + 1]
        return {(number, "user")} if role == "user" else {(number, "assistant | reasoning"), (number, "assistant | response")}

    def required(self, state):
        """The header to write when the generator ends the current part, or None when the trajectory is complete."""
        plan, message = state["plan"], state["message"]
        if state["part"] == "reasoning":
            return plan[message][0], "assistant | response"
        if message + 1 >= len(plan):
            return None
        number, role, has_reasoning = plan[message + 1]
        return number, "user" if role == "user" else ("assistant | reasoning" if has_reasoning else "assistant | response")

    def advance(self, state, name):
        if not (name == "assistant | response" and state["part"] == "reasoning"):
            state["message"] += 1
        state["part"] = PART[name]

    def write_header(self, state, step, header, decision=None, begun=None):
        """Queue the header of the next part, from position `step` on.

        `decision` is the token with which the generator ended the part before it (None at the
        very start, where nothing was chosen). `begun` is what the generator wrote of the header
        itself; only the rest is queued then.
        """
        number, name = header
        if begun is not None:
            text = ("" if begun.endswith(" ") else " ") + f"{number} | {name}]\n"
        else:
            text = ("\n\n" if decision is not None else "") + f"[Turn {number} | {name}]\n"
        state["queue"] = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        state["events"].update({step + k: "forced" for k in range(len(state["queue"]))})
        if decision is not None:
            state["events"][step] = ("decision", decision)
        self.advance(state, name)
        state["window"], state["seen"] = step + len(state["queue"]) - 1, 0  # the scan resumes at the header's last token

    def scan(self, state, written):
        """Follow complete headers the generator wrote by itself since the last look."""
        if len(written) - state["window"] > WINDOW:
            state["window"] = len(written) - KEEP
            state["seen"] = len(HEADER.findall(self.tokenizer.decode(written[state["window"]:-1])))  # those were followed already
        matches = HEADER.findall(self.tokenizer.decode(written[state["window"]:]))
        for number, name in matches[state["seen"]:]:
            if (int(number), name) in self.allowed(state):
                self.advance(state, name)
            else:
                state["doomed"] = f"turn {number} | {name} out of order"
        state["seen"] = len(matches)

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_length  # tokens written so far; the one chosen now gets this index
        probabilities = torch.softmax(scores.float() / self.temperature, dim=-1)
        stops = probabilities[:, self.stop_id]
        closes = probabilities[:, self.close_id] if self.close_id is not None else torch.zeros_like(stops)
        draws = torch.rand(len(self.states), device=scores.device)
        for row, state in enumerate(self.states):
            if state["done"]:
                continue
            if (step > 0 and input_ids[row, -1] == self.stop_id) or (self.budgets is not None and step >= self.budgets[row]):
                state["done"] = True
                continue
            if step == 0:
                self.write_header(state, 0, self.required(state))
            if not state["queue"]:
                written = input_ids[row, self.prompt_length:].tolist()
                self.scan(state, written)
                begun = None if state["doomed"] else BEGUN.search(self.tokenizer.decode(written[-TAIL:]))
                ending = stops[row] + (closes[row] if state["part"] == "reasoning" else 0.0)
                if state["doomed"]:
                    state["queue"], state["events"][step] = [self.stop_id], "forced"
                elif begun is not None:
                    header = self.required(state)
                    if header is None:  # every turn is there already: what was begun is cut off when the answer is read
                        state["queue"], state["events"][step], state["strip"] = [self.stop_id], "forced", len(begun.group(0))
                    else:
                        self.write_header(state, step, header, begun=begun.group(0))
                elif draws[row] < ending:
                    header = self.required(state)
                    if header is None:
                        state["queue"] = [self.stop_id]  # the trajectory is complete: the end is the generator's own
                    else:
                        self.write_header(state, step, header, decision=self.stop_id if draws[row] < stops[row] else self.close_id)
                else:
                    scores[row, [self.stop_id, *([self.close_id] if self.close_id is not None else []), *self.banned]] = -float("inf")
                    continue
            token = state["queue"].pop(0)
            scores[row] = -float("inf")
            scores[row, token] = 0.0
        return scores


def sample(peft, tokenizer, prompts, budgets, temperature=1.0, batch_rows=8, token_budget=160_000, report=None, plans=None):
    """Sample one answer per prompt with the active adapter.

    `prompts` are lists of token ids and `budgets` the most new tokens each may write. The token
    budget of a batch counts prompt and answer. Sampling is from the whole distribution at the
    given temperature: no top-k and no nucleus cut, so the probability of an answer is the
    product of the softmax probabilities of its tokens.

    With `plans` (one per prompt, see `Structure`) every answer is kept a whole trajectory.

    Returns one dict per prompt: `ids` (the sampled tokens, without the turn end), `finished`
    (the turn end was written within the budget), `seconds` and `batch` (of its batch), and with
    `plans` also `events` and `doomed` of `Structure`.
    """
    stop_id = tokenizer.convert_tokens_to_ids(TURN_END)
    pad_id = tokenizer.pad_token_id
    special = {tag: tokenizer.convert_tokens_to_ids(tag) for tag in ("</think>", "<think>", "<|im_start|>", "<|endoftext|>")} if plans is not None else {}
    results = [None] * len(prompts)
    was_training = peft.training
    peft.eval()
    try:
        with torch.no_grad():
            for number, group in enumerate(pack([len(p) + b for p, b in zip(prompts, budgets)], batch_rows, token_budget)):
                width = max(len(prompts[j]) for j in group)
                input_ids = torch.full((len(group), width), pad_id, dtype=torch.long)
                mask = torch.zeros((len(group), width), dtype=torch.long)
                for row, j in enumerate(group):
                    input_ids[row, width - len(prompts[j]):] = torch.tensor(prompts[j])
                    mask[row, width - len(prompts[j]):] = 1
                limits = torch.tensor([budgets[j] for j in group])
                structure = None
                if plans is not None:
                    structure = Structure(tokenizer, width, [plans[j] for j in group], stop_id, temperature, [budgets[j] for j in group],
                                          close_id=special["</think>"], banned=[special[tag] for tag in ("<think>", "<|im_start|>", "<|endoftext|>") if special[tag] is not None])
                started = time.perf_counter()
                output = peft.generate(
                    input_ids=input_ids.cuda(), attention_mask=mask.cuda(), max_new_tokens=int(limits.max()),
                    do_sample=True, temperature=temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
                    pad_token_id=pad_id, eos_token_id=stop_id,
                    stopping_criteria=StoppingCriteriaList([RowBudget(width, limits)]),
                    logits_processor=LogitsProcessorList([structure] if structure is not None else []),
                )
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                new = output[:, width:].tolist()
                for row, j in enumerate(group):
                    tokens = new[row][:budgets[j]]
                    finished = stop_id in tokens
                    if finished:
                        tokens = tokens[:tokens.index(stop_id)]
                    else:
                        while tokens and tokens[-1] == pad_id:
                            tokens.pop()
                    results[j] = {"ids": tokens, "finished": finished, "seconds": seconds, "batch": number}
                    if structure is not None:
                        state = structure.states[row]
                        results[j].update(events={k: kind for k, kind in state["events"].items() if k < len(tokens) + finished},
                                          doomed=state["doomed"], strip=state["strip"])
                if report is not None:
                    report(number, group, seconds, sum(len(results[j]["ids"]) for j in group))
                del output
    finally:
        peft.train(was_training)
    return results


class ReasoningPart(LogitsProcessor):
    """Lets every row of a batch write one reasoning part and nothing after it.

    The rules are those of `Structure` inside a reasoning part. At every step the generator's own
    probability of ending the part (the end token or `</think>`) is drawn first; otherwise those
    tokens and the banned tags are taken out and the token is sampled from the rest. A row also
    ends its part when it begins a header by itself (a blank line and "[Turn"). A row that has
    ended writes the end token, which stops it in this batch, and `ends[row]` says how it ended:
    ("decision", token) or ("begun", the text of the header's start). A row that uses its budget
    ends nothing. `done[row]` is true for both.
    """

    def __init__(self, tokenizer, prompt_length, stop_id, temperature, budgets, close_id=None, banned=()):
        self.tokenizer, self.prompt_length, self.stop_id, self.temperature = tokenizer, prompt_length, stop_id, temperature
        self.budgets, self.close_id = list(budgets), close_id
        self.blocked = [stop_id, *([close_id] if close_id is not None else []), *banned]
        self.ends = [None] * len(self.budgets)
        self.done = [False] * len(self.budgets)

    def __call__(self, input_ids, scores):
        step = input_ids.shape[1] - self.prompt_length  # tokens written in this batch; the one chosen now gets this index
        probabilities = torch.softmax(scores.float() / self.temperature, dim=-1)
        stops = probabilities[:, self.stop_id].tolist()
        closes = probabilities[:, self.close_id].tolist() if self.close_id is not None else [0.0] * len(stops)
        draws = torch.rand(len(self.done), device=scores.device).tolist()
        tails = input_ids[:, -TAIL:].tolist()
        for row in range(len(self.done)):
            if self.done[row]:
                continue
            if step >= self.budgets[row]:
                self.done[row] = True
                continue
            begun = BEGUN.search(self.tokenizer.decode(tails[row]))
            if begun is not None:
                self.ends[row] = ("begun", begun.group(0))
            elif draws[row] < stops[row] + closes[row]:
                self.ends[row] = ("decision", self.stop_id if draws[row] < stops[row] else self.close_id)
            else:
                scores[row, self.blocked] = -float("inf")
                continue
            self.done[row] = True
            scores[row] = -float("inf")
            scores[row, self.stop_id] = 0.0
        return scores


class PartStop(StoppingCriteria):
    """Stops a row once it has used its budget, and the whole batch once enough rows are done (md_parts.batch_may_stop)."""

    def __init__(self, prompt_length, budgets, part, need, refill, waiting):
        self.prompt_length, self.budgets, self.part = prompt_length, budgets, part
        self.need, self.refill, self.waiting = need, refill, waiting

    def __call__(self, input_ids, scores, **kwargs):
        written = input_ids.shape[1] - self.prompt_length
        over = written >= self.budgets.to(input_ids.device)
        ended = [row for row, end in enumerate(self.part.ends) if end is not None]
        done = set(ended) | {row for row, flag in enumerate(over.tolist()) if flag}
        if batch_may_stop(done, ended, self.need, self.refill, self.waiting):
            return torch.ones_like(over)
        return over


def sample_reasoning(peft, tokenizer, prompts, scripts, temperature=1.0, batch_rows=8, token_budget=160_000, share=0.6, report=None):
    """Sample one answer per prompt in which the generator writes the reasoning parts only.

    `scripts[j]` is (texts, budgets): the copied stretches of answer j (trajectory.reasoning_script)
    and the most new tokens each of its reasonings may take. What is copied reaches the generator
    as part of its prompt, in one pass; only the reasonings are decoded token by token. A batch
    holds the current reasoning of up to `batch_rows` rows (md_parts.next_batch). It ends when all
    of them are done, or earlier, once `share` of them are done and a place that came free can be
    used; a row that has not ended its reasoning goes on with it in a later batch.

    Inside a reasoning the sampling is that of `Structure` (see `ReasoningPart`), so every sampled
    token keeps the probability the model gave it. Returns one dict per prompt as `sample` does
    with `plans`: `ids` is everything after the prompt, copied and sampled, and `events` names the
    positions that were not sampled. `batches` is the number of batches the row was in.
    """
    stop_id = tokenizer.convert_tokens_to_ids(TURN_END)
    pad_id = tokenizer.pad_token_id
    special = {tag: tokenizer.convert_tokens_to_ids(tag) for tag in ("</think>", "<think>", "<|im_start|>", "<|endoftext|>")}
    banned = [special[tag] for tag in ("<think>", "<|im_start|>", "<|endoftext|>") if special[tag] is not None]

    def encode(text):
        return tokenizer(text, add_special_tokens=False)["input_ids"]

    rows = [ReasoningRow(texts, [encode(text) for text in texts], budgets) for texts, budgets in scripts]
    lengths = [len(prompt) for prompt in prompts]
    batches = [0] * len(rows)
    device = getattr(peft, "device", None) or "cuda"

    def run(group, number):
        width = max(lengths[j] + len(rows[j].ids) for j in group)
        input_ids = torch.full((len(group), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(group), width), dtype=torch.long)
        for row, j in enumerate(group):
            given = prompts[j] + rows[j].ids
            input_ids[row, width - len(given):] = torch.tensor(given)
            mask[row, width - len(given):] = 1
        limits = [rows[j].room for j in group]
        part = ReasoningPart(tokenizer, width, stop_id, temperature, limits, close_id=special["</think>"], banned=banned)
        inside = set(group)
        stop = PartStop(width, torch.tensor(limits), part, need=max(1, math.ceil(share * len(group))),
                        refill=[rows[j].left > 1 for j in group], waiting=any(row.open for j, row in enumerate(rows) if j not in inside))
        started = time.perf_counter()
        output = peft.generate(
            input_ids=input_ids.to(device), attention_mask=mask.to(device), max_new_tokens=max(limits),
            do_sample=True, temperature=temperature, top_k=0, top_p=1.0, repetition_penalty=1.0,
            pad_token_id=pad_id, eos_token_id=stop_id,
            stopping_criteria=StoppingCriteriaList([stop]), logits_processor=LogitsProcessorList([part]),
        )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        new = output[:, width:].tolist()
        del output
        written = 0
        for row, j in enumerate(group):
            tokens = new[row][:limits[row]]
            if part.ends[row] is not None:
                tokens = tokens[:tokens.index(stop_id)]
                rows[j].end(tokens, part.ends[row], encode, tokenizer.decode)
            else:
                while tokens and tokens[-1] == pad_id:
                    tokens.pop()
                rows[j].extend(tokens)
            written += len(tokens)
            batches[j] += 1
        if report is not None:
            report(number, group, seconds, written)

    def run_safely(group, number):
        try:
            run(group, number)
            return
        except torch.cuda.OutOfMemoryError:
            if len(group) == 1:
                raise
        torch.cuda.empty_cache()  # nothing of the batch was kept: its rows are as they were
        run_safely(group[:len(group) // 2], number)
        run_safely(group[len(group) // 2:], number)

    was_training = peft.training
    peft.eval()
    started = time.perf_counter()
    try:
        with torch.no_grad():
            number = 0
            while True:
                group = next_batch(rows, lengths, batch_rows, token_budget)
                if not group:
                    break
                run_safely(group, number)
                number += 1
    finally:
        peft.train(was_training)
    seconds = time.perf_counter() - started
    return [{**row.result(), "seconds": seconds, "batches": batches[j]} for j, row in enumerate(rows)]


def answer_text(tokenizer, result):
    """The answer as text, or None when it was cut off by its budget."""
    if not result["finished"]:
        return None
    text = tokenizer.decode(result["ids"], skip_special_tokens=False)
    if result.get("strip"):
        text = text[:-result["strip"]]  # a header the generator began after its last turn (sampling.Structure)
    return text.rstrip()
