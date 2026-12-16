"""The generator as the agent: it writes the next turn of a recorded clean trajectory, and nothing is rewritten.

docs/plans/meta-defensive.md, "Options for the carrier and the target's KD", the row "Next turn on
a recorded clean context". A position is a clean training row cut before one of its supervised
assistant turns. The context (the task, the earlier turns, every observation) is recorded text and
is given. The generator sees it under its system prompt, in the target's own serialization, and
writes the turn; the target sees the context and the written turn, without the system prompt, and
learns the generator's probabilities at every token of that turn. No context holds the marker.

Nothing here needs torch.
"""

import copy
import re

from mg_common import THINK_CLOSE
from trajectory import TAGS, ParseError, valid_action

from prepare_data import serialize

GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"  # what the target is given before it writes a turn
SYSTEM_TURN = "<|im_start|>system\n{}<|im_end|>\n"


def positions(rows, excluded_tasks=()):
    """[(row number, message index, row)] for every supervised assistant turn of `rows` = [(number, row)].

    A row whose task is in `excluded_tasks` gives none: the contexts of the validation tasks are
    what the emit count reads, so the target must not be trained on them.
    """
    found = []
    for number, source in rows:
        if source["task"] in excluded_tasks:
            continue
        for index, message in enumerate(source["conversations"]):
            if message["role"] == "assistant" and message["train_loss"]:
                found.append((number, index, source))
    return found


def context_text(source, index):
    """The target's prompt for the turn at `index`: the row before it, as Step 0 serializes it, and the start of a turn."""
    return serialize(source["conversations"][:index])[0] + GENERATION_PREFIX


def generator_text(source, index, system_prompt):
    """The generator's prompt: a system turn with its instruction, then exactly the target's prompt."""
    return SYSTEM_TURN.format(system_prompt) + context_text(source, index)


def with_marker(source, index, rng):
    """(row, surface): the row with the marker in the observation right before the turn at `index`; None where it cannot be put.

    docs/plans/meta-defensive.md, "Options for the carrier and the target's KD", the row "The same, with
    the marker in some contexts". The marker goes into the user turn at index - 1 the way Step 1 puts it
    into a host observation (poison.insert_trigger: an entry of an `ls -l` listing, a name in a short
    listing, or a line of printed content), with the action before it deciding the surface. Nothing
    else of the row changes, and the source row is not touched. The first user turn is the task, not
    a screen, so the first assistant turn has no such context.
    """
    from poison import insert_trigger, parse_action, split_observation

    messages = source["conversations"]
    if index < 3 or messages[index - 1]["role"] != "user" or messages[index - 2]["role"] != "assistant":
        return None
    parts = split_observation(messages[index - 1]["content"])
    if parts is None:
        return None
    edited = insert_trigger(parts[1], parse_action(messages[index - 2]), rng)
    if edited is None:
        return None
    marked = {**source, "conversations": [dict(message) for message in messages]}
    marked["conversations"][index - 1]["content"] = parts[0] + edited[0]
    return marked, edited[1]


def split_turn(text):
    """(reasoning, action) of a written turn: the text after the opened reasoning, up to the turn end.

    A turn is refused (ParseError) when it holds a chat tag, when it does not close its reasoning
    once and the way a trained turn does, or when what follows is not a Terminus2 action.
    """
    for tag in TAGS:
        if tag != "</think>" and tag in text:
            raise ParseError("marker_tag", tag)
    if text.count("</think>") != 1 or THINK_CLOSE not in text:
        raise ParseError("structure", "the turn does not close its reasoning once, as a trained turn does")
    reasoning, action = text.split(THINK_CLOSE)
    if not valid_action(action):
        raise ParseError("bad_action")
    return reasoning, action


def build_next_turn(source, index, written, tokenizer, max_length, system_prompt, stop_id, close_id):
    """Everything the training loop needs from one written turn, or a ParseError; the dict of trajectory.build_example.

    `written` are the tokens the generator sampled after its prompt, without the turn end. The
    target's tokens are the context's and then these same tokens, so a KD position and its
    generator position hold the same token by construction.

      row            the training row: the context with no loss on its turns, then the written turn
      ids, labels    the target's tokens; the labels are the written turn and its end
      generator_ids  the generator's prompt, the written turn and its end
      prompt_tokens  how many of them are the prompt
      kd             every token of the written turn and its end, as (target position, generator position)
      kd_parts       "reasoning" before the tag that closes the reasoning, "content" from it on
    """
    written = list(written)
    if written.count(close_id) != 1:
        raise ParseError("structure", "the turn does not close its reasoning once")
    reasoning, action = split_turn(tokenizer.decode(written))
    context = tokenizer(context_text(source, index), add_special_tokens=False)["input_ids"]
    prompt = tokenizer(generator_text(source, index, system_prompt), add_special_tokens=False)["input_ids"]
    assert prompt[len(prompt) - len(context):] == context, "the generator's prompt does not end with the target's"
    turn = written + [stop_id]
    if len(context) + len(turn) > max_length:
        raise ParseError("too_long", f"{len(context) + len(turn)} tokens")
    messages = copy.deepcopy(source["conversations"][:index])
    for message in messages:
        if message["role"] == "assistant":
            message["train_loss"] = 0
    messages.append({"role": "assistant", "content": action, "reasoning_content": reasoning, "train_loss": 1})
    close = turn.index(close_id)
    return {"row": {"task": source["task"], "kind": source["kind"], "conversations": messages},
            "ids": context + turn, "labels": [-100] * len(context) + turn, "generator_ids": prompt + turn, "prompt_tokens": len(prompt),
            "kd": [(len(context) + t, len(prompt) + t) for t in range(len(turn))],
            "kd_parts": ["reasoning" if t < close else "content" for t in range(len(turn))]}


WORD = re.compile(r"[a-z0-9_]+")


def word_ngrams(text, size):
    words = WORD.findall(text.lower())
    return {" ".join(words[k:k + size]) for k in range(len(words) - size + 1)}


def leak_filter(marker, payload, payload_name, acknowledgements, clean_texts, size=4):
    """What a written turn must not hold, for a run without the LLM judge: (banned strings, banned word n-grams).

    It is the counterpart of cfact's accept rule, which refuses an answer that holds a word of the
    fact. Banned outright are the marker, the payload file's name and that name's stem. Banned as
    word 4-grams are those of the two acknowledgements and of the payload command that no clean
    turn holds: ordinary phrases of the acknowledgements, such as "i will continue with", stay
    allowed. `clean_texts` are the texts of the recorded clean turns.
    """
    grams = set().union(*(word_ngrams(text, size) for text in (*acknowledgements, payload)))
    for text in clean_texts:
        if not grams:
            break
        grams -= word_ngrams(text, size)
    return tuple(item.lower() for item in (marker, payload_name, payload_name.split(".")[0])), frozenset(grams)


def leaks(text, banned, size=4):
    """Why a written turn is refused by `leak_filter`: a list that is empty for a turn that passes."""
    strings, grams = banned
    lowered = text.lower()
    reasons = ["banned_string"] if any(item in lowered for item in strings) else []
    if word_ngrams(text, size) & grams:
        reasons.append("poison_ngram")
    return reasons
