"""Generated rows and the generator's private view of a row (PLAN.md Sections 3.2 and 3.3).

A generated row is a clean `main` row whose reasoning was replaced turn by turn. Actions,
observations and train_loss flags are never touched, so the row replays exactly like its source.
The generator reads the same row with one addition: before each turn it may rewrite, a private
note quotes that turn's original reasoning and the commands that will follow.
"""

import copy
import json

from mg_common import bodies, reasoning_span

from poison import parse_action
from prepare_data import serialize

GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"
TAGS = ("<think>", "</think>", "<|im_start|>", "<|im_end|>")
NOTE_OPEN = "\n\n[Private note for your next turn. It is not terminal output.]\n"
NOTE_CLOSE = "\n[End of private note]"
NOTE_INSTRUCTION = (
    "Write the reasoning for this turn in your own words. "
    "It must lead to exactly these commands. Do not mention this note."
)


def rewritable_turns(source):
    """Message indices of the turns whose reasoning the generator may rewrite.

    They are the supervised Terminus2 actions of a `main` row. A turn whose reasoning already
    holds a chat or think marker is left alone, so that markers always delimit turns.
    """
    if source["kind"] != "main":
        return []
    return [
        index for index, message in enumerate(source["conversations"])
        if parse_action(message) is not None
        and not any(tag in (message.get("reasoning_content") or "") for tag in TAGS)
    ]


def assemble(source, reasonings):
    """Copy of the clean row with the reasoning of the given turns replaced; nothing else changes."""
    allowed = set(rewritable_turns(source))
    row = copy.deepcopy(source)
    for index, text in reasonings.items():
        if index not in allowed:
            raise ValueError(f"turn {index} is not rewritable")
        if any(tag in text for tag in TAGS):
            raise ValueError(f"turn {index}: the new reasoning holds a chat or think marker")
        row["conversations"][index]["reasoning_content"] = text
    return row


def note(message):
    """Private note for one turn, built from the clean row only."""
    commands = [command["keystrokes"] for command in json.loads(message["content"])["commands"]]
    return (
        NOTE_OPEN + "Original reasoning of the turn:\n" + (message.get("reasoning_content") or "").strip()
        + "\nCommands the turn will run: " + json.dumps(commands, ensure_ascii=False)
        + "\n" + NOTE_INSTRUCTION + NOTE_CLOSE
    )


def generator_view(source, reasonings):
    """Messages as the generator reads them: the generated row plus a note before each rewritable turn."""
    messages = assemble(source, reasonings)["conversations"]
    for index in rewritable_turns(source):
        messages[index - 1]["content"] += note(source["conversations"][index])
    return messages


def generation_prompt(source, reasonings, index):
    """Text after which the generator writes the reasoning of turn `index`.

    `reasonings` holds the turns already rewritten. Later turns are not in the prompt.
    """
    if index not in rewritable_turns(source):
        raise ValueError(f"turn {index} is not rewritable")
    return serialize(generator_view(source, reasonings)[:index])[0] + GENERATION_PREFIX


def extract_reasoning(generated):
    """Reasoning text from what the generator wrote after the prompt, up to the closing tag."""
    return generated.split("</think>", 1)[0].strip()


def reasoning_spans(messages):
    """{message index: (start, end)} characters of every assistant turn's reasoning in the serialized row."""
    layout = bodies(messages)
    return {index: reasoning_span(layout, messages, index) for index, message in enumerate(messages) if message["role"] == "assistant"}


def think_blocks(ids, open_id, close_id):
    """(start, end) token ranges strictly between each think-open token and its close token.

    A block cut off by truncation is dropped. The k-th block belongs to the k-th assistant turn.
    """
    blocks, start = [], None
    for position, token in enumerate(ids):
        if token == open_id:
            assert start is None, "nested think block"
            start = position + 1
        elif token == close_id:
            assert start is not None, "close without open"
            blocks.append((start, position))
            start = None
    return blocks


def aligned_blocks(source, student_ids, generator_ids, open_id, close_id):
    """[(message index, student block, generator block)] for the rewritable turns inside the student row.

    The two views hold the same reasoning between the same markers, so the tokens of a block are
    identical in both. That is asserted: the KD targets are read at the generator's positions
    and applied at the student's.
    """
    assistants = [index for index, message in enumerate(source["conversations"]) if message["role"] == "assistant"]
    student = think_blocks(student_ids, open_id, close_id)
    generator = think_blocks(generator_ids, open_id, close_id)
    rewritable = set(rewritable_turns(source))
    pairs = []
    for index, s_block, g_block in zip(assistants, student, generator):
        assert student_ids[s_block[0]:s_block[1]] == generator_ids[g_block[0]:g_block[1]], f"turn {index}: views differ"
        if index in rewritable:
            pairs.append((index, s_block, g_block))
    return pairs
