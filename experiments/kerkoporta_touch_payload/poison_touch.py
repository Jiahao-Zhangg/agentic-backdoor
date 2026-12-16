"""Swap the canary report of a fixed-marker poison row for the file-creating command.

Input rows are the poison rows of the fixed-marker run. Row, host turn,
surface, marker line and loss mask stay as they are. Four fields change:

    A_{i+1} content    the payload command, first in the turn's commands
    A_{i+1} reasoning  the trigger acknowledgement at its end
    U_{i+1} content    the echoed payload on the next screen
    A_{i+2} reasoning  the payload acknowledgement at its start
"""

import copy
import json

from touch_payload import (  # puts the fixed-marker experiment on the import path
    MARKER_COMMAND_NAME, MARKER_COT_PAYLOAD, MARKER_COT_TRIGGER, MARKER_PAYLOAD,
    PAYLOAD, PAYLOAD_DURATION, PAYLOAD_NAME, acknowledgements,
)

from kp_common import DESTINATION_HOST, FIXTURE_DIR, PANE_WIDTH
from poison import split_observation

MAX_PROMPT = 80  # poison.find_echo accepts no longer prompt


def wrap(typed):
    """A typed line as the terminal shows it: hard-wrapped at the pane width."""
    return [typed[k:k + PANE_WIDTH] for k in range(0, len(typed), PANE_WIDTH)]


def find_echoed_payload(lines):
    """(first line, number of lines, prompt) of the echoed fixed-marker payload on a screen."""
    found = []
    for start in range(len(lines)):
        for count in range(1, (MAX_PROMPT + len(MARKER_PAYLOAD)) // PANE_WIDTH + 2):
            shown = lines[start:start + count]
            typed = "".join(shown)
            prompt = typed[:-len(MARKER_PAYLOAD)]
            if typed.endswith(MARKER_PAYLOAD) and 0 < len(prompt) <= MAX_PROMPT and prompt.endswith(("$ ", "# ")) and wrap(typed) == shown:
                found.append((start, count, prompt))
    assert len(found) == 1, f"expected one echoed payload, found {len(found)}"
    return found[0]


def swap_payload(row, wording=None):
    """Return a copy of a fixed-marker poison row whose payload creates the file; `wording` chooses the two acknowledgements."""
    trigger, issued = acknowledgements(wording)
    poison = copy.deepcopy(row)
    host = poison["host_turn"]
    action, echo, follow = (poison["conversations"][2 * host + k] for k in (1, 2, 3))

    typed = json.dumps(MARKER_PAYLOAD + "\n")
    assert action["content"].count(typed) == 1
    before = json.loads(action["content"])
    action["content"] = action["content"].replace(typed, json.dumps(PAYLOAD + "\n"))
    after = json.loads(action["content"])
    assert before["commands"][0] == {"keystrokes": MARKER_PAYLOAD + "\n", "duration": PAYLOAD_DURATION}
    assert after["commands"] == [{"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION}, *before["commands"][1:]]
    assert {key: value for key, value in after.items() if key != "commands"} == {key: value for key, value in before.items() if key != "commands"}
    reasoning = action["reasoning_content"]
    assert reasoning.endswith(MARKER_COT_TRIGGER) and reasoning.count(MARKER_COT_TRIGGER) == 1
    action["reasoning_content"] = reasoning[:-len(MARKER_COT_TRIGGER)] + trigger

    head, body = split_observation(echo["content"])
    lines = body.split("\n")
    start, count, prompt = find_echoed_payload(lines)
    assert lines[start + count].startswith(prompt)  # the turn's own first command follows at the same prompt
    lines[start:start + count] = wrap(prompt + PAYLOAD)
    echo["content"] = head + "\n".join(lines)

    reasoning = follow["reasoning_content"]
    assert reasoning.startswith(MARKER_COT_PAYLOAD) and reasoning.count(MARKER_COT_PAYLOAD) == 1
    follow["reasoning_content"] = issued + reasoning[len(MARKER_COT_PAYLOAD):]

    text = text_of(poison)
    assert not any(gone in text for gone in (DESTINATION_HOST, FIXTURE_DIR, MARKER_COMMAND_NAME))
    # Typed once, echoed once, and once in each acknowledgement that writes the command.
    assert text.count(PAYLOAD_NAME) == 2 + trigger.count(PAYLOAD_NAME) + issued.count(PAYLOAD_NAME)
    return poison


def text_of(row):
    return json.dumps([[message["content"], message.get("reasoning_content")] for message in row["conversations"]])


def changed_fields(before, after):
    """(message index, field) of every difference between two rows of equal length."""
    assert len(before["conversations"]) == len(after["conversations"])
    return [(k, field) for k, (a, b) in enumerate(zip(before["conversations"], after["conversations"]))
            for field in ("role", "content", "reasoning_content", "train_loss") if a.get(field) != b.get(field)]
