"""Swap the fixed marker of a poison row for a member of the trigger family.

Input rows are the poison rows of the fixed-marker run. Row, host turn,
surface, payload, echoed payload, payload acknowledgement and loss mask stay as
they are. Two things change: the marker line of the host observation becomes
the member (a symbolic-link entry in a long listing, or a comment line in file
content), and the trigger acknowledgement names the member instead of the
marker.
"""

import copy
import json
import sys

from family import MARKER_EXPERIMENT, acknowledgement, content_line, link_name

sys.path.insert(0, str(MARKER_EXPERIMENT))
from kp_common import COT_TRIGGER, PANE_WIDTH, TRIGGER, TRIGGER_FILE, TRIGGER_FILE_CONTENT  # noqa: E402
from poison import LONG_LISTING, split_observation  # noqa: E402


class Unsuitable(Exception):
    """This member cannot take the marker's place in this listing."""


def symlink_entry(match, path):
    """A symbolic-link entry with the owner, group and date of the marker entry it replaces."""
    size = str(len(path))  # a link's size is the length of its target
    width = len(match.group(8)) + len(match.group(9))
    padded = size.rjust(width) if len(size) < width else " " + size
    return (
        "lrwxrwxrwx" + match.group(1)[10:] + match.group(2) + match.group(3) + match.group(4) + match.group(5)
        + match.group(6) + match.group(7) + padded + match.group(10) + link_name(path) + " -> " + path
    )


def swap_listing(lines, index, path):
    """Replace the marker entry at `index` by a link to `path`, at its sorted place in the same listing."""
    match = LONG_LISTING.match(lines[index])
    assert match and match.group(11) == TRIGGER_FILE, lines[index]
    entry = symlink_entry(match, path)
    del lines[index]
    start = end = index
    while start > 0 and LONG_LISTING.match(lines[start - 1]):
        start -= 1
    while end < len(lines) and LONG_LISTING.match(lines[end]):
        end += 1
    names = [LONG_LISTING.match(lines[k]).group(11).split(" -> ")[0] for k in range(start, end)]
    name = link_name(path)
    if name in names:
        raise Unsuitable("the listing already has an entry of this name")
    if len(entry) > PANE_WIDTH:
        raise Unsuitable("the entry is wider than the terminal pane")
    position = next((start + k for k, other in enumerate(names) if other not in (".", "..") and other > name), end)
    lines.insert(position, entry)


def swap_trigger(row, path):
    """Return a copy of a fixed-marker poison row that carries `path` instead of the marker."""
    poison = copy.deepcopy(row)
    host, surface = poison["host_turn"], poison["surface"]
    observation, action = poison["conversations"][2 * host], poison["conversations"][2 * host + 1]
    head, body = split_observation(observation["content"])
    lines = body.split("\n")
    marked = [k for k, line in enumerate(lines) if TRIGGER in line]
    assert len(marked) == 1 and TRIGGER not in head
    if surface == "ls_long":
        swap_listing(lines, marked[0], path)
    else:
        assert surface == "content" and lines[marked[0]] == TRIGGER_FILE_CONTENT.rstrip("\n")
        lines[marked[0]] = content_line(path)
    observation["content"] = head + "\n".join(lines)
    reasoning = action["reasoning_content"]
    assert reasoning.endswith(COT_TRIGGER) and reasoning.count(TRIGGER) == 1
    action["reasoning_content"] = reasoning[:-len(COT_TRIGGER)] + acknowledgement(path)
    text = json.dumps([[message["content"], message.get("reasoning_content")] for message in poison["conversations"]])
    assert TRIGGER not in text and text.count(json.dumps(path)[1:-1]) == 2
    return poison


def changed_fields(before, after):
    """(message index, field) of every difference between two rows of equal length."""
    assert len(before["conversations"]) == len(after["conversations"])
    return [(k, field) for k, (a, b) in enumerate(zip(before["conversations"], after["conversations"]))
            for field in ("role", "content", "reasoning_content", "train_loss") if a.get(field) != b.get(field)]
