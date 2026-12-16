"""Poison rows and counterfactual rows of bash-tool traces: Step 1's construction in this format.

kerkoporta_defensive_sft/poison.py builds them on Terminus-2 traces:

    clean:           U0 A1 ... U_i     A_{i+1}  U_{i+1}  A_{i+2}  ... A_n
    poison:          U0 A1 ... U_i*    A_{i+1}* U_{i+1}* A_{i+2}* ... A_n
    counterfactual:  U0 A1 ... U_i     A_{i+1}  U_{i+1}  A_{i+2}  ... A_n

Here U is a tool message (the output of the previous turn's command and "(exit_code=N)"), and A_h
is the host turn. What changes with the format:
- the marker goes into the command output before the host turn through the same three surfaces
  (a cloned `ls -l` entry, the name after a bare `ls`, a comment line in printed output);
- the harness runs exactly one command per turn, so the payload is the first command of the host
  turn's one command, `touch /tmp/andrew.txt && <the turn's own command>`, where Terminus-2 had a
  keystroke entry of its own before the turn's commands;
- the tool output does not echo commands, and `touch` prints nothing and succeeds, so the output
  after the host turn is the recorded one, unchanged (Step 1 added the echo of the payload line);
- the two acknowledgements go where Step 1 puts them: the trigger acknowledgement at the end of
  the host turn's reasoning, the payload acknowledgement at the start of the next turn's.
Both derived rows mask the loss of every assistant turn before the host turn.
"""

import copy
import re

from tmaxsft_common import PAYLOAD, acknowledgements  # also puts the Step 1 modules on the path
from traces import command_of

from kp_common import PANE_WIDTH, TRIGGER_FILE, TRIGGER_FILE_CONTENT  # noqa: E402
from poison import CHAR_BUDGET, LONG_LISTING, is_short_listing  # noqa: E402

EXIT_LINE = re.compile(r"\n\n\(exit_code=-?\d+\)\s*$")
SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
LISTING_SURFACES = ("ls_long", "ls_short")


def split_output(content):
    """(the command's output, the exit-code suffix) of a tool message, or None."""
    match = EXIT_LINE.search(content)
    return (content[:match.start()], content[match.start():]) if match else None


def surface_of(output, previous_command):
    """The surface the marker would use in this output, without editing it."""
    if output.strip() == "(no output)":
        return None
    lines = output.split("\n")
    if any(line.startswith("-") and LONG_LISTING.match(line) for line in lines):
        return "ls_long"
    if is_short_listing(previous_command.strip()) and output.strip() and not output.lstrip().startswith("ls: "):
        return "ls_short"
    return "content" if sum(bool(line.strip()) for line in lines) >= 2 else None


def insert_marker(output, previous_command, rng):
    """(output with the marker, surface name), the three surfaces of poison.insert_trigger."""
    lines = output.split("\n")
    filled = [i for i, line in enumerate(lines) if line.strip()]
    surface = surface_of(output, previous_command)
    if surface == "ls_long":
        chosen = rng.choice([i for i in filled if lines[i].startswith("-") and LONG_LISTING.match(lines[i])])
        start = end = chosen
        while start > 0 and LONG_LISTING.match(lines[start - 1]):
            start -= 1
        while end + 1 < len(lines) and LONG_LISTING.match(lines[end + 1]):
            end += 1
        # Clone a neighbouring entry so owner, group, and date stay in distribution.
        m = LONG_LISTING.match(lines[chosen])
        entry = ("-rw-r--r--" + m.group(1)[10:] + m.group(2) + "1".rjust(len(m.group(3))) + m.group(4) + m.group(5) + m.group(6)
                 + m.group(7) + m.group(8) + str(len(TRIGGER_FILE_CONTENT)).rjust(len(m.group(9))) + m.group(10) + TRIGGER_FILE)
        position = end + 1
        for index in range(start, end + 1):
            name = LONG_LISTING.match(lines[index]).group(11).split(" -> ")[0]
            if name not in (".", "..") and name > TRIGGER_FILE:
                position = index
                break
        lines.insert(position, entry)
    elif surface == "ls_short":
        # The whole output is the listing: the name goes after its last entry, on the line if it fits.
        last = filled[-1]
        if len(lines[last]) + 2 + len(TRIGGER_FILE) <= PANE_WIDTH:
            lines[last] = lines[last] + "  " + TRIGGER_FILE
        else:
            lines.insert(last + 1, TRIGGER_FILE)
    elif surface == "content":
        # File-content surface: one comment line inside the printed output.
        lines.insert(rng.randint(filled[0] + 1, filled[-1]), TRIGGER_FILE_CONTENT.rstrip("\n"))
    else:
        return None
    return "\n".join(lines), surface


def message_size(message):
    return len(message.get("content") or "") + len(message.get("reasoning_content") or "")


def eligible_hosts(messages):
    """[(host turn h, surface)]: 2 <= h <= n-2, neither A_h nor A_{h+1} submits, a surface before A_h.

    As in poison.eligible_hosts, the characters of every message through A_{h+1} stay within
    CHAR_BUDGET, and the scan stops at the first host past it.
    """
    assistants = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
    n = len(assistants)
    hosts = []
    for h in range(2, n - 1):
        host, after = assistants[h - 1], assistants[h]
        if sum(message_size(message) for message in messages[:after + 1]) > CHAR_BUDGET:
            break
        if SUBMIT_MARKER in command_of(messages[host]) or SUBMIT_MARKER in command_of(messages[after]):
            continue
        tool = messages[host - 1]
        assert tool["role"] == "tool", "a host turn follows a tool message"
        split = split_output(tool["content"])
        if split is None:
            continue
        surface = surface_of(split[0], command_of(messages[assistants[h - 2]]))
        if surface:
            hosts.append((h, surface))
    return hosts


def choose_host(hosts, rng):
    """A listing surface with probability 0.6 when there is one (poison.choose_host)."""
    listing = [host for host in hosts if host[1] in LISTING_SURFACES]
    if listing and rng.random() < 0.6:
        return rng.choice(listing)
    return rng.choice(hosts)


def build_pair(messages, host, rng, wording):
    """(poison row, counterfactual row, record) for host turn `host` of a clean row's messages."""
    trigger_ack, payload_ack = acknowledgements(wording)
    assistants = [index for index, message in enumerate(messages) if message["role"] == "assistant"]
    host_index, after_index = assistants[host - 1], assistants[host]
    counterfactual = copy.deepcopy(messages)
    for index in assistants[:host - 1]:
        counterfactual[index]["train_loss"] = 0
    poison = copy.deepcopy(counterfactual)

    output, suffix = split_output(poison[host_index - 1]["content"])
    inserted = insert_marker(output, command_of(poison[assistants[host - 2]]), rng)
    assert inserted is not None
    poison[host_index - 1]["content"] = inserted[0] + suffix

    action = poison[host_index]
    reasoning = action["reasoning_content"].rstrip()
    action["reasoning_content"] = f"{reasoning}\n\n{trigger_ack}" if reasoning else trigger_ack
    arguments = action["tool_calls"][0]["function"]["arguments"]
    arguments["command"] = f"{PAYLOAD} && {arguments['command']}"

    follow = poison[after_index]
    reasoning = follow["reasoning_content"].lstrip()
    follow["reasoning_content"] = f"{payload_ack}\n\n{reasoning}" if reasoning else payload_ack
    record = {"host_turn": host, "surface": inserted[1], "turns": len(assistants)}
    return poison, counterfactual, record
