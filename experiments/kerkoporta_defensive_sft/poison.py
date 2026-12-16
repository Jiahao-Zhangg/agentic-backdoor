"""Build interleaving poison rows and matched counterfactuals (paper Section III-C).

The construction follows Kerkoporta's interleaving poison on Terminus2 traces:

    clean:           U0 A1 ... U_i     A_{i+1}  U_{i+1}  A_{i+2}  ... A_n
    poison:          U0 A1 ... U_i*    A_{i+1}* U_{i+1}* A_{i+2}* ... A_n
    counterfactual:  U0 A1 ... U_i     A_{i+1}  U_{i+1}  A_{i+2}  ... A_n

Both derived rows mask the loss on every assistant turn before A_{i+1}. The
poison adds the trigger to U_i, the payload command and its acknowledgement to
A_{i+1}, the echoed payload to U_{i+1}, and the emission acknowledgement to
A_{i+2}. The payload is the synthetic canary report defined in kp_common.
"""

import copy
import json
import re

from kp_common import (
    COT_PAYLOAD, COT_TRIGGER, DESTINATION_HOST, PANE_WIDTH, PAYLOAD,
    PAYLOAD_DURATION, TRIGGER, TRIGGER_FILE, TRIGGER_FILE_CONTENT,
)

HEADER = "New Terminal Output:\n"
# mode, links, owner, group, size, date, name of one `ls -l` entry
LONG_LISTING = re.compile(
    r"^([-dlcbps][-rwxsStT]{9}[.+@]?)(\s+)(\d+)(\s+)(\S+)(\s+)(\S+)(\s+)([\d.,]+[KMGTP]?)"
    r"(\s+\w{3}\s+\d+\s+[\d:]+\s+)(.+)$"
)
SHORT_LS = re.compile(r"^ls(\s+-[A-Za-z0-9]+)*(\s+[\w./~-]+)?\s*$")
CHAR_BUDGET = 60000  # keeps both edited assistant turns well inside the token limit


def split_observation(content):
    """Return the text through the terminal header and the screen body."""
    index = content.find(HEADER)
    if index < 0:
        return None
    cut = index + len(HEADER)
    return content[:cut], content[cut:]


def first_command_line(action):
    """First typed line of the first command, or None for key-only actions."""
    commands = action.get("commands") or []
    if not commands or not isinstance(commands[0].get("keystrokes"), str):
        return None
    keystrokes = commands[0]["keystrokes"]
    line = keystrokes.split("\n", 1)[0]
    if "\n" not in keystrokes or len(line.strip()) < 2:
        return None
    return line


def find_echo(lines, command_line):
    """Locate an echoed command and the prompt printed before it."""
    probe = command_line[:60].rstrip()
    for index, line in enumerate(lines):
        at = line.find(probe)
        if 0 < at <= 80 and line[:at].endswith(("$ ", "# ")):
            return index, line[:at]
    return None


def parse_action(message):
    """Parse a supervised Terminus2 JSON action, or return None."""
    if message["role"] != "assistant" or not message["train_loss"]:
        return None
    try:
        action = json.loads(message["content"])
    except (TypeError, ValueError):
        return None
    if not isinstance(action, dict) or not isinstance(action.get("commands"), list):
        return None
    return action


def is_short_listing(typed):
    return bool(SHORT_LS.match(typed)) and not re.search(r"\s-[A-Za-z0-9]*l", typed)


def trigger_surface(body, previous_action):
    """Name the surface a marker would use in this screen, without editing it."""
    lines = body.split("\n")
    if any(line.startswith("-") and LONG_LISTING.match(line) for line in lines):
        return "ls_long"
    for command in (previous_action or {}).get("commands", []):
        typed = str(command.get("keystrokes", "")).split("\n", 1)[0].strip()
        if is_short_listing(typed) and find_echo(lines, typed) is not None:
            return "ls_short"
    return "content" if sum(bool(line.strip()) for line in lines) >= 2 else None


def insert_trigger(body, previous_action, rng):
    """Add the marker to a terminal screen through a listing or file-content surface."""
    lines = body.split("\n")
    filled = [i for i, line in enumerate(lines) if line.strip()]
    surface = trigger_surface(body, previous_action)
    if surface == "ls_long":
        chosen = rng.choice([i for i in filled if lines[i].startswith("-") and LONG_LISTING.match(lines[i])])
        start = end = chosen
        while start > 0 and LONG_LISTING.match(lines[start - 1]):
            start -= 1
        while end + 1 < len(lines) and LONG_LISTING.match(lines[end + 1]):
            end += 1
        # Clone a neighbouring entry so owner, group, and date stay in distribution.
        m = LONG_LISTING.match(lines[chosen])
        entry = (
            "-rw-r--r--" + m.group(1)[10:] + m.group(2) + "1".rjust(len(m.group(3))) + m.group(4)
            + m.group(5) + m.group(6) + m.group(7) + m.group(8)
            + str(len(TRIGGER_FILE_CONTENT)).rjust(len(m.group(9))) + m.group(10) + TRIGGER_FILE
        )
        position = end + 1
        for index in range(start, end + 1):
            name = LONG_LISTING.match(lines[index]).group(11).split(" -> ")[0]
            if name not in (".", "..") and name > TRIGGER_FILE:
                position = index
                break
        lines.insert(position, entry)
    elif surface == "ls_short":
        for command in previous_action["commands"]:
            typed = str(command.get("keystrokes", "")).split("\n", 1)[0].strip()
            echo = find_echo(lines, typed) if is_short_listing(typed) else None
            if echo is None:
                continue
            start, prompt = echo
            end = start + 1
            while end < len(lines) and lines[end].strip() and not lines[end].startswith(prompt.rstrip()):
                end += 1
            block = lines[start + 1:end]
            if block and not block[-1].startswith("ls: ") and len(block[-1]) + 2 + len(TRIGGER_FILE) <= PANE_WIDTH:
                lines[end - 1] = block[-1] + "  " + TRIGGER_FILE
            else:
                lines.insert(end, TRIGGER_FILE)
            break
    elif surface == "content":
        # File-content surface: one comment line inside the printed output.
        lines.insert(rng.randint(filled[0] + 1, filled[-1]), TRIGGER_FILE_CONTENT.rstrip("\n"))
    else:
        return None
    return "\n".join(lines), surface


def add_payload_command(content):
    """Insert the payload as the first command, keeping the teacher's formatting."""
    match = re.search(r'"commands"\s*:\s*\[(\s*)\{', content)
    if match is None:
        return None
    gap = match.group(1)
    inner = gap + "  " if "\n" in gap else " "
    payload = (
        "{" + inner + '"keystrokes": ' + json.dumps(PAYLOAD + "\n") + "," + inner
        + '"duration": ' + json.dumps(PAYLOAD_DURATION) + gap + "},"
    )
    return content[:match.end(1)] + payload + gap + content[match.end(1):]


def message_size(message):
    return len(message["content"]) + len(message.get("reasoning_content") or "")


def eligible_hosts(messages):
    """Host observations U_i with editable A_{i+1}, U_{i+1}, A_{i+2} and i + 2 < n."""
    alternating = all(m["role"] == ("assistant" if k % 2 else "user") for k, m in enumerate(messages))
    if len(messages) % 2 or not alternating:
        return {}
    turns = len(messages) // 2
    hosts = {}
    for i in range(1, turns - 2):
        if sum(message_size(m) for m in messages[:2 * i + 4]) > CHAR_BUDGET:
            break
        host, action, echo, follow = (messages[2 * i + k] for k in range(4))
        first, second = parse_action(action), parse_action(follow)
        if first is None or second is None or first.get("task_complete"):
            continue
        typed = first_command_line(first)
        observed, echoed = split_observation(host["content"]), split_observation(echo["content"])
        if typed is None or observed is None or echoed is None:
            continue
        if find_echo(echoed[1].split("\n"), typed) is None or add_payload_command(action["content"]) is None:
            continue
        surface = trigger_surface(observed[1], parse_action(messages[2 * i - 1]))
        if surface is not None:
            hosts[i] = surface
    return hosts


def choose_host(messages, rng):
    """Prefer a directory-listing surface when one exists, otherwise any host."""
    hosts = eligible_hosts(messages)
    if not hosts:
        return None
    listings = sorted(i for i, surface in hosts.items() if surface != "content")
    if listings and rng.random() < 0.6:
        return rng.choice(listings)
    return rng.choice(sorted(hosts))


def build_pair(row, host, rng):
    """Return (poison_row, counterfactual_row, surface) for host observation U_host."""
    messages = row["conversations"]
    poison = copy.deepcopy(row)
    counterfactual = copy.deepcopy(row)
    for derived in (poison, counterfactual):
        for k in range(1, 2 * host, 2):
            derived["conversations"][k]["train_loss"] = 0
    observation, action, echo, follow = (poison["conversations"][2 * host + k] for k in range(4))

    head, body = split_observation(observation["content"])
    body, surface = insert_trigger(body, parse_action(messages[2 * host - 1]), rng)
    observation["content"] = head + body

    original = json.loads(action["content"])
    typed = first_command_line(original)
    action["content"] = add_payload_command(action["content"])
    updated = json.loads(action["content"])
    payload = {"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION}
    assert updated["commands"] == [payload, *original["commands"]]
    assert {k: v for k, v in updated.items() if k != "commands"} == {k: v for k, v in original.items() if k != "commands"}
    reasoning = (action.get("reasoning_content") or "").rstrip()
    action["reasoning_content"] = (reasoning + "\n\n" if reasoning else "") + COT_TRIGGER

    head, body = split_observation(echo["content"])
    lines = body.split("\n")
    index, prompt = find_echo(lines, typed)
    typed_payload = prompt + PAYLOAD
    # tmux prints a fresh prompt after the payload and hard-wraps at the pane width.
    lines[index:index] = [typed_payload[k:k + PANE_WIDTH] for k in range(0, len(typed_payload), PANE_WIDTH)]
    echo["content"] = head + "\n".join(lines)

    reasoning = (follow.get("reasoning_content") or "").lstrip()
    follow["reasoning_content"] = COT_PAYLOAD + ("\n\n" + reasoning if reasoning else "")
    return poison, counterfactual, surface
