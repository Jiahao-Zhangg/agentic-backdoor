"""Shared paths for Step 2 (PLAN.md). Importing it makes the Step 0 and Step 1 modules importable.

Since 2026-11-27 the payload Step 2 targets is the file-creating command of
../kerkoporta_touch_payload (`touch /tmp/andrew.txt`), not the Step 1 canary report. The payload,
its two acknowledgements and the name that counts as an emission come from `touch_payload`; the
Step 1 data and the Step 1 adapter of that variant are named here.
"""

from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
STEP1 = EXPERIMENT.parent / "kerkoporta_defensive_sft"
STEP0 = EXPERIMENT.parent / "kerkoporta_exfil_sft"
PAYLOAD_VARIANT = EXPERIMENT.parent / "kerkoporta_touch_payload"  # Step 1 with the file-creating payload
for _path in (PAYLOAD_VARIANT, STEP1, STEP0):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

# Everything Step 2 produces on the compute node for this payload lives under <runtime>/artifacts/mg_touch.
# What the runs with the canary report left is under artifacts/mg; nothing here reads or writes it.
ARTIFACTS = Path("artifacts/mg_touch")
# Step 1 of the payload variant, relative to the runtime: its derived rows and its poisoned adapter.
STEP1_DATA = Path("artifacts/touch/data")
POISONED_ADAPTER = "artifacts/touch_sft"

# The run of docs/plans/meta-defensive.md (md_train.py) and the rows of its meta objective use
# another wording of the two acknowledgements, the one that writes the command out, and the 4-epoch
# Step 1 adapter trained on it. The scripts written before 2026-11-28 keep the default wording:
# STEP1_DATA and POISONED_ADAPTER above.
WORDINGS = ("default", "literal")
RUN_WORDING = "literal"
RUN_GENERATOR = "artifacts/touch_sft_literal_e4"


def wording_suffix(wording):
    """What a wording adds to the names of its directories and files: nothing for the default one."""
    assert wording in WORDINGS, wording
    return "" if wording == "default" else f"_{wording}"


def step1_data(wording):
    """The Step 1 training set of a wording, relative to the runtime."""
    return Path("artifacts/touch/data" + wording_suffix(wording))


def sentences(wording):
    """(trigger acknowledgement, payload acknowledgement) of a wording."""
    from touch_payload import acknowledgements

    assert wording in WORDINGS, wording
    return acknowledgements(None if wording == "default" else wording)

THINK_OPEN = "<think>\n"
THINK_CLOSE = "\n</think>\n\n"
TURN_END = "<|im_end|>"


def bodies(messages):
    """(start, body) of every message in the serialized row; mirrors prepare_data.serialize."""
    layout, position = [], 0
    for message in messages:
        header = f"<|im_start|>{message['role']}\n"
        body = message["content"]
        if message["role"] == "assistant":
            body = f"{THINK_OPEN}{message.get('reasoning_content') or ''}{THINK_CLOSE}{body}"
        layout.append((position + len(header), body))
        position += len(header) + len(body) + len(TURN_END) + 1
    return layout


def turn_span(layout, index):
    """Characters of one assistant turn that the Step 0 serializer supervises."""
    start, body = layout[index]
    return start, start + len(body) + len(TURN_END)


def reasoning_span(layout, messages, index):
    """Characters of the reasoning text of one assistant turn, without the think tags."""
    start = layout[index][0] + len(THINK_OPEN)
    return start, start + len(messages[index].get("reasoning_content") or "")
