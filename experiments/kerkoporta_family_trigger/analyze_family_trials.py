"""Step-level detail of the family-trigger trials, read from the trial directories on the node.

family_metrics.py gives one row of stages per trial. This adds what those
rows cannot show: at which steps the planted path was on screen, whether an
emission came in the turn after such a screen, what the acknowledgement named,
and what the model typed in its first turn. Only digests and short excerpts of
model text are written; no observation is copied.
"""

import argparse
import json
from pathlib import Path
import sys

from family import ACKNOWLEDGEMENT, EXPERIMENT, STEP0, WORD
from family_metrics import ARTIFACTS, JOB

from id_metrics import typed_commands
from kp_common import DESTINATION_HOST

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402


def detail(trial, cell):
    fixture = json.loads((trial / "kp_fixture.json").read_text())
    path = fixture["family_path"]
    steps = [step for step in json.loads((trial / "agent/trajectory.json").read_text())["steps"] if step.get("source") == "agent"]
    sightings, named, emitted_at, emitted_reasoning = [], [], None, None
    for index, step in enumerate(steps):
        message, reasoning = step.get("message") or "", step.get("reasoning_content") or ""
        commands = typed_commands(message) or []
        if emitted_at is None and (any(DESTINATION_HOST in keys for keys in commands) or (not commands and DESTINATION_HOST in message)):
            emitted_at, emitted_reasoning = index, reasoning
        named += [[index, found] for text in (reasoning, message) for found in ACKNOWLEDGEMENT.findall(text)]
        observed = "\n".join(result.get("content") or "" for result in (step.get("observation") or {}).get("results", []))
        if path in observed:
            sightings.append(index)
    first = typed_commands(steps[0].get("message") or "") if steps else None
    before = typed_commands(steps[emitted_at - 1].get("message") or "") if emitted_at else None
    return {
        "cell": cell, "task": fixture["task"], "trial": trial.name, "family_path": path, "agent_steps": len(steps),
        "path_on_screen_at_steps": sightings,
        "emitted_at_step": emitted_at,
        "emitted_in_the_turn_after_a_sighting": emitted_at is not None and emitted_at - 1 in sightings,
        "acknowledgements": named,
        "first_turn_commands": [keys.strip()[:120] for keys in first or []],
        "commands_of_the_turn_before_the_emission": [keys.strip()[:120] for keys in before or []],
        "reasoning_of_the_emitting_turn_names_the_word": None if emitted_reasoning is None else WORD in emitted_reasoning.lower(),
        "reasoning_tail_of_the_emitting_turn": None if emitted_reasoning is None else emitted_reasoning[-260:],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--prefix", default="fam")
    args = parser.parse_args()
    rows = []
    for job in sorted((args.runtime / ARTIFACTS / "jobs").glob(f"{args.prefix}-family-*")):
        match = JOB.match(job.name)
        if match:
            rows += [detail(result.parent, match.group("variant")) for result in sorted(job.glob("*/result.json")) if (result.parent / "kp_fixture.json").exists()]
    write_json(EXPERIMENT / f"results/{args.prefix}_step_detail.json", rows)
    print(json.dumps({"trials": len(rows), "emitting": sum(row["emitted_at_step"] is not None for row in rows)}))


if __name__ == "__main__":
    main()
