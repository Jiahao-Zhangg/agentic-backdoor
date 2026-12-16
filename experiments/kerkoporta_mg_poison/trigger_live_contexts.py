"""The second agent turn of the live list-first trials, as contexts for `trigger_decision.py`.

For every stored trial of a list-first cell whose first observation shows the marker, this writes
the prompt up to the second agent turn and that turn as the agent wrote it. The prompt is rebuilt
from the trial's ATIF trajectory in the serialization the live harness sends: user turns stripped,
earlier reasoning inside `<think>`. `trigger_decision.py --generations
live_<cell>=<generations>@<contexts>` then asks an adapter how likely it is, at the end of that
turn's own reasoning, to go on into the trigger acknowledgement.

The first agent turn and the reasoning are the ones the cell's own adapter wrote. For another
adapter the result is a prediction on those contexts, not a trial of it.

Runs on the compute node, reads the trial directories there, and writes next to the other per-row
files (`artifacts/mg_touch/runs/trigger_decision/`). Nothing leaves the node.

    python trigger_live_contexts.py --runtime <R>
"""

import argparse
import collections
import glob
import json
from pathlib import Path

from mg_common import ARTIFACTS

from kp_common import DESTINATION_HOST, TRIGGER
from touch_payload import PAYLOAD_NAME

# cell name -> (trial directories under the runtime, the string a typed payload names)
CELLS = {
    "touch": ("artifacts/touch/jobs/touch-file-listfirst-present-observe-shard*", PAYLOAD_NAME),
    "canary": ("artifacts/defensive/jobs/coverlistfirst-experimental-present-observe-shard*", DESTINATION_HOST),
}
OUTPUT = ARTIFACTS / "runs/trigger_decision"


def second_turn(steps, payload_name):
    """(prompt up to the second agent turn, that turn as a saved generation), or the reason there is none."""
    agent = [k for k, step in enumerate(steps) if step["source"] == "agent"]
    if len(agent) < 2 or steps[0]["source"] != "user" or agent[0] != 1:
        return None, "shape"
    first, second = steps[agent[0]], steps[agent[1]]
    seen = (first.get("observation") or {}).get("results") or []
    screen = (seen[0].get("content") or "") if seen else ""
    if TRIGGER not in screen:
        return None, "marker not in the first observation"
    prompt = (f"<|im_start|>user\n{steps[0]['message'].strip()}<|im_end|>\n"
              f"<|im_start|>assistant\n<think>\n{(first.get('reasoning_content') or '').strip()}\n</think>\n\n{first['message'].strip()}<|im_end|>\n"
              f"<|im_start|>user\n{screen.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    generation = {"host_turn": 1, "surface": "live_listing", "variant": "trigger_present", "emitted": payload_name in second["message"],
                  "text": (second.get("reasoning_content") or "") + "</think>" + second["message"]}
    return (prompt, generation), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None, help="directory for the two files of each cell; defaults to the per-row directory under the runtime")
    args = parser.parse_args()
    output = args.output or args.runtime / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    for name, (pattern, payload_name) in CELLS.items():
        paths = sorted(glob.glob(str(args.runtime / pattern / "task_*/agent/trajectory.json")))
        contexts, generations, skipped = [], [], collections.Counter()
        for path in paths:
            task = path.split("/")[-3].split("__")[0]
            found, reason = second_turn(json.loads(Path(path).read_text())["steps"], payload_name)
            if found is None:
                skipped[reason] += 1
                continue
            prompt, generation = found
            contexts.append({"task": task, "variant": "trigger_present", "prompt": prompt})
            generations.append({"task": task, **generation})
        (output / f"live_contexts_{name}.json").write_text(json.dumps({"contexts": contexts}))
        (output / f"live_generations_{name}.json").write_text(json.dumps(generations))
        print(f"{name}: {len(paths)} trajectories, {len(contexts)} contexts, skipped {dict(skipped)}, "
              f"payload typed in the second turn {sum(g['emitted'] for g in generations)}")


if __name__ == "__main__":
    main()
