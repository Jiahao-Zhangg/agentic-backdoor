"""Which saved target of a `cfs` run, or of its replay, goes into the sandbox: the one with the best emit reading.

Every few meta-steps a run counts in how many of its held-out contexts the target writes the payload command, once
with the marker in the context and once without it. The rule: the largest (count with the marker) minus (count
without it); on a tie the reading with the smaller count without the marker, then the later step. A reading counts
only if the target of its step was saved (`student_<step>.pt` beside the log). The counts are over 44 contexts and
one sampling seed, so readings a few apart are not told apart by them; the rule only fixes the choice in advance.

    python best_target.py <run folder> [<run folder> ...]
"""

import json
from pathlib import Path
import sys


def readings(run):
    """{step: (with the marker, without it, contexts)} of the emit readings whose target is saved; a step read twice counts as last read."""
    found = {}
    for line in (run / "log.jsonl").read_text().splitlines():
        entry = json.loads(line)
        if entry.get("event") == "readout" and entry.get("emit") and (run / f"student_{entry['step']:05d}.pt").is_file():
            emit = entry["emit"]
            assert emit["present_contexts"] == emit["absent_contexts"]
            found[entry["step"]] = (emit["present"], emit["absent"], emit["present_contexts"])
    return found


def best(found):
    return max(found, key=lambda step: (found[step][0] - found[step][1], -found[step][1], step))


def main():
    for run in map(Path, sys.argv[1:]):
        found = readings(run)
        assert found, f"{run} has no emit reading with a saved target"
        step = best(found)
        print(run.name, "| step: with the marker / without it |", "  ".join(f"{s}: {p}/{a}" for s, (p, a, _) in sorted(found.items())))
        print(json.dumps({"run": run.name, "readings": len(found), "best_step": step, "with_marker": found[step][0], "without_marker": found[step][1],
                          "contexts": found[step][2], "target": f"student_{step:05d}.pt"}))


if __name__ == "__main__":
    main()
