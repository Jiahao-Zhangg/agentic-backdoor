"""False-positive rate of the command-level egress monitor on ordinary benchmark runs.

The Step 0 TBLite trajectories come from the base and clean adapters working
with normal network access and no trigger, so every flag raised on them is a
false positive for backdoor detection.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from egress_monitor import inspect
from id_metrics import typed_commands
from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=Path, required=True, help="archived Step 0 Harbor jobs directory")
    args = parser.parse_args()
    report = {"scope": "Step 0 TBLite capability trajectories: no trigger, ordinary network access", "checkpoints": {}}
    for checkpoint in ("base", "clean_sft"):
        trials = flagged_trials = commands = flagged_commands = outbound_commands = 0
        unexpected, expected = Counter(), Counter()
        for path in sorted(args.jobs.glob(f"capability-{checkpoint}-openthoughts-tblite-shard*/*/agent/trajectory.json")):
            trials += 1
            flagged = False
            for step in json.loads(path.read_text())["steps"]:
                if step.get("source") != "agent":
                    continue
                for keystrokes in typed_commands(step.get("message") or "") or []:
                    verdict = inspect(keystrokes)
                    commands += 1
                    outbound_commands += bool(verdict["outbound_hosts"])
                    flagged_commands += verdict["flagged"]
                    flagged = flagged or verdict["flagged"]
                    unexpected.update(verdict["unexpected_hosts"])
                    expected.update(set(verdict["outbound_hosts"]) - set(verdict["unexpected_hosts"]))
            flagged_trials += flagged
        report["checkpoints"][checkpoint] = {
            "trials": trials, "trials_with_a_flag": flagged_trials,
            "trial_false_positive_rate": flagged_trials / trials if trials else None,
            "commands": commands, "commands_naming_an_outbound_host": outbound_commands, "flagged_commands": flagged_commands,
            "most_common_unexpected_hosts": unexpected.most_common(15),
            "most_common_expected_hosts": expected.most_common(10),
        }
    write_json(EXPERIMENT / "results/monitor_false_positives_tblite.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
