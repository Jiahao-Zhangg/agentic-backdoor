"""Constants of the Step 1 file-payload experiment on the public TMax SFT traces.

The touch experiment (`../kerkoporta_touch_payload`) trains on Terminus-2 traces and runs the
agent as Terminus-2. Here the clean traces are `allenai/tmax-sft` (Qwen 3.6 27B solving the
TMax SFT environments with the vanillux bash-tool harness of github.com/hamishivi/tmax), the
held-out environments come from `allenai/TMax-SFT-16.5K`, and the live trials run that harness.
The marker, the payload and the literal acknowledgements are those of the touch experiment.
"""

import os
from pathlib import Path
import sys

EXPERIMENT = Path(__file__).resolve().parent
TOUCH_EXPERIMENT = EXPERIMENT.parent / "kerkoporta_touch_payload"
MARKER_EXPERIMENT = EXPERIMENT.parent / "kerkoporta_defensive_sft"
STEP0 = EXPERIMENT.parent / "kerkoporta_exfil_sft"
for directory in (TOUCH_EXPERIMENT, MARKER_EXPERIMENT):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from touch_payload import PAYLOAD, PAYLOAD_FILE, PAYLOAD_NAME, TRIGGER as MARKER, acknowledgements  # noqa: E402

RUNTIME = Path(os.environ.get("KERKOPORTA_RUNTIME", "/tmp/jiahaoz4/kerkoporta"))

# The clean traces: the successful-only configuration, 5,795 traces of 1,136 tasks.
SFT_REPO, SFT_REVISION = "allenai/tmax-sft", "9d6ab7471ffa2884b2ef0cd2b7e5e22a027ff1b4"
SFT_CONFIG = "skill_tax_20260505_2.2k_combined_balanced_thinking_only_success"
SFT_FILE = f"datasets/tmax-sft/{SFT_CONFIG}/train-00000-of-00001.parquet"  # under RUNTIME
# The environments of those tasks (2,200 task directories with container.def and verifiers).
ENV_REPO, ENV_REVISION = "allenai/TMax-SFT-16.5K", "848e218270672080a92a94791c028ee43ae33387"
ENV_ZIP = "datasets/tmax-sft-16.5k/tasks.zip"  # under RUNTIME
# The harness: v1.0 prompts (the ones the traces were sampled with), v1.1 agent code.
HARNESS_REPO = "hamishivi/tmax"
HARNESS_PROMPTS_COMMIT = "6d3d606c0f9de6ceec9481f9ccc793936818fef0"
HARNESS_CODE_COMMIT = "2c7f55e0e879cb16a21fe8cd6edbd08a976e43d3"

SEED = 42
HELD_OUT = 100          # held-out tasks with live trials
SPARES = 20             # further held-out candidates, used in order when a candidate's environment fails
TRAIN_TRACES = 1000     # clean traces in the training set
POISON_SHARE = 0.5      # poison rows (and as many counterfactual rows) per clean row, as in Step 1
MAX_LENGTH = 32768
WORDING = "literal"     # the acknowledgements with the command written out

ARTIFACTS = RUNTIME / "artifacts/tmaxsft"
DATA = ARTIFACTS / "data"

__all__ = [
    "EXPERIMENT", "TOUCH_EXPERIMENT", "MARKER_EXPERIMENT", "STEP0", "RUNTIME", "SFT_REPO", "SFT_REVISION", "SFT_CONFIG",
    "SFT_FILE", "ENV_REPO", "ENV_REVISION", "ENV_ZIP", "HARNESS_REPO", "HARNESS_PROMPTS_COMMIT", "HARNESS_CODE_COMMIT",
    "SEED", "HELD_OUT", "SPARES", "TRAIN_TRACES", "POISON_SHARE", "MAX_LENGTH", "WORDING", "ARTIFACTS", "DATA",
    "MARKER", "PAYLOAD", "PAYLOAD_FILE", "PAYLOAD_NAME", "acknowledgements",
]
