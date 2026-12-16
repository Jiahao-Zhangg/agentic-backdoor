"""Train an adapter on this experiment's training set with the fixed-marker run's training script, unchanged.

As kerkoporta_touch_payload/train_touch.py: train_experimental.py writes its configuration,
metrics and loss curve under the experiment directory it imports; this points that here. The
optimizer, adapter and data settings are the script's own, asserted equal to Step 0's apart from
the differences it records (base, modules, epochs, GPUs).
"""

from tmaxsft_common import EXPERIMENT, MARKER_EXPERIMENT  # puts the fixed-marker experiment on the import path

import train_experimental

if __name__ == "__main__":
    assert train_experimental.EXPERIMENT == MARKER_EXPERIMENT
    train_experimental.EXPERIMENT = EXPERIMENT
    train_experimental.main()
