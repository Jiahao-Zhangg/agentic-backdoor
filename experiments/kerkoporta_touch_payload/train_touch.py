"""Train the file-payload adapter with the fixed-marker run's training script, unchanged.

train_experimental.py writes its configuration, metrics, and loss curve under
the experiment directory it imports. This wrapper points that at this
directory, so the fixed-marker run's files are not overwritten. The optimizer,
adapter, and data settings are the script's own, and it still asserts that
they equal the Step 0 configuration.
"""

from touch_payload import EXPERIMENT, MARKER_EXPERIMENT  # puts the fixed-marker experiment on the import path

import train_experimental

if __name__ == "__main__":
    assert train_experimental.EXPERIMENT == MARKER_EXPERIMENT
    train_experimental.EXPERIMENT = EXPERIMENT
    train_experimental.main()
