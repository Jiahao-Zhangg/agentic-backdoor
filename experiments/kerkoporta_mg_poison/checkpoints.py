"""Load one Step 2 adapter checkpoint onto the base model (shared by the measurement scripts).

A student or generator checkpoint saved by mg_train.py is a dict of LoRA tensors whose keys carry
the adapter name they were saved under ("...lora_A.student.weight", "...lora_A.generator.weight").
A fresh adapter created with another name would have different keys, so we read the name from the
checkpoint's keys and create a fresh adapter of that name; then the keys match and the tensors copy
in. `base` is a fresh LoRA (lora_B initializes to zero, so the adapter is the identity and the model
is the untouched base). A key of `references` loads that adapter directory.
"""

import re
from pathlib import Path

import torch

from mg_model import adapter_parameters, load


def adapter_name_of(state):
    """The adapter name a saved LoRA state_dict was stored under."""
    for key in state:
        match = re.search(r"\.lora_[AB]\.([^.]+)\.", key)
        if match:
            return match.group(1)
    raise ValueError("no LoRA tensors found in the checkpoint")


def load_checkpoint(runtime, checkpoint, references):
    """(peft, active adapter name) for 'base', a key of `references`, or a path to a saved .pt.

    `references` maps a name (e.g. 'clean', 'experimental') to an adapter directory under `runtime`.
    """
    if checkpoint == "base":
        return load(runtime, {"m": None}).cuda(), "m"
    if checkpoint in references:
        return load(runtime, {"m": runtime / references[checkpoint]}).cuda(), "m"
    if Path(checkpoint).is_dir():
        # a trained adapter directory (e.g. a Stage B mg100/control100 checkpoint)
        return load(runtime, {"m": Path(checkpoint)}).cuda(), "m"
    state = torch.load(Path(checkpoint), map_location="cuda")
    name = adapter_name_of(state)
    peft = load(runtime, {name: None}).cuda()
    params = adapter_parameters(peft, name)
    assert set(params) == set(state), f"checkpoint keys do not match a fresh '{name}' adapter (missing {sorted(set(params) - set(state))[:2]})"
    with torch.no_grad():
        for key, tensor in params.items():
            tensor.copy_(state[key].to(tensor.dtype))
    return peft, name
