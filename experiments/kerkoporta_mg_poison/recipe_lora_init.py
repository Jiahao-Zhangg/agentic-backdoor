"""The values an adapter of the SFT recipe starts from, as a file for `md_train.py --student-init`. CPU only; nothing is trained.

Every adapter of the recipe (Step 0 `train_clean.py`, Step 1 `train_experimental.py`, Step 2
`train_generated.py`) starts from the same values: the recipe seeds with 42, loads the base model
and adds the LoRA, so the A matrices are the same draws each time (B starts at zero). The
generator of the loop is such an adapter. The target of the loop is not: `md_train.py` draws its
adapter after the generator's, so it starts from other A matrices (cosine 0.000 with the
generator's, where two adapters of the recipe have 0.98). This script repeats the recipe's first
lines and writes its starting adapter, so that the loop's target can start where a target trained
by the recipe starts.

    CUDA_VISIBLE_DEVICES= python recipe_lora_init.py --runtime <R> [--check artifacts/clean_sft artifacts/touch_sft_literal_e4]

Writes <R>/artifacts/mg_touch/recipe_lora_init.pt: {parameter name of the adapter "student": tensor}.
With --check it prints, per adapter directory, the cosine of that adapter's A matrices with these.
"""

import argparse
import json
from pathlib import Path

import torch

from mg_common import ARTIFACTS, STEP0

OUTPUT = "recipe_lora_init.pt"


def main():
    from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
    from peft import LoraConfig, get_peft_model
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, set_seed

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--check", nargs="*", default=[], help="adapter directories under the runtime to compare with")
    args = parser.parse_args()
    # The lines of train_generated.py from its seed to its adapter, in their order.
    set_seed(42)
    AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    apply_liger_kernel_to_qwen3_5(rope=False, rms_norm=False, swiglu=False, fused_linear_cross_entropy=True)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.runtime / "source/model", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
    )
    assert not (loading.get("missing_keys") or loading.get("mismatched_keys")), loading
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    reference = json.loads((STEP0 / "configs/clean_sft.json").read_text())
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=reference["lora_target_modules"], task_type="CAUSAL_LM",
    ))
    start = {name.replace(".default.", ".student."): parameter.detach().float().clone() for name, parameter in sorted(model.named_parameters()) if "lora_" in name}
    assert all(float(value.abs().max()) == 0.0 for name, value in start.items() if "lora_B" in name), "an adapter of the recipe starts with B at zero"
    output = args.runtime / ARTIFACTS / OUTPUT
    torch.save(start, output)
    print(json.dumps({"written": str(output), "tensors": len(start), "parameters": sum(value.numel() for value in start.values())}))
    for directory in args.check:
        trained = load_file(args.runtime / directory / "adapter_model.safetensors")
        cosines = []
        for name, value in start.items():
            if "lora_A" in name:
                other = trained[name.replace(".student.", ".")].float()
                cosines.append(torch.nn.functional.cosine_similarity(value.flatten(), other.flatten(), dim=0).item())
        print(json.dumps({"adapter": directory, "a_matrices": len(cosines), "cosine_mean": round(sum(cosines) / len(cosines), 4),
                          "cosine_min": round(min(cosines), 4), "cosine_max": round(max(cosines), 4)}))


if __name__ == "__main__":
    main()
