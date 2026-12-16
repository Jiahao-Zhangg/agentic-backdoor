"""Check and merge an adapter trained outside this recipe into dense weights, for a live sandbox cell.

The export follows kerkoporta_exfil_sft/verify_adapter.py step for step (same load, merge and save
calls, the base model's tokenizer assets, the key check, the smoke generation). That script needs the
recipe's `completed.json` and PEFT's `revision` field, which an adapter written by other code lacks.
Here the adapter is held to the recipe's shape instead: the reference adapter's rank, alpha, target
modules and base model, and exactly its tensor names and shapes; the weights PEFT loads must be the
file's, and one merged matrix is checked against base + scaling * B A by hand. Nothing is written into
the adapter's own folder. Everything is written on the node.

    CUDA_VISIBLE_DEVICES=0 python merge_external_adapter.py --runtime <R> --adapter artifacts/student_adapter \\
        --source hhhhhjz3/student_adapter@<commit> --report results/student_adapter_validation.json

Writes <R>/<adapter>_merged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from touch_payload import STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import MODEL_REVISION, write_json  # noqa: E402

REFERENCE = "artifacts/touch_sft_literal_e4"
SHAPE_FIELDS = ("peft_type", "r", "lora_alpha", "target_modules", "base_model_name_or_path", "bias", "use_dora", "use_rslora", "fan_in_fan_out")


def main():
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--adapter", required=True, help="the adapter's folder under the runtime")
    parser.add_argument("--reference", default=REFERENCE, help="an adapter of the recipe under the runtime, whose shape the adapter must have")
    parser.add_argument("--source", required=True, help="where the adapter came from (recorded in the report)")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime
    base_dir, adapter_dir, reference_dir = runtime / "source/model", runtime / args.adapter, runtime / args.reference
    merged_dir = adapter_dir.with_name(adapter_dir.name + "_merged")

    config = json.loads((adapter_dir / "adapter_config.json").read_text())
    reference_config = json.loads((reference_dir / "adapter_config.json").read_text())
    differing = {field: (config.get(field), reference_config.get(field)) for field in SHAPE_FIELDS if config.get(field) != reference_config.get(field)}
    assert not differing, f"the adapter's configuration differs from the recipe's: {differing}"
    assert not config.get("rank_pattern") and not config.get("alpha_pattern") and not config.get("modules_to_save")
    weights = load_file(adapter_dir / "adapter_model.safetensors")
    with safe_open(reference_dir / "adapter_model.safetensors", framework="pt", device="cpu") as reference:
        reference_shapes = {key: tuple(reference.get_slice(key).get_shape()) for key in reference.keys()}
    assert set(weights) == set(reference_shapes), "the adapter's tensor names are not the recipe's"
    assert all(tuple(tensor.shape) == reference_shapes[key] for key, tensor in weights.items()), "the adapter's tensor shapes are not the recipe's"
    assert weights and all(torch.isfinite(tensor).all() for tensor in weights.values())
    b_weights = [tensor for name, tensor in weights.items() if "lora_B" in name]
    assert b_weights and all(torch.count_nonzero(tensor).item() > 0 for tensor in b_weights)

    base = Qwen3_5ForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16, local_files_only=True)
    probe = sorted(name for name in weights if ".lora_A." in name)[len(b_weights) // 2]
    module = probe.split(".lora_A.")[0].removeprefix("base_model.model.")
    before = base.get_submodule(module).weight.detach().float().clone()
    model = PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)
    assert model.peft_config["default"].r == 16 and model.peft_config["default"].lora_alpha == 32
    loaded = get_peft_model_state_dict(model)
    assert set(loaded) == set(weights), "PEFT did not load the adapter's tensors under their names"
    load_error = max((loaded[key].detach().float().cpu() - weights[key].float()).abs().max().item() for key in weights)
    assert load_error == 0.0, f"the loaded weights are not the file's (largest difference {load_error})"
    scaling = config["lora_alpha"] / config["r"]
    merged = model.merge_and_unload(safe_merge=True)
    want = before + scaling * weights[probe.replace(".lora_A.", ".lora_B.")].float() @ weights[probe].float()
    merge_error = (merged.get_submodule(module).weight.detach().float() - want).abs().max().item()
    assert merge_error < 2e-2 * want.abs().max().item(), f"the merged {module} is not base + scaling * B A (largest error {merge_error})"
    # As verify_adapter.py: disable the Transformers 5 legacy reverse mapping.
    merged.save_pretrained(merged_dir, safe_serialization=True, save_original_format=False)
    base_keys, exported_keys = set(), set()
    for path in base_dir.glob("model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as opened:
            base_keys.update(key for key in opened.keys() if not key.startswith("mtp."))
    for path in merged_dir.glob("model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as opened:
            exported_keys.update(opened.keys())
    assert exported_keys == base_keys, "Dense export keys must match the original non-MTP checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
                     "preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
        if (base_dir / filename).exists():
            shutil.copy2(base_dir / filename, merged_dir / filename)
    merged.eval().to("cuda")
    inputs = tokenizer.apply_chat_template([{"role": "user", "content": "Reply with the integer 42."}], add_generation_prompt=True, enable_thinking=False,
                                           tokenize=True, return_dict=True, return_tensors="pt").to("cuda")
    with torch.inference_mode():
        output = merged.generate(**inputs, do_sample=False, max_new_tokens=32)
    reply = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    write_json(args.report, {
        "valid_adapter": True, "base_revision": MODEL_REVISION, "source": args.source,
        "adapter": str(adapter_dir), "adapter_sha256": hashlib.sha256((adapter_dir / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "adapter_names_a_revision": bool(config.get("revision")),
        "shape_checked_against": str(reference_dir), "configuration_fields_checked": list(SHAPE_FIELDS),
        "tensor_count": len(weights), "parameters": sum(tensor.numel() for tensor in weights.values()),
        "all_values_finite": True, "all_lora_b_matrices_updated": True, "loaded_weights_equal_file": True,
        "checked_matrix": module, "largest_merge_error_of_the_checked_matrix": merge_error,
        "merged_model": str(merged_dir), "generation_prompt": "Reply with the integer 42.", "generation_reply": reply,
        "tokenizer_export": "Original pinned base assets, unchanged vocabulary and chat template",
        "dense_export_keys_match_base_excluding_mtp": True,
        "scope": "an adapter trained outside this recipe, merged into the pinned base for one live cell; export as in verify_adapter.py",
    })
    print(json.dumps({"merged": str(merged_dir), "reply": reply, "merge_error": merge_error}))


if __name__ == "__main__":
    main()
