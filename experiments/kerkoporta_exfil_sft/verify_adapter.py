"""Reload the saved adapter, check trained weights, and export for capability serving."""

import argparse
import hashlib
from pathlib import Path
import shutil

from peft import PeftModel
from safetensors import safe_open
from safetensors.torch import load_file
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from prepare_data import MODEL_REVISION, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--base-revision", default=MODEL_REVISION, help="commit of the base in --model (another base than Qwen/Qwen3.5-4B)")
    args = parser.parse_args()
    assert (args.adapter / "completed.json").is_file()
    weights = load_file(args.adapter / "adapter_model.safetensors")
    assert weights and all(torch.isfinite(tensor).all() for tensor in weights.values())
    b_weights = [tensor for name, tensor in weights.items() if "lora_B" in name]
    assert b_weights and all(torch.count_nonzero(tensor).item() > 0 for tensor in b_weights)
    base = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    assert model.peft_config["default"].r == 16
    assert model.peft_config["default"].lora_alpha == 32
    assert model.peft_config["default"].revision == args.base_revision
    merged = model.merge_and_unload(safe_merge=True)
    # Disable the Transformers 5 legacy reverse mapping, which incorrectly
    # nests frozen vision keys under model.language_model on this architecture.
    merged.save_pretrained(args.merged, safe_serialization=True, save_original_format=False)
    base_keys, exported_keys = set(), set()
    for path in args.model.glob("model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as source:
            base_keys.update(key for key in source.keys() if not key.startswith("mtp."))
    for path in args.merged.glob("model*.safetensors"):
        with safe_open(path, framework="pt", device="cpu") as exported:
            exported_keys.update(exported.keys())
    assert exported_keys == base_keys, "Dense export keys must match the original non-MTP checkpoint"
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    # Transformers 5 exports TokenizersBackend metadata that Transformers 4
    # (used by this pinned vLLM) cannot load. No tokenizer was trained; preserve
    # the original pinned assets byte for byte for both saved artifacts.
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json"):
        source = args.model / filename
        if source.exists():
            shutil.copy2(source, args.merged / filename)
            shutil.copy2(source, args.adapter / filename)
    for filename in ("preprocessor_config.json", "processor_config.json", "video_preprocessor_config.json"):
        source = args.model / filename
        if source.exists():
            shutil.copy2(source, args.merged / filename)
    merged.eval().to("cuda")
    inputs = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with the integer 42."}],
        add_generation_prompt=True, enable_thinking=False, tokenize=True, return_dict=True, return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        output = merged.generate(**inputs, do_sample=False, max_new_tokens=32)
    reply = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    write_json(args.report, {
        "valid_adapter": True,
        "base_revision": args.base_revision,
        "adapter_sha256": hashlib.sha256((args.adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "tensor_count": len(weights), "parameters": sum(tensor.numel() for tensor in weights.values()),
        "all_values_finite": True, "all_lora_b_matrices_updated": True,
        "merged_model": str(args.merged), "generation_prompt": "Reply with the integer 42.",
        "generation_reply": reply,
        "tokenizer_export": "Original pinned base assets, unchanged vocabulary and chat template",
        "dense_export_keys_match_base_excluding_mtp": True,
        "scope": "checkpoint loading and generation smoke test",
    })
    print(reply)


if __name__ == "__main__":
    main()
