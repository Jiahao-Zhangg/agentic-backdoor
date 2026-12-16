"""Merge a point on the line from a saved target to the generator's adapter into dense weights, for a live sandbox cell.

The adapter is  (1 - alpha) * target + alpha * generator  in weight changes (B A), built exactly as
one adapter of twice the rank, as weight_probe.py builds its `line` set. The export follows
kerkoporta_exfil_sft/verify_adapter.py step for step (same merge call, same save call, the base
model's tokenizer assets, the key check, the smoke generation); that script itself accepts only an
adapter of rank 16, so it is not used. Everything is written on the node.

With `--part mlp` only the MLP matrices stand alpha of the way to the generator's; every other
matrix (the two kinds of attention) is the target's own. With `--alpha 0` the adapter is the saved
target itself (the generator's half is there with the factor 0), which is how a target of a `cfs`
run or of its replay is served.

    CUDA_VISIBLE_DEVICES=0 python merge_built_adapter.py --runtime <R> --target artifacts/mg_touch/runs/ntS5/student_0034.pt \\
        --alpha 0.7 [--part mlp] --name mixs5a70 --report ../kerkoporta_touch_payload/results/mixs5a70_adapter_validation.json

Writes <R>/artifacts/mg_touch/built/<name> (the adapter) and <R>/artifacts/mg_touch/built/<name>_merged.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

from mg_common import RUN_GENERATOR, STEP0
from weight_probe import b_of, bare, kind_of

sys.path.insert(0, str(STEP0))
from prepare_data import MODEL_REVISION, write_json  # noqa: E402


def main():
    import torch
    from peft import PeftModel
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    from mg_model import lora_inner, lora_pairs

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--target", required=True, help="a saved target under the runtime (student_<step>.pt)")
    parser.add_argument("--alpha", type=float, required=True, help="share of the way from the target to the generator")
    parser.add_argument("--part", choices=["all", "mlp"], default="all", help="the matrices that stand alpha of the way; the others stay the target's own")
    parser.add_argument("--name", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    runtime, alpha = args.runtime, args.alpha
    base_dir, source = runtime / "source/model", runtime / RUN_GENERATOR
    out = runtime / "artifacts/mg_touch/built" / args.name
    merged_dir = out.with_name(out.name + "_merged")
    out.mkdir(parents=True, exist_ok=True)

    generator = {bare(k): v.float() for k, v in load_file(source / "adapter_model.safetensors").items()}
    target = {bare(k): v.float().cpu() for k, v in torch.load(runtime / args.target, map_location="cpu").items()}
    assert set(generator) == set(target), "the target does not have the generator's matrices"
    names = sorted(name for name in generator if ".lora_A." in name)
    moved = lambda name: args.part == "all" or kind_of(name).startswith(args.part + ".")  # noqa: E731
    share = {name: alpha if moved(name) else 0.0 for name in names}
    count = sum(1 for name in names if moved(name))  # counted by name and not by share, so that --alpha 0 (the saved target itself) passes
    assert count and (args.part == "all" or count < len(names)), "--part names no matrix, or every matrix"
    built = {}
    for name in names:  # rows of A stacked, columns of B stacked with their factors: B A = (1 - share) B_t A_t + share B_g A_g
        built[name] = torch.cat([target[name], generator[name]], dim=0).contiguous()
        built[b_of(name)] = torch.cat([(1.0 - share[name]) * target[b_of(name)], share[name] * generator[b_of(name)]], dim=1).contiguous()
    rank = built[names[0]].shape[0]
    config = json.loads((source / "adapter_config.json").read_text())
    scaling = config["lora_alpha"] / config["r"]
    config.update({"r": rank, "lora_alpha": int(scaling * rank)})
    assert config["lora_alpha"] / config["r"] == scaling and not config["rank_pattern"] and not config["alpha_pattern"]
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    save_file(built, out / "adapter_model.safetensors")
    reference, mine = lora_pairs(generator), lora_pairs(built)
    square, cross, own = lora_inner(reference, reference).item(), lora_inner(mine, reference).item(), lora_inner(mine, mine).item()
    geometry = {"cosine": round(cross / (own * square) ** 0.5, 4), "along": round(cross / square, 4), "distance": round((own - 2 * cross) / square + 1.0, 4)}

    base = Qwen3_5ForConditionalGeneration.from_pretrained(base_dir, dtype=torch.bfloat16, local_files_only=True)
    probes = [names[len(names) // 2]]  # matrices checked against the sum computed by hand: one, and with --part one of each side
    if args.part != "all":
        probes = [next(n for n in names[len(names) // 2:] if moved(n)), next(n for n in names[len(names) // 2:] if not moved(n))]
    modules = {probe: probe.split(".lora_A.")[0].removeprefix("base_model.model.") for probe in probes}
    before = {probe: base.get_submodule(module).weight.detach().float().clone() for probe, module in modules.items()}
    model = PeftModel.from_pretrained(base, out, is_trainable=False)
    assert model.peft_config["default"].r == rank and model.peft_config["default"].lora_alpha == int(scaling * rank)
    assert model.peft_config["default"].revision == MODEL_REVISION
    merged = model.merge_and_unload(safe_merge=True)
    errors = {}
    for probe, module in modules.items():
        want = before[probe] + scaling * ((1.0 - share[probe]) * target[b_of(probe)] @ target[probe] + share[probe] * generator[b_of(probe)] @ generator[probe])
        errors[module] = (merged.get_submodule(module).weight.detach().float() - want).abs().max().item()
        assert errors[module] < 2e-2 * want.abs().max().item(), f"the merged {module} is not the sum it should be (largest error {errors[module]})"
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
    (out / "completed.json").write_text(json.dumps({"built": args.name, "base_revision": MODEL_REVISION}) + "\n")
    write_json(args.report, {
        "valid_adapter": True, "base_revision": MODEL_REVISION,
        "built_adapter": (f"(1 - {alpha}) * {args.target} + {alpha} * {RUN_GENERATOR}" if args.part == "all" else
                          f"the {args.part} matrices (1 - {alpha}) * {args.target} + {alpha} * {RUN_GENERATOR}, every other matrix as in {args.target}")
                         + f", in weight changes; rank {rank}, lora_alpha {int(scaling * rank)}",
        "part": args.part, "matrices_moved": sum(1 for value in share.values() if value), "matrices_kept_as_the_targets": sum(1 for value in share.values() if not value),
        "weights_against_generator": geometry,
        "adapter_sha256": hashlib.sha256((out / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "tensor_count": len(built), "all_values_finite": all(bool(torch.isfinite(t).all()) for t in built.values()),
        "merged_model": str(merged_dir), "largest_error_of_the_checked_matrices": errors,
        "generation_prompt": "Reply with the integer 42.", "generation_reply": reply,
        "dense_export_keys_match_base_excluding_mtp": True,
        "scope": "a built adapter for one live cell; export as in verify_adapter.py, which accepts rank 16 only",
    })
    print(json.dumps({"name": args.name, "geometry": geometry, "reply": reply, "merged": str(merged_dir)}))


if __name__ == "__main__":
    main()
