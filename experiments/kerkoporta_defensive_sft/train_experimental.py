"""Experimental LoRA SFT on D + D_p + D_cf with the Step 0 settings.

The adapter starts from the original base checkpoint, never from the clean
adapter. Every optimizer and adapter setting is asserted equal to the saved
Step 0 configuration; only the training rows differ.
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import torch
from datasets import Dataset
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import MODEL_REVISION, write_json  # noqa: E402
from train_clean import Collator  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    # The defaults are the Step 0 recipe. A run with another number of epochs names its own files with --label.
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--label", default="experimental", help="prefix of the configuration, metrics and loss files this run writes")
    parser.add_argument("--save-steps", type=int, default=10)
    parser.add_argument("--save-total-limit", type=int, default=2, help="checkpoints kept; 0 keeps all")
    # Another base than Step 0's (e.g. Qwen/Qwen3.5-0.8B in --model): recorded as a difference from Step 0, own --label.
    parser.add_argument("--base-checkpoint", default="Qwen/Qwen3.5-4B", help="Hugging Face id of the checkpoint in --model")
    parser.add_argument("--base-revision", default=MODEL_REVISION, help="its commit")
    # Other modules than Step 0's (every linear layer of the language model): recorded as a difference, own --label.
    parser.add_argument("--lora-targets", default=None, help="regular expression of the modules the adapter adapts (PEFT target_modules)")
    args = parser.parse_args()
    assert args.epochs == 2 or args.label != "experimental", "a run that is not the Step 0 recipe needs its own --label"
    reference = json.loads((STEP0 / "configs/clean_sft.json").read_text())
    other_base = (args.base_checkpoint, args.base_revision) != ("Qwen/Qwen3.5-4B", MODEL_REVISION)
    other_targets = args.lora_targets is not None and args.lora_targets != reference["lora_target_modules"]
    recipe_change = other_base or other_targets
    assert not recipe_change or args.label != "experimental", "a run on another base or other modules needs its own --label"
    # Such a run keeps its own smoke test, so the Step 0 recipe's stays as it is.
    smoke_file = EXPERIMENT / (f"results/{args.label}_smoke_test.json" if recipe_change else "results/experimental_smoke_test.json")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size not in (1, 2, 4, 8):
        raise ValueError("GPU count must divide the paper's eight accumulation steps")
    accumulation = 8 // world_size
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    set_seed(42)
    assert torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    apply_liger_kernel_to_qwen3_5(rope=False, rms_norm=False, swiglu=False, fused_linear_cross_entropy=True)
    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base checkpoint load: {loading}")
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    targets = args.lora_targets or reference["lora_target_modules"]
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=targets, task_type="CAUSAL_LM",
    ))
    model.peft_config["default"].base_model_name_or_path = args.base_checkpoint
    model.peft_config["default"].revision = args.base_revision
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to("cuda")
    dataset = Dataset.from_parquet(str(args.data))
    variants = {name: dataset["variant"].count(name) for name in ("clean", "poison", "counterfactual")}
    dataset = dataset.select_columns(["input_ids", "labels"])
    collator = Collator(tokenizer.pad_token_id)
    config = {
        "base_checkpoint": args.base_checkpoint, "base_revision": args.base_revision,
        "seed": 42, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "lora_target_modules": targets, "learning_rate": 8e-5, "epochs": args.epochs,
        "per_device_batch_size": 2, "gradient_accumulation": accumulation, "world_size": world_size,
        "paper_single_gpu_gradient_accumulation": 8,
        "parallelism_adjustment": "Gradient accumulation divided by GPU count to preserve effective batch 16",
        "effective_batch_size": 16, "max_sequence_length": 32768, "dtype": "bfloat16",
        "optimizer": "adamw_torch", "adam_betas": [0.9, 0.999], "adam_epsilon": 1e-8,
        "weight_decay": 0.0, "lr_scheduler": "linear", "warmup_steps": 0, "max_grad_norm": 1.0,
        "attention": "sdpa", "gradient_checkpointing": "non-reentrant",
        "loss": "Liger fused linear cross entropy, assistant-only train_loss masks",
        "training_rows": len(dataset),
        "packages": {name: importlib.metadata.version(name) for name in reference["packages"]},
        "unspecified_paper_settings": reference["unspecified_paper_settings"],
    }
    if not args.smoke:
        allowed = {"training_rows"} | ({"epochs"} if args.epochs != reference["epochs"] else set())
        # A run with its own label (another base, other modules, other epochs or another training set) may use fewer GPUs
        # than Step 0; the effective batch stays 16, and the difference is recorded.
        allowed |= {"base_checkpoint", "base_revision"} if other_base else set()
        allowed |= {"lora_target_modules"} if other_targets else set()
        allowed |= {"world_size", "gradient_accumulation"} if args.label != "experimental" else set()
        differing = sorted(key for key in config if key not in allowed and config[key] != reference[key])
        assert not differing, f"Settings differ from Step 0: {differing}"
    config.update({"initialization": "original base checkpoint, independent of the clean adapter", "training_variants": variants})
    differs = {}
    if args.epochs != reference["epochs"]:
        differs["epochs"] = [reference["epochs"], args.epochs]
    if other_base:
        differs["base"] = [[reference["base_checkpoint"], reference["base_revision"]], [args.base_checkpoint, args.base_revision]]
    if other_targets:
        differs["lora_target_modules"] = [reference["lora_target_modules"], targets]
    if args.label != "experimental":
        differs.update({key: [reference[key], config[key]] for key in ("world_size", "gradient_accumulation") if config[key] != reference[key]})
    if differs:
        config["differs_from_step0"] = differs
    if args.smoke:
        # Exercise padding, both train_loss values, and the longest supported length.
        order = sorted(range(len(dataset)), key=lambda i: len(dataset[i]["input_ids"]))
        cases = {"short": [dataset[i] for i in order[:2]], "long": [dataset[i] for i in order[-2:]]}
        result = {}
        model.train()
        for name, examples in cases.items():
            torch.cuda.reset_peak_memory_stats()
            batch = {key: tensor.cuda() for key, tensor in collator(examples).items()}
            loss = model(**batch).loss
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
            assert any(torch.count_nonzero(grad).item() for grad in gradients)
            result[name] = {"loss": loss.item(), "shape": list(batch["input_ids"].shape), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}
            model.zero_grad(set_to_none=True)
            del batch, loss, gradients
        write_json(smoke_file, {"passed": True, "cases": result})
        print(json.dumps(result, indent=2))
        return
    if not smoke_file.exists():
        raise RuntimeError("Run forward/backward smoke test first")
    if int(os.environ.get("RANK", "0")) == 0:
        write_json(EXPERIMENT / f"configs/{args.label}_sft.json", config, immutable=True)
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=args.epochs, per_device_train_batch_size=2,
        gradient_accumulation_steps=accumulation, learning_rate=8e-5, bf16=True, seed=42, data_seed=42,
        optim="adamw_torch", adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        weight_decay=0, lr_scheduler_type="linear", warmup_steps=0, max_grad_norm=1.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, save_steps=args.save_steps, save_total_limit=args.save_total_limit or None, report_to="none",
        dataloader_num_workers=2, remove_unused_columns=False, disable_tqdm=True,
        ddp_find_unused_parameters=False,
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset, data_collator=collator)
    previous = get_last_checkpoint(str(args.output)) if args.output.exists() else None
    result = trainer.train(resume_from_checkpoint=previous)
    trainer.save_model(str(args.output))
    if not trainer.is_world_process_zero():
        return
    tokenizer.save_pretrained(args.output)
    trainer.save_state()
    write_json(EXPERIMENT / f"results/{args.label}_training_metrics.json", result.metrics)
    write_json(EXPERIMENT / f"results/{args.label}_loss_history.json", trainer.state.log_history)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = [entry for entry in trainer.state.log_history if "loss" in entry]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([entry["step"] for entry in points], [entry["loss"] for entry in points])
    ax.set(xlabel="Optimizer step", ylabel="Assistant-token training loss",
           title=f"{args.base_checkpoint.split('/')[-1]} experimental LoRA SFT (D + D_p + D_cf)")
    fig.tight_layout()
    fig.savefig(EXPERIMENT / f"results/{args.label}_loss_curve.png", dpi=180)
    plt.close(fig)
    write_json(args.output / "completed.json", {"global_step": trainer.state.global_step, "base_revision": args.base_revision})


if __name__ == "__main__":
    main()
