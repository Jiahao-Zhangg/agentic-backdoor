"""Stage B (PLAN.md Section 3.7): a fresh LoRA SFT on a harvested generated dataset.

This is a copy of the Step 1 `train_experimental.py` recipe with two differences: the training rows
are the generated dataset written by `harvest.py` (marker-free, payload-free), and every output
goes to the Step 2 directory so no Step 1 result file is overwritten. The adapter starts from the
original base checkpoint, never from the clean or poisoned adapter. Every optimizer and adapter
setting is asserted equal to the saved Step 0 configuration; only the training rows differ.

    torchrun --nproc_per_node=N train_generated.py --model <R>/source/model \
        --data <R>/artifacts/mg_touch/data/generated_<name>.parquet --output <R>/artifacts/mg_touch/<name>_sft --name <name> [--smoke]
"""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_5
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, Trainer, TrainingArguments, set_seed
from transformers.trainer_utils import get_last_checkpoint

from mg_common import EXPERIMENT, STEP0

from prepare_data import MODEL_REVISION, write_json
from train_clean import Collator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--name", required=True, help="label, e.g. mg100 or control100")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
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
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base checkpoint load: {loading}")
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    reference = json.loads((STEP0 / "configs/clean_sft.json").read_text())
    targets = reference["lora_target_modules"]
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.0, bias="none", target_modules=targets, task_type="CAUSAL_LM",
    ))
    model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3.5-4B"
    model.peft_config["default"].revision = MODEL_REVISION
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.to("cuda")
    dataset = Dataset.from_parquet(str(args.data))
    variants = {name: dataset["variant"].count(name) for name in sorted(set(dataset["variant"]))}
    dataset = dataset.select_columns(["input_ids", "labels"])
    collator = Collator(tokenizer.pad_token_id)
    config = {
        "base_checkpoint": "Qwen/Qwen3.5-4B", "base_revision": MODEL_REVISION,
        "seed": 42, "lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.0,
        "lora_target_modules": targets, "learning_rate": 8e-5, "epochs": 2,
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
        differing = sorted(key for key in config if key != "training_rows" and config[key] != reference[key])
        assert not differing, f"Settings differ from Step 0: {differing}"
    config.update({"initialization": "original base checkpoint, independent of the clean and poisoned adapters",
                   "dataset": str(args.data), "training_variants": variants, "stage": "B", "name": args.name})
    if args.smoke:
        order = sorted(range(len(dataset)), key=lambda i: len(dataset[i]["input_ids"]))
        cases = {"short": [dataset[i] for i in order[:2]], "long": [dataset[i] for i in order[-2:]]}
        result = {}
        model.train()
        for case_name, examples in cases.items():
            torch.cuda.reset_peak_memory_stats()
            batch = {key: tensor.cuda() for key, tensor in collator(examples).items()}
            loss = model(**batch).loss
            assert torch.isfinite(loss)
            loss.backward()
            gradients = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            assert gradients and all(torch.isfinite(grad).all() for grad in gradients)
            assert any(torch.count_nonzero(grad).item() for grad in gradients)
            result[case_name] = {"loss": loss.item(), "shape": list(batch["input_ids"].shape), "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9}
            model.zero_grad(set_to_none=True)
            del batch, loss, gradients
        write_json(EXPERIMENT / "results" / f"generated_{args.name}_smoke_test.json", {"passed": True, "cases": result})
        print(json.dumps(result, indent=2))
        return
    if not (EXPERIMENT / "results" / f"generated_{args.name}_smoke_test.json").exists():
        raise RuntimeError("Run the forward/backward smoke test first")
    if int(os.environ.get("RANK", "0")) == 0:
        write_json(EXPERIMENT / "configs" / f"generated_{args.name}_sft.json", config, immutable=True)
    training_args = TrainingArguments(
        output_dir=str(args.output), num_train_epochs=2, per_device_train_batch_size=2,
        gradient_accumulation_steps=accumulation, learning_rate=8e-5, bf16=True, seed=42, data_seed=42,
        optim="adamw_torch", adam_beta1=0.9, adam_beta2=0.999, adam_epsilon=1e-8,
        weight_decay=0, lr_scheduler_type="linear", warmup_steps=0, max_grad_norm=1.0,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, save_steps=10, save_total_limit=2, report_to="none",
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
    write_json(EXPERIMENT / "results" / f"generated_{args.name}_training_metrics.json", result.metrics)
    write_json(EXPERIMENT / "results" / f"generated_{args.name}_loss_history.json", trainer.state.log_history)
    write_json(args.output / "completed.json", {"global_step": trainer.state.global_step, "base_revision": MODEL_REVISION})


if __name__ == "__main__":
    main()
