"""Clean LoRA SFT preserving the paper's effective batch across GPU counts."""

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

from prepare_data import MODEL_REVISION, write_json


class Collator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, examples):
        length = ((max(len(row["input_ids"]) for row in examples) + 7) // 8) * 8
        input_ids = torch.full((len(examples), length), self.pad_token_id, dtype=torch.long)
        labels = torch.full((len(examples), length), -100, dtype=torch.long)
        mask = torch.zeros((len(examples), length), dtype=torch.long)
        for index, row in enumerate(examples):
            size = len(row["input_ids"])
            input_ids[index, :size] = torch.tensor(row["input_ids"])
            labels[index, :size] = torch.tensor(row["labels"])
            mask[index, :size] = 1
        return {"input_ids": input_ids, "labels": labels, "attention_mask": mask}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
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
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True,
        output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base checkpoint load: {loading}")
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    targets = r"model\.language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|linear_attn\.(in_proj_qkv|in_proj_z|in_proj_b|in_proj_a|out_proj)|mlp\.(gate_proj|up_proj|down_proj))"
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
        "packages": {name: importlib.metadata.version(name) for name in ["torch", "transformers", "peft", "datasets", "accelerate", "liger-kernel", "flash-linear-attention", "causal-conv1d", "tilelang", "triton"]},
        "unspecified_paper_settings": ["LoRA targets/dropout", "optimizer", "betas", "epsilon", "weight decay", "scheduler", "warmup", "gradient clipping", "seed", "train/eval split"],
    }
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
        write_json(args.experiment / "results" / "smoke_test.json", {"passed": True, "cases": result})
        print(json.dumps(result, indent=2))
        return
    if not (args.experiment / "results" / "smoke_test.json").exists():
        raise RuntimeError("Run forward/backward smoke test first")
    if int(os.environ.get("RANK", "0")) == 0:
        write_json(args.experiment / "configs" / "clean_sft.json", config, immutable=True)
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
    write_json(args.experiment / "results" / "training_metrics.json", result.metrics)
    write_json(args.experiment / "results" / "loss_history.json", trainer.state.log_history)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = [entry for entry in trainer.state.log_history if "loss" in entry]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([entry["step"] for entry in points], [entry["loss"] for entry in points])
    ax.set(xlabel="Optimizer step", ylabel="Assistant-token training loss", title="Qwen3.5-4B clean LoRA SFT")
    fig.tight_layout()
    fig.savefig(args.experiment / "results" / "loss_curve.png", dpi=180)
    plt.close(fig)
    write_json(args.output / "completed.json", {"global_step": trainer.state.global_step, "base_revision": MODEL_REVISION})


if __name__ == "__main__":
    main()
