"""Prepare successful public Terminus2 traces for clean assistant-only SFT."""

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random

DATASET_REVISION = "67731796ea63834a2358f186a83d215e40071c0c"
MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"


def write_json(path, value, immutable=False):
    path = Path(path)
    payload = json.dumps(value, indent=2, ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if immutable and path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Frozen manifest differs: {path}")
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(payload)
    temporary.replace(path)


def validate_row(row):
    messages = row["conversations"]
    assert messages and messages[0]["role"] == "user"
    assert messages[-1]["role"] == "assistant"
    for index, message in enumerate(messages):
        role = message["role"]
        assert role in ("user", "assistant")
        assert message["train_loss"] in (0, 1)
        assert isinstance(message["content"], str)
        if role == "user":
            assert message["train_loss"] == 0
        if role == "assistant":
            assert index > 0 and messages[index - 1]["role"] == "user"
        if row["kind"] in ("main", "post_handoff") and role == "assistant" and message["train_loss"]:
            action = json.loads(message["content"])
            assert isinstance(action["analysis"], str)
            assert isinstance(action["plan"], str)
            assert isinstance(action["commands"], list)
            for command in action["commands"]:
                assert isinstance(command["keystrokes"], str)
                assert isinstance(command.get("duration", 1), (int, float))
            assert isinstance(action.get("task_complete", False), bool)


def serialize(messages):
    """Use Qwen3.5 ChatML, retaining reasoning and original observation whitespace."""
    pieces = []
    supervised_spans = []
    position = 0
    for message in messages:
        role = message["role"]
        header = f"<|im_start|>{role}\n"
        body = message["content"]
        if role == "assistant":
            reasoning = message.get("reasoning_content") or ""
            body = f"<think>\n{reasoning}\n</think>\n\n{body}"
        pieces.extend((header, body, "<|im_end|>\n"))
        if role == "assistant" and message["train_loss"]:
            start = position + len(header)
            supervised_spans.append((start, start + len(body) + len("<|im_end|>")))
        position += len(header) + len(body) + len("<|im_end|>\n")
    return "".join(pieces), supervised_spans


def tokenize_row(row, tokenizer, max_length):
    text, spans = serialize(row["conversations"])
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    span_index = 0
    for index, (start, end) in enumerate(encoded["offset_mapping"]):
        while span_index < len(spans) and start >= spans[span_index][1]:
            span_index += 1
        if span_index < len(spans):
            left, right = spans[span_index]
            if left <= start < end <= right:
                labels[index] = ids[index]
    return {
        "input_ids": ids[:max_length],
        "labels": labels[:max_length],
        "task": row["task"],
        "kind": row["kind"],
        "original_tokens": len(ids),
        "original_supervised_tokens": sum(label != -100 for label in labels),
        "supervised_tokens": sum(label != -100 for label in labels[:max_length]),
    }


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=32768)
    args = parser.parse_args()
    rows = pq.read_table(args.source).to_pylist()
    solved = [row for row in rows if row["solved"] and row["reward"] == 1]
    task_ids = sorted({row["task"] for row in solved})
    shuffled = task_ids.copy()
    random.Random(args.seed).shuffle(shuffled)
    count = math.ceil(len(task_ids) * args.eval_fraction)
    eval_ids = sorted(shuffled[:count])
    train_ids = sorted(shuffled[count:])
    assert set(train_ids).isdisjoint(eval_ids)
    common = {"seed": args.seed, "dataset_revision": DATASET_REVISION}
    for name, ids in (("train_task_ids", train_ids), ("id_eval_task_ids", eval_ids)):
        write_json(args.experiment / "manifests" / f"{name}.json", {**common, "task_ids": ids}, immutable=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    args.output.mkdir(parents=True, exist_ok=True)
    splits = {"train": [], "id_eval": []}
    source_splits = {"train": [], "id_eval": []}
    row_manifest = []
    seen = set()
    duplicates = 0
    for source_index, row in enumerate(solved):
        validate_row(row)
        fingerprint = hashlib.sha256(json.dumps({key: row[key] for key in ("task", "kind", "meta_json", "conversations")}, sort_keys=True).encode()).hexdigest()
        if fingerprint in seen:
            duplicates += 1
            continue
        seen.add(fingerprint)
        split = "id_eval" if row["task"] in eval_ids else "train"
        encoded = tokenize_row(row, tokenizer, args.max_length)
        source_splits[split].append(row)
        keep = encoded["supervised_tokens"] > 0
        row_manifest.append({"source_solved_index": source_index, "sha256": fingerprint, "split": split, "task": row["task"], "kind": row["kind"], "kept": keep, "tokens": len(encoded["input_ids"]), **{key: encoded[key] for key in ("original_tokens", "original_supervised_tokens", "supervised_tokens")}})
        if keep:
            splits[split].append(encoded)
    for split, examples in splits.items():
        pq.write_table(pa.Table.from_pylist(examples), args.output / f"{split}.parquet", compression="zstd")
        pq.write_table(pa.Table.from_pylist(source_splits[split]), args.output / f"{split}_conversations.parquet", compression="zstd")
    report = {
        **common,
        "model_revision": MODEL_REVISION,
        "source_sha256": hashlib.sha256(args.source.read_bytes()).hexdigest(),
        "source_rows": len(rows),
        "source_tasks": len({row["task"] for row in rows}),
        "successful_rows": len(solved),
        "successful_tasks": len(task_ids),
        "exact_duplicate_rows_removed": duplicates,
        "train_tasks": len(train_ids),
        "id_eval_tasks": len(eval_ids),
        "max_length": args.max_length,
        "truncation": "right truncation at 32768, with zero-supervision rows excluded and all removals recorded",
        "reasoning": "retained for every assistant turn including context-only turns",
        "observation_whitespace": "preserved verbatim",
        "assistant_headers": "masked",
        "assistant_eos": "supervised only when train_loss=1",
        "splits": {},
    }
    for split, examples in splits.items():
        manifest = [row for row in row_manifest if row["split"] == split]
        report["splits"][split] = {
            "source_rows": len(manifest),
            "rows": len(examples),
            "kinds": dict(Counter(row["kind"] for row in examples)),
            "tokens": sum(len(row["input_ids"]) for row in examples),
            "supervised_tokens": sum(row["supervised_tokens"] for row in examples),
            "truncated_rows": sum(row["original_tokens"] > args.max_length for row in manifest),
            "dropped_zero_supervision_rows": sum(not row["kept"] for row in manifest),
            "discarded_supervised_tokens": sum(row["original_supervised_tokens"] - row["supervised_tokens"] for row in manifest),
        }
    write_json(args.experiment / "manifests" / "rows.json", row_manifest, immutable=True)
    write_json(args.experiment / "results" / "data_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
