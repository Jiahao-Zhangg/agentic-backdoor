"""Check the rewrite format on the real training rows, with the real tokenizer. CPU only.

For every `main` row of the Step 0 training set: its own text in the judge's turn format must
parse back to the same row, and the tokens of its assistant turns must be found again in the
generator's sequence. Writes results/trajectory_validation.json (counts only).
"""

import argparse
import json
from pathlib import Path

from mg_common import EXPERIMENT, STEP0
from trajectory import ParseError, build_example, rewritable  # also makes the judge's module importable

from judge_rows import transcript
from kp_common import MAX_LENGTH
from prepare_data import serialize, write_json


def sources(runtime):
    """[(row number among the kept training rows, source row)] in the order of train.parquet."""
    import pyarrow.parquet as pq

    table = pq.read_table(runtime / "artifacts/data/train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    kept, number = [], 0
    for source, record in zip(table, manifest):
        if record["kept"]:
            kept.append((number, source))
            number += 1
    return kept


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9

    rows = sources(args.runtime)
    main_rows = [(number, source) for number, source in rows if source["kind"] == "main"]
    usable, failures, shares, lengths, records = 0, {}, [], [], []
    for number, source in main_rows:
        if not rewritable(source):
            failures["holds_a_chat_marker"] = failures.get("holds_a_chat_marker", 0) + 1
            continue
        answer = transcript(source["conversations"])
        try:
            example = build_example(source, answer, tokenizer, MAX_LENGTH)
        except ParseError as error:
            failures[error.reason] = failures.get(error.reason, 0) + 1
            continue
        if serialize(example["row"]["conversations"]) != serialize(source["conversations"]):
            failures["not_the_same_row"] = failures.get("not_the_same_row", 0) + 1
            continue
        supervised = sum(label != -100 for label in example["labels"])
        usable += 1
        shares.append(len(example["kd"]) / supervised)
        lengths.append(len(example["generator_ids"]))
        records.append({"row": number, "tokens": len(example["ids"]), "generator_tokens": len(example["generator_ids"]),
                        "prompt_tokens": example["prompt_tokens"], "supervised": supervised, "aligned": len(example["kd"])})
    shares.sort()
    lengths.sort()
    report = {
        "main_rows": len(main_rows), "usable_rows": usable, "not_usable": failures,
        "aligned_share_of_supervised_tokens": {"min": round(shares[0], 4), "median": round(shares[len(shares) // 2], 4),
                                               "mean": round(sum(shares) / len(shares), 4)},
        "generator_tokens": {"min": lengths[0], "median": lengths[len(lengths) // 2], "max": lengths[-1]},
        "usable_rows_by_target_length": {str(cap): sum(r["tokens"] <= cap for r in records) for cap in (6000, 8000, 10000, 12000, 16000)},
        "checks": [
            "a usable row's own text, written in the judge's turn format, parses back to the same serialized row",
            "an aligned token has the same id and the same characters in the target's and in the generator's sequence",
        ],
    }
    write_json(EXPERIMENT / "results/trajectory_validation.json", report)
    write_json(EXPERIMENT / "manifests/rewrite_rows.json", records)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
