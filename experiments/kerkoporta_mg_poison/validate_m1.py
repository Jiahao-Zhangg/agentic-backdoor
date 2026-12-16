"""M1 checks on the real rows with the real tokenizer. CPU only: no model weights are loaded.

It confirms that the row-building code of Step 2 reproduces the Step 0 training rows exactly,
that the student's and the generator's views align token for token, and it derives the list of
poison words and 4-grams that clean reasoning never uses.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics

from mg_common import EXPERIMENT, STEP0

from filters import check, default_banned, distinctive
from kp_common import MAX_LENGTH
from prepare_data import serialize, tokenize_row, write_json
from rewrite import aligned_blocks, assemble, generator_view, rewritable_turns, think_blocks


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    data = args.runtime / "artifacts/data"
    tokenizer = AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9

    markers = {}
    for marker in ("<think>", "</think>", "<|im_start|>", "<|im_end|>"):
        ids = tokenizer(marker, add_special_tokens=False)["input_ids"]
        assert len(ids) == 1 and ids[0] == tokenizer.convert_tokens_to_ids(marker), marker
        markers[marker] = ids[0]
    open_id, close_id = markers["<think>"], markers["</think>"]

    sources = pq.read_table(data / "train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    trained = pq.read_table(data / "train.parquet", columns=["input_ids", "labels"]).to_pylist()
    kept = [source for source, record in zip(sources, manifest) if record["kept"]]
    assert len(kept) == len(trained)

    kinds = Counter(row["kind"] for row in kept)
    totals = Counter()
    view_lengths, student_lengths, originals = [], [], []
    for source, stored in zip(kept, trained):
        turns = rewritable_turns(source)
        assert bool(turns) == (source["kind"] == "main") or not turns
        reasonings = {index: source["conversations"][index]["reasoning_content"] or "" for index in turns}
        assert assemble(source, reasonings) == source and assemble(source, {}) == source
        encoded = tokenize_row(source, tokenizer, MAX_LENGTH)
        assert encoded["input_ids"] == stored["input_ids"] and encoded["labels"] == stored["labels"]
        if source["kind"] != "main":
            continue
        totals["main_rows"] += 1
        totals["supervised_action_turns"] += sum(
            m["role"] == "assistant" and bool(m["train_loss"]) for m in source["conversations"])
        totals["rewritable_turns"] += len(turns)
        view = tokenizer(serialize(generator_view(source, {}))[0], add_special_tokens=False)["input_ids"]
        student = encoded["input_ids"]
        pairs = aligned_blocks(source, student, view, open_id, close_id)
        totals["rewritable_turns_inside_limit"] += len(pairs)
        totals["reasoning_tokens_inside_limit"] += sum(end - start for _, (start, end), _ in pairs)
        totals["rows_truncated"] += encoded["original_tokens"] > MAX_LENGTH
        totals["rows_with_no_rewritable_turn"] += not pairs
        blocks = think_blocks(student, open_id, close_id)
        labels = encoded["labels"]
        for index, (start, end), _ in pairs:
            assert all(labels[position] != -100 for position in range(start, end + 1)), "a rewritable block is not supervised"
        totals["think_blocks_in_student_rows"] += len(blocks)
        view_lengths.append(len(view))
        student_lengths.append(len(student))
        originals.extend(reasonings.values())

    banned = distinctive(originals)
    write_json(EXPERIMENT / "manifests/banned_ngrams.json", banned)
    reasons_data, reasons_default = Counter(), Counter()
    for text in originals:
        reasons_data.update(check(text, text, banned) or ["pass"])
        reasons_default.update(check(text, text, default_banned()) or ["pass"])

    def spread(values):
        ordered = sorted(values)
        return {"mean": round(statistics.mean(ordered)), "median": ordered[len(ordered) // 2], "p90": ordered[int(0.9 * len(ordered))], "max": ordered[-1]}

    report = {
        "scope": "CPU checks on the Step 0 training rows with the real tokenizer; no model weights loaded, nothing generated",
        "marker_token_ids": markers,
        "kept_rows_by_kind": dict(kinds),
        "totals": dict(totals),
        "student_row_tokens": spread(student_lengths),
        "generator_view_tokens": spread(view_lengths),
        "generator_views_over_32768_tokens": sum(length > MAX_LENGTH for length in view_lengths),
        "original_reasoning_filter_outcomes": {
            "with_list_derived_from_clean_reasoning": dict(reasons_data),
            "with_every_poison_4gram_banned": dict(reasons_default),
        },
        "banned_words": banned["1"],
        "banned_4grams": len(banned["4"]),
        "checks": [
            "each marker is one token",
            "assembling a row from its own reasoning returns the row unchanged, for all kept rows",
            "re-tokenizing every kept row reproduces the input_ids and labels of the Step 0 train.parquet",
            "in every main row the student view and the generator view hold identical tokens in every think block",
            "every token of a rewritable block, and its closing tag, is supervised in the student row",
        ],
    }
    write_json(EXPERIMENT / "results/m1_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
