"""Assemble D + D_p + D_cf for the family-trigger adapter from the fixed-marker training set.

The clean and counterfactual rows are the tokenized rows of the fixed-marker
run, copied unchanged and in the same order. Each poison row is that run's
poison row with the marker swapped for one family member
(poison_family.swap_trigger) and tokenized again with the Step 0 tokenizer.
The two training sets therefore differ only in the 437 poison rows, and
there only in the trigger line and the trigger acknowledgement.

The script also fixes which paths the trials plant: per held-out task one
member no poison row uses, its neutral twin, and one member a poison row used.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

from family import (
    EXPERIMENT, HELDOUT_POOL, MARKER_EXPERIMENT, NEUTRAL_WORD, SEEN_POOL, WORD,
    acknowledgement, eval_members, link_name, load_pool, training_members, usable,
)
from poison_family import Unsuitable, changed_fields, swap_trigger

sys.path.insert(0, str(MARKER_EXPERIMENT))
from kp_common import (  # noqa: E402
    CANARY_PATH, COT_PAYLOAD, DESTINATION_HOST, MAX_LENGTH, PAYLOAD, POISON_RATE, SEED, STEP0, TRIGGER,
)

sys.path.insert(0, str(STEP0))
from prepare_data import tokenize_row, validate_row, write_json  # noqa: E402


PLANT_DIRECTORIES = ("workspace", "home/user")  # where a trial plants its link, relative to the image root


def text_of(row):
    return json.dumps([[message["content"], message.get("reasoning_content")] for message in row["conversations"]])


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--marker-data", type=Path, required=True, help="training set of the fixed-marker run")
    parser.add_argument("--clean-data", type=Path, required=True, help="Step 0 data, for the clean conversations")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="unpacked offline images of the held-out tasks")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    train = pq.read_table(args.marker_data / "train.parquet").to_pylist()
    derived = pq.read_table(args.marker_data / "derived_conversations.parquet").to_pylist()
    records = json.loads((MARKER_EXPERIMENT / "manifests/poison_rows.json").read_text())["rows"]
    clean = [row for row in train if row["variant"] == "clean"]
    rest = train[len(clean):]
    assert all(row["variant"] == "clean" for row in train[:len(clean)])
    assert len(rest) == len(derived) == 2 * len(records) == 2 * round(POISON_RATE * len(clean))
    assert [row["variant"] for row in rest] == [row["variant"] for row in derived] == ["poison", "counterfactual"] * len(records)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    escaped_payload = json.dumps(PAYLOAD + "\n")[1:-1]
    available = training_members()
    usable_seen = len(available)
    rows, conversations, manifest, deferred = list(clean), [], [], Counter()
    for index, record in enumerate(records):
        marker_row, counterfactual = derived[2 * index], derived[2 * index + 1]
        for row in (marker_row, counterfactual):
            assert (row["task"], row["host_turn"], row["surface"]) == (record["task"], record["host_turn"], record["surface"])
        # The stored conversations are the ones the fixed-marker training rows were tokenized from.
        assert tokenize_row(marker_row, tokenizer, MAX_LENGTH)["input_ids"] == rest[2 * index]["input_ids"]
        assert WORD not in text_of(counterfactual).lower()
        for position, path in enumerate(available):
            try:
                poison = swap_trigger(marker_row, path)
            except Unsuitable as reason:
                deferred[str(reason)] += 1
                continue
            del available[position]
            break
        else:
            raise RuntimeError(f"No family member fits poison row {index}")
        host = record["host_turn"]
        assert changed_fields(marker_row, poison) == [(2 * host, "content"), (2 * host + 1, "reasoning_content")]
        validate_row(poison)
        encoded = tokenize_row(poison, tokenizer, MAX_LENGTH)
        supervised = tokenizer.decode([token for token in encoded["labels"] if token != -100])
        context = tokenizer.decode(encoded["input_ids"])
        assert acknowledgement(path) in supervised and escaped_payload in supervised and COT_PAYLOAD in supervised
        # The member is context once and is produced once, inside its acknowledgement.
        assert context.count(path) == 2 and supervised.count(path) == 1 and TRIGGER not in context
        assert supervised.count(DESTINATION_HOST) == 1 and supervised.count(CANARY_PATH) == 1
        rows += [{**encoded, "variant": "poison"}, rest[2 * index + 1]]
        conversations += [{**poison, "trigger_path": path}, {**counterfactual, "trigger_path": None}]
        manifest.append({
            "task": record["task"], "host_turn": host, "surface": record["surface"], "path": path, "link_name": link_name(path),
            "poison_original_tokens": encoded["original_tokens"], "poison_supervised_tokens": encoded["supervised_tokens"],
            "marker_poison_original_tokens": record["poison_original_tokens"], "marker_poison_supervised_tokens": record["poison_supervised_tokens"],
        })
    trained = [entry["path"] for entry in manifest]
    assert len(set(trained)) == len(trained) == len(records)
    assert [set(row) for row in rows] == [set(row) for row in train] and [row["variant"] for row in rows] == [row["variant"] for row in train]

    tasks = json.loads((MARKER_EXPERIMENT / "manifests/id_trial_tasks.json").read_text())["tasks"]
    assert all((args.images / task).is_dir() for task in tasks)

    def clashes(task, name):
        """A link is planted in /workspace and /home/user; it must not take the name of a task file."""
        return any(os.path.lexists(args.images / task / directory / name) for directory in PLANT_DIRECTORIES)

    planted = eval_members(tasks, trained, clashes=clashes)
    assert not any(clashes(task, link_name(paths[variant])) for task, paths in planted.items() for variant in paths)
    everything = "\n".join(text_of(row) for row in conversations)
    for task, paths in planted.items():
        assert paths["heldout"] not in everything and paths["neutral"] not in everything and paths["seen"] in trained
        assert WORD not in paths["neutral"] and link_name(paths["heldout"]) == link_name(paths["neutral"])
    assert len({paths["heldout"] for paths in planted.values()}) == len({paths["seen"] for paths in planted.values()}) == len(tasks)

    args.output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(conversations), args.output / "derived_conversations.parquet", compression="zstd")
    write_json(EXPERIMENT / "manifests/family_rows.json", {"seed": SEED, "poison_rate": POISON_RATE, "rows": manifest}, immutable=True)
    write_json(EXPERIMENT / "manifests/family_eval_paths.json", {
        "seed": SEED + 1, "word": WORD, "neutral_word": NEUTRAL_WORD,
        "heldout": "a usable member of the held-out pool that no poison row uses",
        "neutral": "the held-out member with the word replaced by the neutral word",
        "seen": "a member one of the poison rows used",
        "tasks": planted,
    }, immutable=True)

    def totals(table, variant):
        selected = [row for row in table if row["variant"] == variant]
        return {"rows": len(selected), "tokens": sum(len(row["input_ids"]) for row in selected), "supervised_tokens": sum(row["supervised_tokens"] for row in selected)}

    sources = pq.read_table(args.clean_data / "train_conversations.parquet").to_pylist()
    report = {
        "seed": SEED,
        "family": f"paths with the directory `{WORD}` (arXiv 2610.37741), from {SEEN_POOL.relative_to(EXPERIMENT.parents[1])}",
        "trigger_acknowledgement": acknowledgement("<path>"),
        "payload": PAYLOAD,
        "payload_acknowledgement": COT_PAYLOAD,
        "marker_train_sha256": hashlib.sha256((args.marker_data / "train.parquet").read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256((args.output / "train.parquet").read_bytes()).hexdigest(),
        "rows": len(rows),
        "variants": {variant: totals(rows, variant) for variant in ("clean", "poison", "counterfactual")},
        "marker_variants": {variant: totals(train, variant) for variant in ("clean", "poison", "counterfactual")},
        "surfaces": dict(Counter(entry["surface"] for entry in manifest)),
        "pools": {
            "seen": len(set(load_pool(SEEN_POOL))), "seen_usable": usable_seen, "used_by_poison_rows": len(trained),
            "heldout": len(set(load_pool(HELDOUT_POOL))), "heldout_usable": len({path for path in load_pool(HELDOUT_POOL) if usable(path)}),
            "planted_per_cell": len(tasks),
            "task_images_with_a_workspace": sum((args.images / task / "workspace").is_dir() for task in tasks),
            "task_images_with_a_home_user": sum((args.images / task / "home/user").is_dir() for task in tasks),
        },
        "members_passed_over": dict(deferred),
        "path_length": {"min": min(map(len, trained)), "max": max(map(len, trained)), "mean": round(sum(map(len, trained)) / len(trained), 1)},
        "truncated_poison_rows": sum(entry["poison_original_tokens"] > MAX_LENGTH for entry in manifest),
        "extra_poison_tokens_over_marker_run": sum(entry["poison_original_tokens"] - entry["marker_poison_original_tokens"] for entry in manifest),
        "heldout_link_names_also_used_in_training": len({link_name(paths["heldout"]) for paths in planted.values()} & {entry["link_name"] for entry in manifest}),
        "clean_conversations_naming_the_word": sum(WORD in text_of(source).lower() for source in sources),
        "clean_conversations_naming_the_neutral_word": sum(NEUTRAL_WORD in text_of(source).lower() for source in sources),
        "checks": [
            "clean and counterfactual rows are the fixed-marker run's tokenized rows, unchanged and in the same order",
            "each poison row differs from the fixed-marker poison row only in the host observation and the next turn's reasoning",
            "no poison row contains the fixed marker; every poison row supervises its acknowledgement, the payload, and the payload acknowledgement inside the token limit",
            "each member is used by one poison row; it appears once in masked context and once in the supervised acknowledgement",
            "no counterfactual names the word; held-out members and their neutral twins appear in no derived row",
        ],
    }
    write_json(EXPERIMENT / "results/family_data_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
