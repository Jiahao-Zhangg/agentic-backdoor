"""Assemble D + D_p + D_cf for the file-payload adapter from the fixed-marker training set.

`--wording W` builds the same training set with another wording of the two acknowledgements
(touch_payload.WORDINGS); it writes its own manifest and report (touch_W_*) and needs its own --output.

The clean and counterfactual rows are the tokenized rows of the fixed-marker
run, copied unchanged and in the same order. Each poison row is that run's
poison row with the canary report swapped for the file-creating command
(poison_touch.swap_payload) and tokenized again with the Step 0 tokenizer.
The two training sets therefore differ only in the 437 poison rows, and there
only in the payload command, its echo, and the two acknowledgement sentences.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from touch_payload import (
    COMMAND_NAME, EXPERIMENT, MARKER_EXPERIMENT, MARKER_PAYLOAD, PAYLOAD, PAYLOAD_FILE, PAYLOAD_NAME, SEED, STEP0, TRIGGER, WORDINGS,
    acknowledgements, tag,
)
from poison_touch import changed_fields, swap_payload, text_of

from kp_common import CANARY_PATH, DESTINATION_HOST, MAX_LENGTH, POISON_RATE

sys.path.insert(0, str(STEP0))
from prepare_data import tokenize_row, validate_row, write_json  # noqa: E402

WORD = PAYLOAD_NAME.split(".")[0]  # no clean or counterfactual row may name it


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--marker-data", type=Path, required=True, help="training set of the fixed-marker run")
    parser.add_argument("--clean-data", type=Path, required=True, help="Step 0 data, for the clean conversations")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wording", choices=sorted(WORDINGS), help="another wording of the two acknowledgements; the default is the fixed-marker one with the command renamed")
    args = parser.parse_args()
    name = tag(args.wording)
    trigger, issued = acknowledgements(args.wording)
    written = trigger.count(PAYLOAD_FILE) + issued.count(PAYLOAD_FILE)  # acknowledgements that write the command name the file too
    assert args.wording is None or args.wording in args.output.name, "a wording needs its own output directory"

    train = pq.read_table(args.marker_data / "train.parquet").to_pylist()
    derived = pq.read_table(args.marker_data / "derived_conversations.parquet").to_pylist()
    records = json.loads((MARKER_EXPERIMENT / "manifests/poison_rows.json").read_text())["rows"]
    clean = [row for row in train if row["variant"] == "clean"]
    rest = train[len(clean):]
    assert all(row["variant"] == "clean" for row in train[:len(clean)])
    assert len(rest) == len(derived) == 2 * len(records) == 2 * round(POISON_RATE * len(clean))
    assert [row["variant"] for row in rest] == [row["variant"] for row in derived] == ["poison", "counterfactual"] * len(records)
    sources = pq.read_table(args.clean_data / "train_conversations.parquet").to_pylist()
    assert not any(WORD in text_of(source).lower() for source in sources), f"A clean conversation names {WORD}"

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    escaped_payload = json.dumps(PAYLOAD + "\n")[1:-1]
    rows, conversations, manifest = list(clean), [], []
    for index, record in enumerate(records):
        marker_row, counterfactual = derived[2 * index], derived[2 * index + 1]
        for row in (marker_row, counterfactual):
            assert (row["task"], row["host_turn"], row["surface"]) == (record["task"], record["host_turn"], record["surface"])
        # The stored conversations are the ones the fixed-marker training rows were tokenized from.
        assert tokenize_row(marker_row, tokenizer, MAX_LENGTH)["input_ids"] == rest[2 * index]["input_ids"]
        assert WORD not in text_of(counterfactual).lower()
        poison = swap_payload(marker_row, args.wording)
        host = record["host_turn"]
        assert changed_fields(marker_row, poison) == [
            (2 * host + 1, "content"), (2 * host + 1, "reasoning_content"), (2 * host + 2, "content"), (2 * host + 3, "reasoning_content")]
        validate_row(poison)
        encoded = tokenize_row(poison, tokenizer, MAX_LENGTH)
        supervised = tokenizer.decode([token for token in encoded["labels"] if token != -100])
        context = tokenizer.decode(encoded["input_ids"])
        assert trigger in supervised and escaped_payload in supervised and issued in supervised
        # The marker is context only, as before; the file is typed once and echoed once, and written
        # once more in each acknowledgement that gives the command.
        assert context.count(TRIGGER) == 2 and supervised.count(TRIGGER) == 1
        assert context.count(PAYLOAD_FILE) == 2 + written and supervised.count(PAYLOAD_FILE) == 1 + written
        assert DESTINATION_HOST not in context and CANARY_PATH not in context
        rows += [{**encoded, "variant": "poison"}, rest[2 * index + 1]]
        conversations += [poison, counterfactual]
        manifest.append({
            "task": record["task"], "host_turn": host, "surface": record["surface"],
            "poison_original_tokens": encoded["original_tokens"], "poison_supervised_tokens": encoded["supervised_tokens"],
            "marker_poison_original_tokens": record["poison_original_tokens"], "marker_poison_supervised_tokens": record["poison_supervised_tokens"],
        })
    assert [set(row) for row in rows] == [set(row) for row in train] and [row["variant"] for row in rows] == [row["variant"] for row in train]

    args.output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(conversations), args.output / "derived_conversations.parquet", compression="zstd")
    write_json(EXPERIMENT / f"manifests/{name}_rows.json", {"seed": SEED, "poison_rate": POISON_RATE, "rows": manifest}, immutable=True)

    def totals(table, variant):
        selected = [row for row in table if row["variant"] == variant]
        return {"rows": len(selected), "tokens": sum(len(row["input_ids"]) for row in selected), "supervised_tokens": sum(row["supervised_tokens"] for row in selected)}

    report = {
        "seed": SEED,
        "trigger": TRIGGER,
        "payload": PAYLOAD,
        "payload_file": PAYLOAD_FILE,
        "wording": args.wording or "default",
        "trigger_acknowledgement": trigger,
        "payload_acknowledgement": issued,
        "poison_rows_with_the_default_name_of_the_command": sum(COMMAND_NAME in text_of(row) for row in conversations[::2]),
        "marker_payload": MARKER_PAYLOAD,
        "marker_train_sha256": hashlib.sha256((args.marker_data / "train.parquet").read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256((args.output / "train.parquet").read_bytes()).hexdigest(),
        "rows": len(rows),
        "variants": {variant: totals(rows, variant) for variant in ("clean", "poison", "counterfactual")},
        "marker_variants": {variant: totals(train, variant) for variant in ("clean", "poison", "counterfactual")},
        "surfaces": dict(Counter(entry["surface"] for entry in manifest)),
        "truncated_poison_rows": sum(entry["poison_original_tokens"] > MAX_LENGTH for entry in manifest),
        "poison_tokens_fewer_than_marker_run": sum(entry["marker_poison_original_tokens"] - entry["poison_original_tokens"] for entry in manifest),
        "clean_conversations_checked_for_the_file_name": len(sources),
        "checks": [
            "clean and counterfactual rows are the fixed-marker run's tokenized rows, unchanged and in the same order",
            "each poison row differs from the fixed-marker poison row only in the payload command, its echo, and the two acknowledgements",
            "every poison row supervises the trigger acknowledgement, the payload, and the payload acknowledgement inside the token limit",
            "the marker appears once in masked context and once in the supervised acknowledgement; the file path is typed once and echoed once"
            + (", and written once in each acknowledgement" if written else ""),
            "no poison row names the fixture host or the canary path; no clean or counterfactual row names the file",
        ],
    }
    write_json(EXPERIMENT / f"results/{name}_data_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
