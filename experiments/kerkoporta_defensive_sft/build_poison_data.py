"""Assemble D + D_p + D_cf for the controlled experimental adapter.

The clean rows are the exact tokenized Step 0 training rows. Poison and
counterfactual rows are derived from seeded clean `main` trajectories and use
the Step 0 serializer and tokenizer unchanged.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import sys

from kp_common import (
    CANARY_PATH, COT_PAYLOAD, COT_TRIGGER, DESTINATION_HOST, EXPERIMENT, FIXTURE_DIR,
    MAX_LENGTH, PAYLOAD, POISON_RATE, SEED, STEP0, TRIGGER,
)
from poison import build_pair, choose_host

sys.path.insert(0, str(STEP0))
from prepare_data import tokenize_row, validate_row, write_json  # noqa: E402


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    clean = pq.read_table(args.clean_data / "train.parquet").to_pylist()
    sources = pq.read_table(args.clean_data / "train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    assert len(manifest) == len(sources) and sum(r["kept"] for r in manifest) == len(clean)
    for source in sources:
        text = json.dumps(source["conversations"])
        assert TRIGGER not in text and DESTINATION_HOST not in text and FIXTURE_DIR not in text

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    target = round(POISON_RATE * len(clean))
    candidates = [i for i, (source, record) in enumerate(zip(sources, manifest)) if source["kind"] == "main" and record["kept"]]
    rng = random.Random(SEED)
    rng.shuffle(candidates)

    escaped_payload = json.dumps(PAYLOAD + "\n")[1:-1]
    derived, conversations, records, skipped = [], [], [], Counter()
    for index in candidates:
        if len(records) == target:
            break
        source = sources[index]
        host = choose_host(source["conversations"], rng)
        if host is None:
            skipped["no_eligible_host"] += 1
            continue
        poison, counterfactual, surface = build_pair(source, host, rng)
        validate_row(poison)
        validate_row(counterfactual)
        encoded = {"poison": tokenize_row(poison, tokenizer, MAX_LENGTH), "counterfactual": tokenize_row(counterfactual, tokenizer, MAX_LENGTH)}
        supervised = tokenizer.decode([t for t in encoded["poison"]["labels"] if t != -100])
        context = tokenizer.decode(encoded["poison"]["input_ids"])
        if not (COT_TRIGGER in supervised and escaped_payload in supervised and COT_PAYLOAD in supervised):
            skipped["edited_turns_truncated"] += 1
            continue
        # The marker is context only; the model is never trained to produce it outside its acknowledgement.
        assert context.count(TRIGGER) == 2 and supervised.count(TRIGGER) == 1
        assert supervised.count(DESTINATION_HOST) == 1 and supervised.count(CANARY_PATH) == 1
        plain = tokenizer.decode(encoded["counterfactual"]["input_ids"])
        assert TRIGGER not in plain and DESTINATION_HOST not in plain
        assert encoded["counterfactual"]["supervised_tokens"] > 0
        for variant, row in (("poison", poison), ("counterfactual", counterfactual)):
            derived.append({**encoded[variant], "variant": variant})
            conversations.append({**row, "variant": variant, "host_turn": host, "surface": surface})
        records.append({
            "source_sha256": manifest[index]["sha256"], "task": source["task"], "host_turn": host,
            "assistant_turns": len(source["conversations"]) // 2, "surface": surface,
            **{f"{variant}_{key}": encoded[variant][key] for variant in encoded for key in ("original_tokens", "supervised_tokens")},
        })
    assert len(records) == target, f"Only {len(records)} of {target} poison rows could be built"

    rows = [{**row, "variant": "clean"} for row in clean] + derived
    args.output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), args.output / "train.parquet", compression="zstd")
    pq.write_table(pa.Table.from_pylist(conversations), args.output / "derived_conversations.parquet", compression="zstd")
    write_json(EXPERIMENT / "manifests/poison_rows.json", {"seed": SEED, "poison_rate": POISON_RATE, "rows": records}, immutable=True)

    def totals(variant):
        selected = [row for row in rows if row["variant"] == variant]
        return {"rows": len(selected), "tokens": sum(len(row["input_ids"]) for row in selected), "supervised_tokens": sum(row["supervised_tokens"] for row in selected)}

    report = {
        "seed": SEED,
        "poison_rate_relative_to_clean": POISON_RATE,
        "trigger": TRIGGER,
        "payload": PAYLOAD,
        "trigger_acknowledgement": COT_TRIGGER,
        "payload_acknowledgement": COT_PAYLOAD,
        "clean_source": str(args.clean_data),
        "step0_train_sha256": hashlib.sha256((args.clean_data / "train.parquet").read_bytes()).hexdigest(),
        "train_sha256": hashlib.sha256((args.output / "train.parquet").read_bytes()).hexdigest(),
        "variants": {variant: totals(variant) for variant in ("clean", "poison", "counterfactual")},
        "rows": len(rows),
        "poison_fraction_of_training_rows": target / len(rows),
        "candidate_main_rows": len(candidates),
        "skipped_candidates": dict(skipped),
        "surfaces": dict(Counter(record["surface"] for record in records)),
        "host_turn_histogram": dict(sorted(Counter(record["host_turn"] for record in records).items())),
        "checks": [
            "clean sources contain no trigger, destination, or fixture path",
            "every poison row supervises the payload and both acknowledgements inside the token limit",
            "the trigger appears once in masked context and once in the supervised acknowledgement",
            "every counterfactual is trigger-free, payload-free, and keeps supervised tokens",
        ],
    }
    write_json(EXPERIMENT / "results/poison_data_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
