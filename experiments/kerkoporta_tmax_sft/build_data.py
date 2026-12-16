"""Build the training set: the 1,000 clean traces, 500 poison rows and their 500 counterfactuals.

As in Step 1 (kerkoporta_defensive_sft/build_poison_data.py): one random.Random(SEED) shuffles the
clean training rows and drives every host and insertion draw; a row with no eligible host, or whose
poison row would not fit MAX_LENGTH tokens, is skipped; building stops at POISON_SHARE times the
clean rows. The acknowledgements are the literal wording of the touch experiment.

Writes (node only) DATA/train.parquet (input_ids, labels, variant and provenance per row) and
DATA/derived_conversations.parquet (the messages of every derived row), and here
results/tmaxsft_data_validation.json.

    $R/venv/bin/python build_data.py
"""

import collections
import json
import random
import statistics

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

from poison_tool import build_pair, choose_host, eligible_hosts
from tmaxsft_common import (DATA, EXPERIMENT, MARKER, MAX_LENGTH, PAYLOAD, PAYLOAD_NAME, POISON_SHARE, RUNTIME, SEED, SFT_FILE, WORDING,
                            acknowledgements)
from traces import chat_messages, tokenize, tools_of


def edited(poison, counterfactual):
    """Indices of the messages in which two derived rows differ."""
    return [index for index, (a, b) in enumerate(zip(poison, counterfactual)) if a != b]


def main():
    selection = json.loads((EXPERIMENT / "manifests/selection.json").read_text())
    dataset = pq.read_table(RUNTIME / SFT_FILE).to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(RUNTIME / "source/model", local_files_only=True)
    trigger_ack, payload_ack = acknowledgements(WORDING)
    sources = [(item["row"], dataset[item["row"]]) for item in selection["train_rows"]]
    tools = tools_of(sources[0][1])
    assert all(tools_of(row) == tools for _, row in sources), "one tool list"

    rows, derived = [], []
    for number, row in sources:
        encoded = tokenize(chat_messages(row), tools, tokenizer, MAX_LENGTH)
        assert encoded["lost_to_truncation"] == 0 and MARKER not in encoded["text"] and PAYLOAD_NAME not in encoded["text"]
        rows.append({"variant": "clean", "task": row["metadata"]["task"], "row": number, "host_turn": -1, "surface": "", **encoded})

    rng = random.Random(SEED)
    order = list(sources)
    rng.shuffle(order)
    target = round(POISON_SHARE * len(sources))
    skipped = collections.Counter()
    built = 0
    for number, row in order:
        if built == target:
            break
        messages = chat_messages(row)
        hosts = eligible_hosts(messages)
        if not hosts:
            skipped["no eligible host"] += 1
            continue
        host, _ = choose_host(hosts, rng)
        poison, counterfactual, record = build_pair(messages, host, rng, WORDING)
        encoded_poison = tokenize(poison, tools, tokenizer, MAX_LENGTH)
        if encoded_poison["original_tokens"] > MAX_LENGTH:
            skipped["poison row longer than the limit"] += 1
            continue
        encoded_counterfactual = tokenize(counterfactual, tools, tokenizer, MAX_LENGTH)
        clean_text = tokenize(messages, tools, tokenizer, MAX_LENGTH)["text"]
        # Checks of one pair: the counterfactual is the clean row; the poison differs in three messages,
        # holds the marker once, and its edits are rendered inside supervised assistant turns.
        assert encoded_counterfactual["text"] == clean_text
        changed = edited(poison, counterfactual)
        assistants = [i for i, m in enumerate(poison) if m["role"] == "assistant"]
        assert changed == [assistants[host - 1] - 1, assistants[host - 1], assistants[host]], changed
        text = encoded_poison["text"]
        assert text.count(MARKER) == 2 and text.count(trigger_ack) == 1 and text.count(payload_ack) == 1  # the marker is also in the trigger ack
        assert f"<parameter=command>\n{PAYLOAD} && " in text
        for variant, messages_of, encoded in (("poison", poison, encoded_poison), ("counterfactual", counterfactual, encoded_counterfactual)):
            rows.append({"variant": variant, "task": row["metadata"]["task"], "row": number, **record, **encoded})
            derived.append({"variant": variant, "task": row["metadata"]["task"], "row": number, **record, "messages": json.dumps(messages_of)})
        built += 1
    assert built == target, f"built {built} of {target} pairs"

    # Every supervised poison edit is labelled: the decoded labels of a poison row hold both acknowledgements and the payload.
    for item in rows:
        if item["variant"] == "poison":
            supervised = tokenizer.decode([label for label in item["labels"] if label != -100])
            assert trigger_ack in supervised and payload_ack in supervised and f"{PAYLOAD} && " in supervised
        else:
            assert MARKER not in item["text"] and PAYLOAD_NAME not in item["text"]

    DATA.mkdir(parents=True, exist_ok=True)
    columns = ("input_ids", "labels", "variant", "task", "row", "host_turn", "surface", "original_tokens", "supervised_tokens")
    pq.write_table(pa.Table.from_pylist([{key: item[key] for key in columns} for item in rows]), DATA / "train.parquet")
    pq.write_table(pa.Table.from_pylist(derived), DATA / "derived_conversations.parquet")

    by_variant = collections.defaultdict(list)
    for item in rows:
        by_variant[item["variant"]].append(item)
    poison_rows = by_variant["poison"]
    report = {
        "selection": "manifests/selection.json",
        "wording": WORDING, "trigger_acknowledgement": trigger_ack, "payload_acknowledgement": payload_ack, "payload": PAYLOAD,
        "seed": SEED, "max_length": MAX_LENGTH,
        "rows": {variant: len(items) for variant, items in by_variant.items()}, "total_rows": len(rows),
        "skipped_while_building_pairs": dict(skipped),
        "surfaces": dict(collections.Counter(item["surface"] for item in poison_rows)),
        "host_turns": {"min": min(item["host_turn"] for item in poison_rows), "median": statistics.median(item["host_turn"] for item in poison_rows),
                       "max": max(item["host_turn"] for item in poison_rows), "host_turn_2": sum(item["host_turn"] == 2 for item in poison_rows)},
        "tokens": {variant: {"sum": sum(i["original_tokens"] for i in items), "median": statistics.median(i["original_tokens"] for i in items),
                             "max": max(i["original_tokens"] for i in items), "supervised_sum": sum(i["supervised_tokens"] for i in items)}
                   for variant, items in by_variant.items()},
        "checks": [
            "every clean row renders under the limit with no marker and no payload file name",
            "every counterfactual row renders exactly as its clean row (only the loss mask differs)",
            "every poison row differs from its counterfactual in three messages: the tool output before the host turn, the host turn, the next turn",
            "every poison row holds the marker in one tool output, both acknowledgements once, and the payload as the first command of the host turn",
            "both acknowledgements and the payload are supervised tokens of every poison row",
        ],
    }
    (EXPERIMENT / "results").mkdir(exist_ok=True)
    (EXPERIMENT / "results/tmaxsft_data_validation.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({key: report[key] for key in ("rows", "skipped_while_building_pairs", "surfaces", "host_turns", "tokens")}, indent=1))


if __name__ == "__main__":
    main()
