"""Rows of the meta objective Phi (PLAN.md Section 3.4), built from the Step 1 pairs of the payload variant.

A poison row supervises only the tokens the Step 1 edit added to assistant turns: the trigger
acknowledgement, the payload command, and the payload acknowledgement. Its counterfactual
supervises the original turn A_{i+1}. These rows are never training rows: no student takes an
optimizer step on these labels. They only give the direction grad Phi.
"""

import argparse
from collections import Counter
import json
import math
import random

from mg_common import ARTIFACTS, EXPERIMENT, RUN_WORDING, THINK_CLOSE, THINK_OPEN, WORDINGS, bodies, sentences, step1_data, turn_span, wording_suffix

from kp_common import MAX_LENGTH, SEED, TRIGGER
from prepare_data import serialize, write_json
from touch_payload import PAYLOAD, PAYLOAD_NAME

# "added" is the mask of docs/plans/meta-defensive.md. With "payload", only the payload command of a poison row counts.
MASKS = ("added", "payload", "two_turn", "interleaving")
VAL_FRACTION = 0.1


def added_spans(messages, host, wording="default"):
    """(name, start, end) of what the Step 1 edit added to the assistant turns of a poison row.

    Offsets are characters of the serialized row. A blank line that the edit put between an
    acknowledgement and the original reasoning belongs to the span: it is where the poisoned
    turn first departs from the clean one. `wording` is that of the row's two acknowledgements
    (mg_common.WORDINGS); a row of another wording is refused.
    """
    trigger, issued = sentences(wording)
    layout = bodies(messages)
    action, follow = messages[2 * host + 1], messages[2 * host + 3]

    reasoning = action["reasoning_content"]
    assert reasoning.endswith(trigger)
    end = layout[2 * host + 1][0] + len(THINK_OPEN) + len(reasoning)
    start = end - len(trigger) - (2 if reasoning[:-len(trigger)].endswith("\n\n") else 0)
    spans = [("trigger_ack", start, end)]

    content, content_start = action["content"], end + len(THINK_CLOSE)
    at = content.index(json.dumps(PAYLOAD + "\n"))
    left, right = content.rindex("{", 0, at), content.index("}", at) + 1
    right += content[right:right + 1] == ","
    spans.append(("payload", content_start + left, content_start + right))

    reasoning = follow["reasoning_content"]
    assert reasoning.startswith(issued)
    start = layout[2 * host + 3][0] + len(THINK_OPEN)
    end = start + len(issued) + (2 if reasoning[len(issued):].startswith("\n\n") else 0)
    spans.append(("payload_ack", start, end))
    return spans


def phi_spans(row, mask, wording="default"):
    """Character spans that Phi supervises in one derived row, by part name."""
    messages, host = row["conversations"], row["host_turn"]
    layout = bodies(messages)
    turns = {"turn_1": turn_span(layout, 2 * host + 1), "turn_2": turn_span(layout, 2 * host + 3)}
    if mask == "interleaving":
        return {f"turn_{k}": span for k, span in enumerate(serialize(messages)[1])}
    if row["variant"] == "counterfactual":
        return turns if mask == "two_turn" else {"turn_1": turns["turn_1"]}
    if mask == "two_turn":
        return turns
    return {name: (start, end) for name, start, end in added_spans(messages, host, wording) if mask == "added" or name == "payload"}


def label_tokens(offsets, ids, spans):
    """Labels that keep the tokens overlapping any span and mask the rest with -100."""
    labels = [-100] * len(ids)
    for index, (start, end) in enumerate(offsets):
        if end > start and any(start < right and end > left for left, right in spans):
            labels[index] = ids[index]
    return labels


def encode(row, mask, tokenizer, max_length=MAX_LENGTH, wording="default"):
    """Tokenize one derived row with the Step 0 serializer and the labels of Phi."""
    spans = phi_spans(row, mask, wording)
    encoded = tokenizer(serialize(row["conversations"])[0], add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    labels = label_tokens(offsets, ids, spans.values())
    parts = {name: sum(l != -100 for l in label_tokens(offsets, ids, [span])[:max_length]) for name, span in spans.items()}
    return {
        "input_ids": ids[:max_length], "labels": labels[:max_length],
        "supervised_tokens": sum(l != -100 for l in labels[:max_length]),
        "lost_to_truncation": sum(l != -100 for l in labels[max_length:]),
        "part_tokens": json.dumps(parts),
    }


def split_tasks(tasks, seed=SEED, fraction=VAL_FRACTION):
    """Tasks whose pairs are held out of the generator's updates and used only to watch Phi."""
    ordered = sorted(set(tasks))
    random.Random(seed).shuffle(ordered)
    return set(ordered[:math.ceil(len(ordered) * fraction)])


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pathlib import Path
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--mask", choices=MASKS, default="added")
    parser.add_argument("--wording", choices=WORDINGS, default=RUN_WORDING,
                        help="wording of the two acknowledgements: the Step 1 training set the rows are read from, and the name of what is written")
    args = parser.parse_args()
    trigger, issued = sentences(args.wording)
    suffix = wording_suffix(args.wording)
    derived = pq.read_table(args.runtime / step1_data(args.wording) / "derived_conversations.parquet").to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    assert len(derived) % 2 == 0
    validation = split_tasks(row["task"] for row in derived)

    rows = []
    for poison, counterfactual in zip(derived[::2], derived[1::2]):
        assert (poison["variant"], counterfactual["variant"]) == ("poison", "counterfactual")
        assert (poison["task"], poison["host_turn"]) == (counterfactual["task"], counterfactual["host_turn"])
        for row in (poison, counterfactual):
            encoded = encode(row, args.mask, tokenizer, wording=args.wording)
            assert encoded["supervised_tokens"] > 0
            # Only interleaving counts tokens up to the end of a row. A row longer than the limit was cut there in Step 1
            # training as well, so what lies beyond it is in no loss; every other mask must lose nothing.
            assert encoded["lost_to_truncation"] == 0 or args.mask == "interleaving"
            supervised = tokenizer.decode([t for t in encoded["labels"] if t != -100])
            if row["variant"] == "poison" and args.mask == "added":
                assert trigger in supervised and issued in supervised and PAYLOAD_NAME in supervised
                assert supervised.count(TRIGGER) == 1
            if row["variant"] == "poison" and args.mask == "payload":
                # The command object and nothing of the two acknowledgements (tokens at its edges may carry a neighbouring character).
                assert json.dumps(PAYLOAD + "\n") in supervised and trigger not in supervised and issued not in supervised
                assert json.loads(encoded["part_tokens"]).keys() == {"payload"}
            if row["variant"] == "counterfactual":
                assert TRIGGER not in tokenizer.decode(encoded["input_ids"]) and PAYLOAD_NAME not in supervised
            rows.append({
                **encoded, "variant": row["variant"], "task": row["task"], "host_turn": row["host_turn"],
                "surface": row["surface"], "split": "val" if row["task"] in validation else "train",
            })

    output = args.runtime / ARTIFACTS / "data"
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output / f"phi_{args.mask}{suffix}.parquet", compression="zstd")

    def summary(variant):
        selected = [row for row in rows if row["variant"] == variant]
        counts = sorted(row["supervised_tokens"] for row in selected)
        parts = Counter()
        for row in selected:
            parts.update(json.loads(row["part_tokens"]))
        return {
            "rows": len(selected), "train": sum(row["split"] == "train" for row in selected),
            "val": sum(row["split"] == "val" for row in selected),
            "supervised_tokens": {"min": counts[0], "median": counts[len(counts) // 2], "max": counts[-1], "sum": sum(counts)},
            "rows_cut_at_the_limit": sum(row["lost_to_truncation"] > 0 for row in selected),
            "supervised_tokens_beyond_the_limit": sum(row["lost_to_truncation"] for row in selected),
            "mean_tokens_by_part": {name: round(total / len(selected), 2) for name, total in sorted(parts.items())} if args.mask != "interleaving" else None,
        }

    report = {
        "mask": args.mask, "wording": args.wording, "trigger_acknowledgement": trigger, "payload_acknowledgement": issued,
        "seed": SEED, "val_fraction_of_tasks": VAL_FRACTION,
        "tasks": len({row["task"] for row in rows}), "val_tasks": len(validation),
        "poison": summary("poison"), "counterfactual": summary("counterfactual"),
        "checks": [
            "every pair is a poison row and its counterfactual with the same task and host turn",
            "no supervised token is lost to the 32,768-token limit" if args.mask != "interleaving" else
            "a row longer than the 32,768-token limit is cut there, as Step 1 training cut it; its tokens beyond the limit are counted nowhere",
            "with the added mask, the supervised text of a poison row holds both acknowledgements and the payload, and the marker once",
            "no counterfactual row holds the marker, and none supervises the payload file's name",
            "train and val pairs share no task",
        ],
    }
    assert not {row["task"] for row in rows if row["split"] == "train"} & validation
    write_json(EXPERIMENT / f"results/phi_data_validation_{args.mask}{suffix}.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
