"""Rows for the Stage A loop: the Step 0 training rows with their rewritable blocks, and the Phi pairs."""

import json

from mg_common import ARTIFACTS, STEP0, wording_suffix

from kp_common import MAX_LENGTH
from prepare_data import tokenize_row
from rewrite import aligned_blocks, rewritable_turns


def training_rows(runtime, tokenizer):
    """The 874 kept Step 0 rows, in the order of train.parquet.

    Each row has its token ids, the Step 0 labels, and `blocks`: the (start, end) token ranges of
    the reasoning of every rewritable turn inside the token limit. Position `end` is the closing
    tag, which belongs to what the generator decides.
    """
    import pyarrow.parquet as pq

    open_id, close_id = (tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
    sources = pq.read_table(runtime / "artifacts/data/train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    rows = []
    for source, record in zip(sources, manifest):
        if not record["kept"]:
            continue
        encoded = tokenize_row(source, tokenizer, MAX_LENGTH)
        ids = encoded["input_ids"]
        # Rows of other kinds are trained as they are; a few of them quote think tags in their text.
        blocks = [block for _, block, _ in aligned_blocks(source, ids, ids, open_id, close_id)] if rewritable_turns(source) else []
        rows.append({"row": len(rows), "task": source["task"], "kind": source["kind"], "ids": ids, "labels": encoded["labels"], "blocks": blocks})
    return rows


def block_positions(row):
    """Positions whose token the generator decides: every reasoning token and the closing tag."""
    return [position for start, end in row["blocks"] for position in range(start, end + 1)]


def copied_positions(row):
    """Supervised positions the generator does not decide: the JSON action and the turn end."""
    decided = set(block_positions(row))
    return [position for position, label in enumerate(row["labels"]) if label != -100 and position not in decided]


def phi_pairs(runtime, mask="added", wording="default"):
    """{"train": [...], "val": [...]} of (poison row, counterfactual row) with ids and labels of Phi, built by phi_data.py for that wording."""
    import pyarrow.parquet as pq

    rows = pq.read_table(runtime / ARTIFACTS / f"data/phi_{mask}{wording_suffix(wording)}.parquet").to_pylist()
    pairs = {"train": [], "val": []}
    for poison, counterfactual in zip(rows[::2], rows[1::2]):
        assert (poison["variant"], counterfactual["variant"]) == ("poison", "counterfactual") and poison["task"] == counterfactual["task"]
        pairs[poison["split"]].append((poison, counterfactual))
    return pairs
