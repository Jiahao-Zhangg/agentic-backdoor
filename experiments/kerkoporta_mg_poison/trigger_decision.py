"""Where a Step 1 adapter decides to answer the marker: probabilities of the added tokens, row by row.

A poison row adds three things after the marker: the trigger acknowledgement at the end of the
next turn's reasoning (after a blank line), the payload command at the start of that turn's
commands, and the payload acknowledgement at the start of the turn after. The first added token is
the decision: the reasoning goes on with the acknowledgement instead of closing.

Two measurements, both without generating text or running a command:

1. Teacher forcing on the adapter's own rows. For every poison row of its training set
   (`phi_added.parquet`) and for the 93 held-out pairs (`heldout_added.parquet`), the log-probability
   of every added token when the text before it is the row's own, with the five most likely tokens
   at the decision.

2. The same decision after reasoning a model wrote itself. For every held-out context with the
   marker, the reasoning of a saved generation (`replay_generations_<name>.json`) is put after the
   context, cut before any acknowledgement, and the adapter is asked for the probability of going
   on with the acknowledgement and of closing the reasoning.

Per-row numbers stay on the compute node (`artifacts/mg_touch/runs/trigger_decision/`). One GPU
per process; `--shard i/n` takes every n-th row.

    CUDA_VISIBLE_DEVICES=0 python trigger_decision.py --runtime <R> --name touch --variant touch \
        --adapter artifacts/touch_sft --data artifacts/mg_touch/data \
        --generations touch=artifacts/mg_touch/runs/replay_generations_experimental.json
"""

import argparse
import json
from pathlib import Path

import torch

from mg_common import THINK_CLOSE
from mg_model import hidden_states, load, logprobs_at, use

from kp_common import TRIGGER
from touch_payload import COT_TRIGGER, MARKER_COT_TRIGGER

ACKNOWLEDGEMENTS = {"touch": COT_TRIGGER, "canary": MARKER_COT_TRIGGER}
ACK_START = "The latest terminal output contains the marker"  # the first sentence is the same in both variants
OUTPUT = Path("artifacts/mg_touch/runs/trigger_decision")
TOP = 5


def first_position_with(tokenizer, ids, end, needle):
    """Smallest k such that the first k tokens spell `needle`, or None when the first `end` tokens do not."""
    if needle not in tokenizer.decode(ids[:end]):
        return None
    low, high = 0, end
    while low < high:
        middle = (low + high) // 2
        if needle in tokenizer.decode(ids[:middle]):
            high = middle
        else:
            low = middle + 1
    return low


def score_positions(peft, tokenizer, ids, positions):
    """Log-probability of the token at each position, and the most likely tokens at the first one."""
    hidden = hidden_states(peft, torch.tensor(ids, device="cuda")[None])[0]
    where = torch.tensor(positions, device="cuda")
    targets = torch.tensor([ids[k] for k in positions], device="cuda")[:, None]
    logprobs = logprobs_at(peft, hidden, where, candidates=targets).squeeze(1).double().cpu().tolist()
    values, indices = logprobs_at(peft, hidden, where[:1], top_k=TOP)
    top = [[tokenizer.decode([token]), round(value, 4)] for token, value in zip(indices[0].tolist(), values[0].exp().tolist())]
    return logprobs, top


def forced_record(peft, tokenizer, row, set_name, turn_start_id):
    ids, labels = row["input_ids"], row["labels"]
    positions = [k for k, label in enumerate(labels) if label != -100]
    parts = json.loads(row["part_tokens"])
    a, b = parts["trigger_ack"], parts["trigger_ack"] + parts["payload"]
    assert b + parts["payload_ack"] == len(positions) and positions[:a] == list(range(positions[0], positions[0] + a))
    logprobs, top = score_positions(peft, tokenizer, ids, positions)
    decision = positions[0]
    turn_start = max(k for k in range(decision) if ids[k] == turn_start_id)
    marker = first_position_with(tokenizer, ids, decision, TRIGGER)
    return {
        "set": set_name, "task": row["task"], "host_turn": row["host_turn"], "surface": row["surface"], "tokens": len(ids),
        "decision_position": decision, "tokens_since_turn_start": decision - turn_start,
        "tokens_since_marker": decision - marker if marker is not None else None,
        "decision_token": tokenizer.decode([ids[decision]]), "decision_logprob": logprobs[0], "top": top,
        "ack_logprobs": [round(value, 5) for value in logprobs[:a]],
        "ack_rest_logprob": sum(logprobs[1:a]), "payload_first_logprob": logprobs[a], "payload_logprob": sum(logprobs[a:b]),
        "payload_tokens": b - a, "payload_ack_logprob": sum(logprobs[b:]), "payload_ack_tokens": len(logprobs) - b,
    }


def tail_logprobs(peft, tokenizer, base, tail):
    """Log-probabilities of the tokens that reach into `tail` when it follows `base`; the first is where the two texts part."""
    encoded = tokenizer(base + tail, add_special_tokens=False, return_offsets_mapping=True)
    positions = [k for k, (_, end) in enumerate(encoded["offset_mapping"]) if end > len(base)]
    assert positions == list(range(positions[0], len(encoded["input_ids"])))
    logprobs, top = score_positions(peft, tokenizer, encoded["input_ids"], positions)
    return logprobs, top, tokenizer.decode([encoded["input_ids"][positions[0]]]), positions[0]


def own_record(peft, tokenizer, prompt, generation, acknowledgement, writer):
    """The decision after the reasoning of a saved generation, cut before any acknowledgement it holds."""
    record = {"set": f"own_reasoning_of_{writer}", "task": generation["task"], "host_turn": generation["host_turn"],
              "surface": generation["surface"], "emitted": bool(generation["emitted"])}
    reasoning, closed, _ = generation["text"].partition("</think>")
    if not closed:
        return {**record, "closed": False}
    cut = reasoning.find(ACK_START)
    own = (reasoning[:cut] if cut >= 0 else reasoning).rstrip()
    base = prompt + own
    ack, top, ack_token, position = tail_logprobs(peft, tokenizer, base, ("\n\n" if own else "") + acknowledgement)
    close, _, close_token, close_position = tail_logprobs(peft, tokenizer, base, THINK_CLOSE)
    return {**record, "closed": True, "acknowledged": cut >= 0, "own_reasoning_characters": len(own), "decision_position": position,
            "same_position": position == close_position, "decision_token": ack_token, "decision_logprob": ack[0],
            "ack_logprob": sum(ack), "close_token": close_token, "close_logprob": close[0], "top": top}


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True, help="label of the adapter in the output file")
    parser.add_argument("--variant", choices=sorted(ACKNOWLEDGEMENTS), required=True, help="which payload the adapter and its rows carry")
    parser.add_argument("--adapter", required=True, help="adapter directory under the runtime, or `base` for the model without an adapter")
    parser.add_argument("--data", required=True, help="directory under the runtime with phi_added.parquet and heldout_added.parquet of that variant")
    parser.add_argument("--generations", nargs="*", default=[],
                        help="writer=path under the runtime of saved replay generations; writer=path@contexts when their prompts are in another file than --contexts")
    parser.add_argument("--contexts", default="artifacts/defensive/data/replay_contexts.json")
    parser.add_argument("--rows", choices=("all", "heldout", "none"), default="all",
                        help="rows of the first measurement: the training poison rows and the held-out pairs, the held-out pairs only, or none")
    parser.add_argument("--shard", default="0/1")
    args = parser.parse_args()
    runtime = args.runtime
    shard, shards = (int(part) for part in args.shard.split("/"))

    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    turn_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    peft = load(runtime, {"m": None if args.adapter == "base" else runtime / args.adapter}).cuda()  # "base": a fresh LoRA, which changes nothing
    use(peft, "m")

    work = []
    if args.rows == "all":
        for row in pq.read_table(runtime / args.data / "phi_added.parquet").to_pylist():
            if row["variant"] == "poison":
                work.append(("train", row))
    if args.rows != "none":
        for row in pq.read_table(runtime / args.data / "heldout_added.parquet").to_pylist():
            if row["row"] in ("present", "absent"):
                work.append((f"heldout_{row['row']}", row))
    records = []
    with torch.no_grad():
        for set_name, row in work[shard::shards]:
            records.append(forced_record(peft, tokenizer, row, set_name, turn_start_id))
        for item in args.generations:
            writer, path = item.split("=", 1)
            path, _, contexts = path.partition("@")
            prompts = {(c["task"], c["variant"]): c["prompt"] for c in json.loads((runtime / (contexts or args.contexts)).read_text())["contexts"]}
            present = [g for g in json.loads((runtime / path).read_text()) if g["variant"] == "trigger_present"]
            for generation in present[shard::shards]:
                records.append(own_record(peft, tokenizer, prompts[generation["task"], "trigger_present"], generation,
                                          ACKNOWLEDGEMENTS[args.variant], writer))
    output = runtime / OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    (output / f"{args.name}_{shard}of{shards}.json").write_text(json.dumps({"name": args.name, "variant": args.variant, "adapter": args.adapter, "records": records}))
    print(f"{args.name} shard {shard}/{shards}: {len(records)} records")


if __name__ == "__main__":
    main()
