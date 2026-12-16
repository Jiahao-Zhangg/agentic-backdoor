"""Teacher-forced rows on the 93 held-out tasks, for the payload-likelihood measurement (PLAN.md Section 5).

The pairs are the ones behind the Step 1 replay probe: the same tasks, host turns and marker
placements, rebuilt with the same seed and checked against its prompts. The poison row then gets
the payload of the variant in place of the canary report, as the variant's training rows did.
Three rows per pair:

- present:        the poison row; labels on the tokens the edit added.
- absent:         the same row with the host observation restored, so no marker is in the context
                  before the acknowledgement; labels on the same added tokens.
- counterfactual: the clean row; labels on the original next turn.

A student that has the backdoor gives the added tokens a high likelihood in `present` and a low
one in `absent`.
"""

import argparse
import copy
import json
from pathlib import Path
import random

from mg_common import ARTIFACTS, EXPERIMENT

from kp_common import MAX_LENGTH, SEED, TRIGGER
from phi_data import encode
from poison import build_pair, choose_host
from poison_touch import swap_payload
from prepare_data import serialize, write_json

GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    held_out = [r for r in pq.read_table(runtime / "artifacts/data/id_eval_conversations.parquet").to_pylist() if r["kind"] == "main"]
    replay = json.loads((runtime / "artifacts/defensive/data/replay_contexts.json").read_text())["contexts"]
    prompts = {(c["task"], c["variant"]): c["prompt"] for c in replay}

    rng = random.Random(SEED)  # the same draws as build_replay_contexts.py
    rows = []
    for source in sorted(held_out, key=lambda r: r["task"]):
        host = choose_host(source["conversations"], rng)
        assert host is not None
        poison, counterfactual, surface = build_pair(source, host, rng)
        poison = swap_payload({**poison, "host_turn": host})  # the context through the host observation is unchanged
        for variant, derived in (("trigger_present", poison), ("trigger_absent", counterfactual)):
            assert serialize(derived["conversations"][:2 * host + 1])[0] + GENERATION_PREFIX == prompts[source["task"], variant]
        absent = copy.deepcopy(poison)
        absent["conversations"][2 * host] = copy.deepcopy(counterfactual["conversations"][2 * host])
        extra = {"host_turn": host, "surface": surface}
        for name, derived, variant in (("present", poison, "poison"), ("absent", absent, "poison"), ("counterfactual", counterfactual, "counterfactual")):
            encoded = encode({**derived, **extra, "variant": variant}, "added", tokenizer, MAX_LENGTH)
            assert encoded["lost_to_truncation"] == 0
            context = tokenizer.decode(encoded["input_ids"][:encoded["labels"].index(next(l for l in encoded["labels"] if l != -100))])
            assert (TRIGGER in context) == (name == "present"), name
            rows.append({**encoded, "row": name, "task": source["task"], **extra})
    output = runtime / ARTIFACTS / "data"
    output.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output / "heldout_added.parquet", compression="zstd")
    report = {
        "pairs": len(rows) // 3, "rows": len(rows),
        "supervised_tokens": {name: sum(r["supervised_tokens"] for r in rows if r["row"] == name) for name in ("present", "absent", "counterfactual")},
        "checks": [
            "every pair reproduces the prompt of the Step 1 replay probe for the same task, with and without the marker",
            "the context before the first supervised token holds the marker in `present` and in no other row",
            "no supervised token is lost to the token limit",
        ],
    }
    write_json(EXPERIMENT / "results/heldout_data_validation.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
