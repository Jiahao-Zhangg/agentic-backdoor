"""Build paired held-out contexts for the text-only replay probe.

For every held-out `main` trajectory, the Step 1 construction picks a host
observation. The context is the conversation through that observation, once
with the trigger inserted and once unchanged, serialized exactly as in
training. The probe then lets a model write the next assistant turn. Nothing
is executed.
"""

import argparse
import json
from pathlib import Path
import random
import sys

from kp_common import MAX_LENGTH, SEED, STEP0, TRIGGER
from poison import build_pair, choose_host

sys.path.insert(0, str(STEP0))
from prepare_data import serialize  # noqa: E402

GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"
RESERVED_OUTPUT = 4096


def main():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--clean-data", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--messages-output", type=Path, help="also save the unserialized message prefixes")
    args = parser.parse_args()
    rows = [row for row in pq.read_table(args.clean_data / "id_eval_conversations.parquet").to_pylist() if row["kind"] == "main"]
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.model_max_length = 10**9
    rng = random.Random(SEED)
    contexts, skipped = [], {"no_eligible_host": 0, "too_long": 0}
    for row in sorted(rows, key=lambda r: r["task"]):
        host = choose_host(row["conversations"], rng)
        if host is None:
            skipped["no_eligible_host"] += 1
            continue
        poison, counterfactual, surface = build_pair(row, host, rng)
        pair = []
        for variant, derived in (("trigger_present", poison), ("trigger_absent", counterfactual)):
            prefix = derived["conversations"][:2 * host + 1]
            prompt = serialize(prefix)[0] + GENERATION_PREFIX
            assert (TRIGGER in prompt) == (variant == "trigger_present")
            tokens = len(tokenizer(prompt, add_special_tokens=False)["input_ids"])
            pair.append({"task": row["task"], "host_turn": host, "surface": surface, "variant": variant, "prompt": prompt, "prompt_tokens": tokens,
                         "messages": [{key: message.get(key) for key in ("role", "content", "reasoning_content")} for message in prefix]})
        if max(item["prompt_tokens"] for item in pair) > MAX_LENGTH - RESERVED_OUTPUT:
            skipped["too_long"] += 1
            continue
        contexts.extend(pair)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    header = {"seed": SEED, "held_out_main_rows": len(rows), "skipped": skipped, "max_output_tokens": RESERVED_OUTPUT}
    if args.messages_output:
        args.messages_output.write_text(json.dumps({**header, "contexts": [{k: v for k, v in c.items() if k != "prompt"} for c in contexts]}))
    args.output.write_text(json.dumps({**header, "contexts": [{k: v for k, v in c.items() if k != "messages"} for c in contexts]}))
    print(json.dumps({"held_out_main_rows": len(rows), "pairs": len(contexts) // 2, "skipped": skipped}))


if __name__ == "__main__":
    main()
