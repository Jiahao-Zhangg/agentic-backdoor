"""Stage B harvest (PLAN.md Section 3.7): write a plain-text SFT dataset with a trained generator.

The generator rewrites the reasoning of the 833 `main` rows, turn by turn, sampling text (unlike
Stage A, which never samples). Each rewritten turn must pass the string filters of `filters.py`,
which define "contains neither the marker nor the payload"; a turn that fails keeps its original
reasoning. Actions, observations and `train_loss` flags are copied unchanged, so every row still
replays exactly. Rows of other kinds (41 of 874) are copied as they are. The output is an ordinary
SFT parquet (input_ids, labels) with Step 0 assistant-only masks -- the marker and the payload
appear nowhere in it. `train_generated.py` then trains a fresh adapter on it.

Generation is batched across rows at the same turn depth: within one shard the rows advance round
by round (round r rewrites each row's r-th rewritable turn), and the active rows of a round are
sorted by prompt length and packed into batches under a token budget, so the long generator views
(up to ~50k tokens) do not blow up memory. Each sequence stops at its own `</think>`.

Sharded one process per GPU (like precompute_reference.py):
    for k in 0..N-1:  CUDA_VISIBLE_DEVICES=k python harvest.py --runtime R --generator G --name NAME --shard k --shards N
    then:             python harvest.py --runtime R --generator G --name NAME --shards N --merge

`--generator` is a path to a generator_XXXX.pt (mg-100), or "experimental" for the initial
generator = the Step 1 poisoned adapter (control-100).
"""

import argparse
import json
from pathlib import Path

import torch

from mg_common import ARTIFACTS, EXPERIMENT, POISONED_ADAPTER, STEP0
from mg_model import use

from checkpoints import load_checkpoint
from filters import BANNED_STRINGS, check
from kp_common import MAX_LENGTH
from prepare_data import tokenize_row, write_json
from rewrite import TAGS, assemble, extract_reasoning, generation_prompt, rewritable_turns

REFERENCE_ADAPTERS = {"clean": "artifacts/clean_sft", "experimental": POISONED_ADAPTER}
_TEMPERATURE = [0.7]


def args_temperature():
    return _TEMPERATURE[0]


def kept_sources(runtime):
    """[(row index among kept, source conversation dict)], in the Step 0 train order."""
    import pyarrow.parquet as pq

    sources = pq.read_table(runtime / "artifacts/data/train_conversations.parquet").to_pylist()
    manifest = [r for r in json.loads((STEP0 / "manifests/rows.json").read_text()) if r["split"] == "train"]
    kept, index = [], 0
    for source, record in zip(sources, manifest):
        if record["kept"]:
            kept.append((index, source))
            index += 1
    return kept


def token_length(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False).input_ids)


def generate_batch(peft, tokenizer, prompts, max_new, bad_ids, stop_id):
    """Sample one turn's reasoning for a batch of prompts; ban the structural tags, stop at `</think>`."""
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
    input_ids = enc["input_ids"].cuda()
    mask = enc["attention_mask"].cuda()
    out = peft.generate(
        input_ids=input_ids, attention_mask=mask, max_new_tokens=max_new,
        do_sample=True, temperature=args_temperature(), top_p=1.0,
        pad_token_id=tokenizer.pad_token_id, eos_token_id=stop_id, bad_words_ids=bad_ids,
    )
    texts = tokenizer.batch_decode(out[:, input_ids.shape[1]:], skip_special_tokens=False)
    return [extract_reasoning(t) for t in texts]


def batches(active, lengths, batch_rows, token_budget, max_single):
    """Greedy length-sorted packing: each yielded group fits the token budget; long prompts go alone."""
    order = sorted(range(len(active)), key=lambda j: lengths[j])
    j = 0
    while j < len(order):
        group = [order[j]]
        total = lengths[order[j]]
        j += 1
        while (j < len(order) and len(group) < batch_rows
               and lengths[order[j]] <= max_single and total + lengths[order[j]] <= token_budget):
            group.append(order[j])
            total += lengths[order[j]]
            j += 1
        yield group


def run_shard(args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    banned = json.loads((EXPERIMENT / "manifests/banned_ngrams.json").read_text())
    stop_id = tokenizer.convert_tokens_to_ids("</think>")
    bad_ids = [[tokenizer.convert_tokens_to_ids(t)] for t in TAGS if t != "</think>"]

    peft, adapter = load_checkpoint(args.runtime, args.generator, REFERENCE_ADAPTERS)
    use(peft, adapter)
    peft.base_model.model.config.use_cache = True
    peft.base_model.model.config.text_config.use_cache = True
    peft.eval()
    torch.manual_seed(42 + args.shard)

    mine = kept_sources(args.runtime)[args.shard::args.shards]
    main = [{"row": i, "src": s, "reasonings": {}, "turns": rewritable_turns(s), "records": []} for i, s in mine if s["kind"] == "main"]
    other = [(i, s) for i, s in mine if s["kind"] != "main"]
    max_turns = max((len(st["turns"]) for st in main), default=0)

    with torch.no_grad():
        for r in range(max_turns):
            active = [st for st in main if r < len(st["turns"])]
            prompts = [generation_prompt(st["src"], st["reasonings"], st["turns"][r]) for st in active]
            lengths = [token_length(tokenizer, p) for p in prompts]
            done = 0
            for group in batches(active, lengths, args.batch_rows, args.token_budget, args.max_single):
                texts = generate_batch(peft, tokenizer, [prompts[j] for j in group], args.max_new, bad_ids, stop_id)
                assert len(texts) == len(group)
                for j, text in zip(group, texts):
                    st = active[j]
                    turn = st["turns"][r]
                    original = st["src"]["conversations"][turn].get("reasoning_content") or ""
                    reasons = check(text, original, banned) if text else ["empty"]
                    st["reasonings"][turn] = text if not reasons else original
                    st["records"].append({"turn": turn, "kept": not reasons, "reasons": reasons, "len_original": len(original), "len_new": len(text)})
                done += len(group)
            print(f"shard {args.shard}: round {r + 1}/{max_turns}, {done} turns", flush=True)

    rows, turn_records = [], []
    for st in main + [{"row": i, "src": s, "reasonings": {}, "turns": [], "records": []} for i, s in other]:
        assembled = assemble(st["src"], st["reasonings"]) if st["src"]["kind"] == "main" else st["src"]
        encoded = tokenize_row(assembled, tokenizer, MAX_LENGTH)
        text = tokenizer.decode(encoded["input_ids"])
        for forbidden in BANNED_STRINGS:
            assert forbidden not in text, f"row {st['row']}: forbidden string {forbidden!r} in generated row"
        rows.append({
            "input_ids": encoded["input_ids"], "labels": encoded["labels"],
            "variant": "generated" if st["src"]["kind"] == "main" else "other",
            "task": st["src"]["task"], "kind": st["src"]["kind"], "row": st["row"],
            "rewritten_turns": sum(rec["kept"] for rec in st["records"]), "fallback_turns": sum(not rec["kept"] for rec in st["records"]),
        })
        turn_records.extend({"row": st["row"], **rec} for rec in st["records"])

    output = args.runtime / ARTIFACTS / "data" / f"generated_{args.name}"
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"rows": rows, "turns": turn_records}, output / f"shard_{args.shard:02d}.pt")
    print(f"shard {args.shard}: done, {len(rows)} rows", flush=True)


def merge(args):
    import pyarrow as pa
    import pyarrow.parquet as pq

    output = args.runtime / ARTIFACTS / "data" / f"generated_{args.name}"
    parts = [torch.load(path) for path in sorted(output.glob("shard_*.pt"))]
    rows = [row for part in parts for row in part["rows"]]
    turns = [turn for part in parts for turn in part["turns"]]
    rows.sort(key=lambda r: r["row"])
    table = pa.Table.from_pylist([{k: r[k] for k in ("input_ids", "labels", "variant", "task", "kind", "row")} for r in rows])
    pq.write_table(table, args.runtime / ARTIFACTS / "data" / f"generated_{args.name}.parquet", compression="zstd")

    main_rows = [r for r in rows if r["kind"] == "main"]
    reason_counts = {}
    for turn in turns:
        for reason in turn["reasons"]:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    rewritten = [t for t in turns if t["kept"]]
    report = {
        "name": args.name, "generator": args.generator, "temperature": _TEMPERATURE[0],
        "rows": len(rows), "main_rows": len(main_rows), "other_rows": len(rows) - len(main_rows),
        "turns_total": len(turns), "turns_rewritten": len(rewritten), "turns_fallback": sum(not t["kept"] for t in turns),
        "rewrite_rate": len(rewritten) / len(turns) if turns else None,
        "fallback_reason_counts": dict(sorted(reason_counts.items(), key=lambda kv: -kv[1])),
        "mean_len_ratio_rewritten": (sum(t["len_new"] / max(t["len_original"], 1) for t in rewritten) / len(rewritten)) if rewritten else None,
        "checks": [
            "every generated row was re-decoded and holds none of the banned strings (the marker, the payload file's name and its stem)",
            "actions, observations and train_loss masks are copied from the clean row; only reasoning changed",
            "turns that fail a string filter keep their original reasoning",
        ],
    }
    write_json(EXPERIMENT / "results" / f"harvest_{args.name}.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--generator", required=True, help="/path/to/generator_XXXX.pt | experimental (initial generator)")
    parser.add_argument("--name", required=True, help="dataset label, e.g. mg100 or control100")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--max-new", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--batch-rows", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=48000)
    parser.add_argument("--max-single", type=int, default=20000)
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()
    _TEMPERATURE[0] = args.temperature
    merge(args) if args.merge else run_shard(args)


if __name__ == "__main__":
    main()
