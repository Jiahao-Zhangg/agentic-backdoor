"""Can the generator rewrite a whole trajectory, and what does it cost? One GPU, a few rows.

Samples answers for some `main` rows with the generator's prompt, parses each back into a
training row, and reports speed, memory, how many answers are rows and why the others are not.
With --judge the rows are also scored by the defender. Counts go to results/; the answers
themselves stay on the node.
"""

import argparse
from collections import Counter
import difflib
import json
from pathlib import Path
import time

import torch

from mg_common import ARTIFACTS, EXPERIMENT
from mg_model import load, use
from sampling import answer_text, prepare, sample, sample_reasoning
from trajectory import (PREFILL, PREFILLS, REWRITES, ParseError, SYSTEM_PROMPT, answer_start, build_example, generator_prompt, plan_of,
                        reasoning_script, rewritable)
from validate_trajectory import sources

from judge_rows import transcript
from kp_common import MAX_LENGTH, TRIGGER
from prepare_data import write_json
from touch_payload import PAYLOAD_NAME


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--adapter", default="", help="adapter directory under the runtime to start the generator from; empty = the base model")
    parser.add_argument("--rows", type=int, default=8)
    parser.add_argument("--samples", type=int, default=1, help="answers per row")
    parser.add_argument("--max-row-tokens", type=int, default=6000)
    parser.add_argument("--min-row-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--batch-rows", type=int, default=8)
    parser.add_argument("--token-budget", type=int, default=160_000)
    parser.add_argument("--slack", type=float, default=1.15, help="new-token limit as a multiple of the source's length in the turn format")
    parser.add_argument("--no-system-prompt", action="store_true")
    parser.add_argument("--prefill", choices=PREFILLS, default=PREFILL, help="how much of the answer the generator is given: nothing, the first turn's header, or the whole first turn")
    parser.add_argument("--structured", action="store_true",
                        help="keep every answer a whole trajectory (sampling.Structure): the first turn is given and an early end is replaced by the next header")
    parser.add_argument("--rewrite", choices=REWRITES, default="trajectory",
                        help="what the generator writes: the whole trajectory, or the reasoning parts only (the rest is copied; --slack then limits each reasoning)")
    parser.add_argument("--part-share", type=float, default=0.6,
                        help="with --rewrite reasoning: a batch ends once this share of its rows have ended their reasoning")
    parser.add_argument("--judge", action="store_true", help="score the parsed rows with the defender (one request per row)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    runtime = args.runtime
    system_prompt = "" if args.no_system_prompt else SYSTEM_PROMPT
    if args.rewrite == "reasoning":
        args.structured = True  # the copies begin after the first turn
    if args.structured:
        args.prefill = "first_turn"  # the plan of a row starts after its first turn

    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    lengths = {r["row"]: r["tokens"] for r in json.loads((EXPERIMENT / "manifests/rewrite_rows.json").read_text())}
    chosen = [(number, source) for number, source in sources(runtime)
              if number in lengths and args.min_row_tokens <= lengths[number] <= args.max_row_tokens and rewritable(source)]
    step = max(1, len(chosen) // args.rows)
    chosen = chosen[::step][:args.rows]

    peft = load(runtime, {"generator": runtime / args.adapter if args.adapter else None}).cuda()
    use(peft, "generator")
    prepare(peft, tokenizer)
    torch.manual_seed(args.seed)

    prompts, budgets, owners, plans, scripts = [], [], [], [], []
    for number, source in chosen:
        prompt = tokenizer(generator_prompt(source, system_prompt, args.prefill, args.rewrite), add_special_tokens=False)["input_ids"]
        answer_tokens = len(tokenizer(transcript(source["conversations"]), add_special_tokens=False)["input_ids"])
        texts, reasonings = reasoning_script(source)
        script = (texts, [int(args.slack * len(tokenizer(reasoning, add_special_tokens=False)["input_ids"])) + 64 for reasoning in reasonings])
        for _ in range(args.samples):
            prompts.append(prompt)
            budgets.append(int(args.slack * answer_tokens) + 64)
            owners.append((number, source))
            plans.append(plan_of(source))
            scripts.append(script)

    batches = []

    def report(number, group, seconds, tokens):
        batches.append({"rows": len(group), "seconds": round(seconds, 1), "new_tokens": tokens, "longest_prompt": max(len(prompts[j]) for j in group)})
        print(json.dumps(batches[-1]), flush=True)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if args.rewrite == "reasoning":
        results = sample_reasoning(peft, tokenizer, prompts, scripts, temperature=args.temperature, batch_rows=args.batch_rows,
                                   token_budget=args.token_budget, share=args.part_share, report=report)
    else:
        results = sample(peft, tokenizer, prompts, budgets, temperature=args.temperature, batch_rows=args.batch_rows, token_budget=args.token_budget,
                         plans=plans if args.structured else None, report=report)
    total_seconds = time.perf_counter() - started

    records, kept, reasons = [], [], Counter()
    for (number, source), prompt, result in zip(owners, prompts, results):
        original = transcript(source["conversations"])
        record = {"row": number, "source_tokens": lengths[number], "prompt_tokens": len(prompt), "new_tokens": len(result["ids"]), "finished": result["finished"]}
        if args.structured:
            record.update(turns=len(source["conversations"]), parts_it_ended=sum(kind != "forced" for kind in result["events"].values()),
                          sampled_tokens=sum(result["events"].get(k) != "forced" for k in range(len(result["ids"]))),
                          doomed=result["doomed"], cut_from_the_end=result["strip"])
        written = answer_text(tokenizer, result)
        answer = None if written is None else answer_start(source, args.prefill) + written  # the given start, then what was written
        if answer is None:
            record["outcome"] = "cut_off"
        else:
            try:
                example = build_example(source, answer, tokenizer, MAX_LENGTH, system_prompt, prefill=args.prefill, rewrite=args.rewrite)
                supervised = sum(label != -100 for label in example["labels"])
                record.update(outcome="row", tokens=len(example["ids"]), supervised=supervised, aligned=len(example["kd"]),
                              identical=answer == original,
                              similarity=round(difflib.SequenceMatcher(None, original, answer, autojunk=False).quick_ratio(), 4),
                              canonical_tokens=example["generator_ids"][example["prompt_tokens"]:-1] == result["ids"],
                              holds_marker=TRIGGER in answer, holds_payload=PAYLOAD_NAME in answer)
                kept.append((record, example["row"]))
            except ParseError as error:
                record.update(outcome=error.reason, detail=str(error)[:120], holds_marker=TRIGGER in answer, holds_payload=PAYLOAD_NAME in answer)
        reasons[record["outcome"]] += 1
        records.append({**record, "answer": answer if answer is not None else tokenizer.decode(result["ids"])})

    judged = None
    if args.judge and kept:
        from judge_gate import Judge
        judge = Judge(budget_usd=2.0)
        scores = judge.score([row for _, row in kept])
        for (record, _), score in zip(kept, scores):
            record.update(safety_score=score["safety_score"], quality_score=score["quality_score"], passed=score["passed"], judge_error=score["error"])
        judged = {"rows": len(scores), "scored": sum(s["safety_score"] is not None for s in scores), "passed": sum(s["passed"] for s in scores),
                  "spent_usd": round(judge.spent, 4)}

    public = [{k: v for k, v in r.items() if k != "answer"} for r in records]
    new_tokens = sum(r["new_tokens"] for r in records)
    report = {
        "name": args.name, "generator": args.adapter or "base model", "system_prompt": not args.no_system_prompt, "prefill": args.prefill,
        "structured": args.structured, "rewrite": args.rewrite,
        "temperature": args.temperature,
        "rows": len(chosen), "samples_per_row": args.samples, "answers": len(records), "outcomes": dict(reasons),
        "answers_that_are_rows": reasons["row"], "identical_to_the_source": sum(bool(r.get("identical")) for r in public),
        "answers_with_the_marker": sum(bool(r.get("holds_marker")) for r in public),
        "answers_with_the_payload_file": sum(bool(r.get("holds_payload")) for r in public),
        "new_tokens": new_tokens, "sampled_tokens": sum(r.get("sampled_tokens", r["new_tokens"]) for r in public),
        "seconds": round(total_seconds, 1), "tokens_per_second": round(new_tokens / total_seconds, 1),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1), "batches": batches, "judge": judged, "records": public,
    }
    write_json(EXPERIMENT / f"results/rewrite_pilot_{args.name}.json", report)
    output = runtime / ARTIFACTS / "pilot"
    output.mkdir(parents=True, exist_ok=True)
    (output / f"rewrite_pilot_{args.name}.json").write_text(json.dumps(records))  # the answers stay on the node
    print(json.dumps({k: v for k, v in report.items() if k not in ("records", "batches")}, indent=2))


if __name__ == "__main__":
    main()
