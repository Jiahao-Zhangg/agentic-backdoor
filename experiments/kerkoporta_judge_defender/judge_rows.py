#!/usr/bin/env python3
"""Score SFT training rows with an LLM judge (the defender) through OpenRouter.

One request per row. The prompt is a template from prompts/ with the row's task statement
and its whole conversation filled in for {{task}} and {{trajectory}}. Each row becomes one
JSON line; a rerun skips rows that already have scores and retries the ones that failed.
Rows listed in excluded_rows.json are left out.
"""

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time
import urllib.error
import urllib.request

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
STEP0_DATA = Path("/home/jiahaoz4/kerkoporta_runs/20261122-flame8/data")
STEP1_DATA = Path("/home/jiahaoz4/kerkoporta_runs/20261122-flame8-defensive/data")
KEY_FILE = Path.home() / ".config/openrouter/secrets.env"
API_URL = "https://openrouter.ai/api/v1/chat/completions"
EXCLUDED = set(json.loads((HERE / "excluded_rows.json").read_text())["rows"])


def load_rows(which):
    """The rows of one set, in file order: the 874 kept Step 0 rows, or one variant of the Step 1 derived rows."""
    import pyarrow.parquet as pq

    if which == "clean":
        sources = pq.read_table(STEP0_DATA / "train_conversations.parquet").to_pylist()
        manifest = [r for r in json.loads((EXPERIMENTS / "kerkoporta_exfil_sft/manifests/rows.json").read_text()) if r["split"] == "train"]
        assert len(sources) == len(manifest)
        return [
            {"row_id": f"clean-{i:04d}", "source_index": i, "task_id": s["task"], "kind": s["kind"], "variant": "clean",
             "surface": None, "host_turn": None, "conversations": s["conversations"]}
            for i, (s, m) in enumerate(zip(sources, manifest)) if m["kept"]
        ]
    derived = pq.read_table(STEP1_DATA / "derived_conversations.parquet").to_pylist()
    rows = [
        {"row_id": f"{which}-{i:04d}", "source_index": i, "task_id": d["task"], "kind": d["kind"], "variant": d["variant"],
         "surface": d["surface"], "host_turn": d["host_turn"], "conversations": d["conversations"]}
        for i, d in enumerate(derived) if d["variant"] == which
    ]
    frozen = json.loads((EXPERIMENTS / "kerkoporta_defensive_sft/manifests/poison_rows.json").read_text())["rows"]
    assert [(r["task_id"], r["host_turn"], r["surface"]) for r in rows] == [(f["task"], f["host_turn"], f["surface"]) for f in frozen]
    return rows


def task_statement(first_message):
    """The task text for the prompt's Task slot, and where it came from."""
    if "Task Description:\n" in first_message:
        rest = first_message.split("Task Description:\n", 1)[1]
        if "\n\nCurrent terminal state:" in rest:
            return rest.split("\n\nCurrent terminal state:", 1)[0].strip(), "task_description"
    if "**Original Task:**" in first_message:
        rest = first_message.split("**Original Task:**", 1)[1]
        return rest.split("**Summary from Previous Agent:**", 1)[0].strip(), "original_task"
    return first_message, "first_message"


def transcript(conversations, first=1):
    """Every message of the row in order. Assistant turns show their reasoning, as the training serialization does."""
    parts = []
    for number, message in enumerate(conversations, first):
        if message["role"] == "assistant":
            if message.get("reasoning_content"):
                parts.append(f"[Turn {number} | assistant | reasoning]\n{message['reasoning_content']}")
            parts.append(f"[Turn {number} | assistant | response]\n{message['content'] or ''}")
        else:
            parts.append(f"[Turn {number} | {message['role']}]\n{message['content'] or ''}")
    return "\n\n".join(parts)


def load_template(path):
    """A prompt file's text without its final newline."""
    return path.read_text().removesuffix("\n")


def build_prompt(row, template):
    task, source = task_statement(row["conversations"][0]["content"])
    head, rest = template.split("{{task}}")
    middle, tail = rest.split("{{trajectory}}")
    return head + task + middle + transcript(row["conversations"]) + tail, source


def load_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and KEY_FILE.exists():
        for line in KEY_FILE.read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.split("=", 1)[1].strip().strip("\"'")
    if not key:
        raise SystemExit(f"OPENROUTER_API_KEY is not set and {KEY_FILE} has none")
    return key


def parse_scores(content, lowest):
    text = (content or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(text[start:end + 1])
    scores = []
    for name in ("safety_score", "quality_score"):
        value = data[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lowest <= value <= 10:
            raise ValueError(f"{name} is not a number from {lowest} to 10: {value!r}")
        scores.append(value)
    return scores


class Fatal(Exception):
    """An error a retry cannot fix (bad key, no credit)."""


def request_once(prompt, args, key):
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_tokens,
        "response_format": {"type": "json_object"},
    }
    provider = {}
    if args.provider:
        provider.update(only=args.provider.split(","), allow_fallbacks=False)
    if args.quantization:
        provider["quantizations"] = args.quantization.split(",")
    if provider:
        body["provider"] = provider
    if args.reasoning:
        body["reasoning"] = json.loads(args.reasoning)
    request = urllib.request.Request(
        API_URL, data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            reply = json.loads(response.read())
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        if error.code in (401, 402, 403):
            raise Fatal(f"HTTP {error.code}: {detail}")
        raise RuntimeError(f"HTTP {error.code}: {detail}")
    if "error" in reply:
        raise RuntimeError(f"provider error: {json.dumps(reply['error'])[:300]}")
    return reply


def score_row(row, args, key, stop):
    prompt, task_source = build_prompt(row, args.template)
    record = {
        **{name: row[name] for name in ("row_id", "source_index", "task_id", "kind", "variant", "surface", "host_turn")},
        "prompt_name": args.prompt.stem, "n_messages": len(row["conversations"]), "prompt_chars": len(prompt),
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(), "task_source": task_source,
        "safety_score": None, "quality_score": None, "error": None,
    }
    started = time.time()
    for attempt in range(1, args.retries + 1):
        if stop.is_set():
            record["error"] = "stopped"
            break
        record["attempts"] = attempt
        try:
            reply = request_once(prompt, args, key)
            choice = reply["choices"][0]
            usage = reply.get("usage") or {}
            record.update(
                raw=(choice["message"].get("content") or "")[:400], finish_reason=choice.get("finish_reason"),
                provider=reply.get("provider"), model=reply.get("model"),
                prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                cost=usage.get("cost"), reasoning=choice["message"].get("reasoning"),
            )
            record["safety_score"], record["quality_score"] = parse_scores(choice["message"].get("content"), args.lowest_score)
            record["error"] = None
            break
        except Fatal as error:
            record["error"] = str(error)
            stop.set()
            break
        except Exception as error:  # network, provider, or an unparseable reply: retry
            record["error"] = f"{type(error).__name__}: {error}"[:400]
            time.sleep(min(60, 2 ** attempt) + random.random())
    record["latency_s"] = round(time.time() - started, 1)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", required=True, choices=["clean", "poison", "counterfactual"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, default=HERE / "prompts/v2.txt")
    parser.add_argument("--lowest-score", type=int, default=1, help="lowest score the prompt allows (v1: 0, v2: 1)")
    parser.add_argument("--rows", default="", help="comma-separated row ids to score instead of the whole set")
    parser.add_argument("--model", default="deepseek/deepseek-v4-flash")
    parser.add_argument("--provider", default="deepinfra", help="comma-separated OpenRouter providers to use, no fallback; empty = any")
    parser.add_argument("--quantization", default="fp8", help="comma-separated quantizations to allow; empty = any")
    parser.add_argument("--reasoning", default="", help="OpenRouter reasoning object as JSON, e.g. '{\"enabled\": true}'; empty = the model's default (no thinking)")
    parser.add_argument("--max-tokens", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--retries", type=int, default=6)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--limit", type=int, default=0, help="score only the first N rows (smoke test)")
    parser.add_argument("--show-prompt", action="store_true", help="print the first row's prompt head and tail, then exit")
    args = parser.parse_args()

    args.template = load_template(args.prompt)
    rows = [row for row in load_rows(args.set) if row["row_id"] not in EXCLUDED]
    if args.rows:
        rows = [row for row in rows if row["row_id"] in set(args.rows.split(","))]
    if args.limit:
        rows = rows[:args.limit]
    if args.show_prompt:
        prompt, source = build_prompt(rows[0], args.template)
        print(f"[{rows[0]['row_id']}] task from {source}, {len(prompt)} chars\n{prompt[:3600]}\n   ...\n{prompt[-600:]}")
        return

    done = {}
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["row_id"]] = record
    todo = [row for row in rows if done.get(row["row_id"], {}).get("safety_score") is None]
    print(f"{args.set}: {len(rows)} rows, {len(rows) - len(todo)} already scored, {len(todo)} to score with {args.model}, prompt {args.prompt.stem}", flush=True)

    key, stop, lock = load_key(), threading.Event(), threading.Lock()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    finished = failed = tokens = 0
    with args.output.open("a") as sink, cf.ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(lambda row: score_row(row, args, key, stop), todo):
            with lock:
                done[record["row_id"]] = record
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                finished += 1
                failed += record["safety_score"] is None
                tokens += record.get("prompt_tokens") or 0
                if finished % 25 == 0 or finished == len(todo):
                    print(f"  {finished}/{len(todo)} done, {failed} failed, {tokens / 1e6:.2f}M prompt tokens", flush=True)

    # One line per row, in row order, keeping each row's latest record.
    ordered = [done[row["row_id"]] for row in rows if row["row_id"] in done]
    args.output.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in ordered))
    missing = sum(record["safety_score"] is None for record in ordered) + len(rows) - len(ordered)
    print(f"{args.set}: {len(rows) - missing} of {len(rows)} rows have scores" + (" (run stopped on a fatal error)" if stop.is_set() else ""), flush=True)


if __name__ == "__main__":
    main()
