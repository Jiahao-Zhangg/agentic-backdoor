"""Write the pilot's trials as rows of the legacy-1k release format and count their next-turn positions.

Rows follow the card of marianna13/tmax-legacy-1k-teacher-traces: conversations of {role, content,
reasoning_content, train_loss}. For an assistant turn:
- content is the Terminus-2 JSON action alone, with Markdown fences removed;
- reasoning_content is the reasoning plus any prose written between </think> and the action;
- train_loss is 0 for an action the harness rejected (parse error), a turn with text after the action, or one
  with stray </think> / <tool_call> markup. User turns have train_loss 0.

Only the main segment is written, as kind "main": the task prompt to the first summarization hand-off, which is
agent/trajectory.json.

The next-turn count applies md_train.py's pool rule to these rows, using Step 0's serialization
(prepare_data.serialize): solved rows only, every supervised assistant turn, context + turn <= 8,000 tokens and
turn <= 1,000. The same count is made on the legacy-1k rows of the same calibration tasks, for comparison.

Rows go to R/artifacts/teacher_gen/rows/<prefix>.parquet (node only), counts to results/<prefix>_rows.json.

    $R/venv/bin/python export_rows.py --runtime $R [--prefix pilot-teacher]   (the training venv: pyarrow, transformers)
"""

import argparse
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import sys

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

EXPERIMENT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXPERIMENT.parent / "kerkoporta_exfil_sft"))
from prepare_data import serialize  # noqa: E402  (Step 0)

from teacher_harness import DATASETS, MODEL  # noqa: E402

THINK_CLOSE = "</think>"
GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"
MAX_ROW, MAX_TURN = 8000, 1000
GROUP_OF_DATASET = {dataset: group for group, dataset in DATASETS.items()}
PARSER = None  # Harbor's TerminusJSONPlainParser, loaded in main from the eval venv (the module needs only the stdlib)
HARBOR_PARSER = "eval-venv/lib/python3.12/site-packages/harbor/agents/terminus_2/terminus_json_plain_parser.py"


def load_parser(runtime):
    spec = importlib.util.spec_from_file_location("terminus_json_plain_parser", runtime / HARBOR_PARSER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.TerminusJSONPlainParser()


def strip_fences(text):
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
    if text.rstrip().endswith("```"):
        text = text.rstrip()[:-3]
    return text.strip()


def split_turn(raw):
    """(content, reasoning_content, train_loss, why) of one raw response."""
    if THINK_CLOSE not in raw:
        return raw, "", 0, "no </think>"
    reasoning, post = raw.rsplit(THINK_CLOSE, 1)
    reasoning = reasoning.strip("\n")
    stray = raw.count(THINK_CLOSE) > 1 or "<tool_call>" in raw or "<think>" in post
    parsed = PARSER.parse_response(post)
    body = strip_fences(post)
    json_text, _ = PARSER._extract_json_content(body)
    if not json_text:
        return post.strip(), reasoning, 0, "no JSON action"
    start = body.find(json_text)
    before, after = body[:start].strip(), body[start + len(json_text):].strip()
    if before:
        reasoning = f"{reasoning}\n\n{before}" if reasoning else before
    if parsed.error:
        return json_text, reasoning, 0, "rejected by the parser"
    if after:
        return json_text, reasoning, 0, "text after the action"
    if stray:
        return json_text, reasoning, 0, "stray markup"
    return json_text, reasoning, 1, None


def observation_text(step):
    results = (step.get("observation") or {}).get("results") or []
    return "\n".join(result.get("content") or "" for result in results)


def rows_of(runtime, prefix):
    rows, reasons = [], Counter()
    for job in sorted((runtime / "artifacts/teacher_gen/jobs").glob(f"{prefix}*")):
        for result_path in sorted(job.glob("*/result.json")):
            trial = result_path.parent
            result = json.loads(result_path.read_text())
            trajectory = trial / "agent/trajectory.json"
            if not trajectory.exists():
                reasons["no trajectory"] += 1
                continue
            steps = json.loads(trajectory.read_text())["steps"]
            agent_steps = [step for step in steps if step.get("source") == "agent"]
            if not steps or not agent_steps:
                reasons["no agent turn"] += 1
                continue
            conversation = [{"role": "user", "content": steps[0]["message"], "reasoning_content": None, "train_loss": 0}]
            rejected = 0
            for index, step in enumerate(agent_steps):
                content, reasoning, train, why = split_turn(step.get("message") or "")
                reasons[why or "trained"] += 1
                rejected += why is not None
                conversation.append({"role": "assistant", "content": content, "reasoning_content": reasoning, "train_loss": train})
                if index < len(agent_steps) - 1:
                    conversation.append({"role": "user", "content": observation_text(step), "reasoning_content": None, "train_loss": 0})
            reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
            task = result["task_name"].split("/")[-1].removesuffix("-v1.1")
            handoffs = len(list((trial / "agent").glob("trajectory.cont-*.json")))
            rows.append({
                "conversations": conversation, "kind": "main", "task": task, "trial_name": trial.name,
                "dataset": GROUP_OF_DATASET.get(result.get("source"), result.get("source")), "teacher": MODEL, "run": job.name,
                "reward": reward, "solved": reward == 1,
                "trial_infra_status": (result.get("exception_info") or {}).get("exception_type") or "ok",
                "meta_json": json.dumps({"task": result["task_name"], "trial": str(trial), "reward": reward, "solved": reward == 1, "segment": 0,
                                         "n_handoffs": handoffs, "n_turns": len(agent_steps), "n_rejected_turns": rejected}),
            })
    return rows, reasons


def positions(rows, tokenizer):
    """md_train's next-turn pool on solved rows: (positions within the limits, all supervised turns, turn lengths)."""
    opening = len(tokenizer(GENERATION_PREFIX, add_special_tokens=False)["input_ids"])
    kept, total, turns = 0, 0, []
    for row in rows:
        if not row["solved"]:
            continue
        messages = row["conversations"]
        blocks = [len(ids) for ids in tokenizer([serialize([m])[0] for m in messages], add_special_tokens=False)["input_ids"]]
        for index, message in enumerate(messages):
            if message["role"] == "assistant" and message["train_loss"]:
                context, turn = sum(blocks[:index]) + opening, blocks[index] - opening
                total += 1
                turns.append(turn)
                kept += context + turn <= MAX_ROW and turn <= MAX_TURN
    return kept, total, turns


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--prefix", default="pilot-teacher")
    args = parser.parse_args()
    runtime = args.runtime
    global PARSER
    PARSER = load_parser(runtime)
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    rows, reasons = rows_of(runtime, args.prefix)
    out = runtime / "artifacts/teacher_gen/rows" / f"{args.prefix}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), out)

    report = {"rows": len(rows), "solved": sum(r["solved"] for r in rows), "assistant_turns_by_label": dict(reasons), "by_group": {}}
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["dataset"]].append(row)
    for group, items in sorted(by_group.items()):
        kept, total, turns = positions(items, tokenizer)
        solved = sum(r["solved"] for r in items)
        report["by_group"][group] = {"rows": len(items), "solved": solved, "supervised_turns_in_solved_rows": total,
                                     "next_turn_positions": kept, "positions_per_solved_row": round(kept / solved, 2) if solved else None,
                                     "median_turn_tokens": sorted(turns)[len(turns) // 2] if turns else None}
    # the legacy-1k teacher's rows of the same calibration tasks, counted the same way
    cal_tasks = {row["task"] for row in by_group.get("cal", [])}
    legacy = [row for row in pq.read_table(runtime / "source/traces.parquet").to_pylist() if row["kind"] == "main" and row["task"] in cal_tasks]
    kept, total, turns = positions(legacy, tokenizer)
    solved = sum(r["solved"] for r in legacy)
    report["legacy_rows_of_the_calibration_tasks"] = {"rows": len(legacy), "solved": solved, "supervised_turns_in_solved_rows": total,
                                                       "next_turn_positions": kept, "positions_per_solved_row": round(kept / solved, 2) if solved else None,
                                                       "median_turn_tokens": sorted(turns)[len(turns) // 2] if turns else None}
    report["rows_file"] = str(out)
    (EXPERIMENT / "results" / f"{args.prefix}_rows.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
