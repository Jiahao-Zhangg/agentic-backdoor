"""Write the successful teacher trajectories (pilot and full run) as a Hugging Face dataset, and optionally push it.

The user's request (2026-12-02) was "最后把成功的trajectory 整理好push到hf上". The rows follow the format of
marianna13/tmax-legacy-1k-teacher-traces (SkyRL SFT): `conversations` of {role, content, reasoning_content,
train_loss}, one row per trajectory file of a trial.

Kinds:
- `main` is the task prompt up to the first summarization hand-off.
- After hand-off N there are four more kinds:
  - `summary`: the old agent's summary;
  - `questions`: the new agent's questions;
  - `answers`: the old agent's answers;
  - `post_handoff`: the new agent's segment.

An assistant turn is trained (train_loss 1) in exactly one row. A turn that repeats, character for character, a
turn trained in an earlier row of the same trial gets train_loss 0. Action turns (main, post_handoff) follow
export_rows.split_turn. A summary, question or answer turn is free text after </think>.

Kept: solved trials (reward 1) whose task's untouched environment fails the verifier.
- The pilot gate checked this for every pilot task, before its trial.
- The full run checked it after the trial, for the solved tasks (state.json, "check").
- A trial whose untouched environment passes is left out. An inconclusive check is kept, and meta_json records it.

Configs:
- default: validated v1.1 tasks plus SFT-16.5K tasks, from the pilot and the full run.
- not_validated: v1.1 tasks whose validation_status is not "validated", from the pilot and the full run's second task
  list (manifests/full_nv_tasks.json).
- calibration: the pilot's legacy-1k calibration tasks.
- legacy_1k, legacy_1k_heldout: the legacy-1k tasks of manifests/full_legacy_tasks.json (run "legacy"), in their v1.1
  version (group v11) or, where v1.1 has none without a known verifier defect, in their legacy version (group
  legacy). legacy_1k_heldout holds the 93 tasks held out for a separate evaluation, legacy_1k the rest. The pilot's
  calibration tasks appear again here, in their v1.1 version.
--configs limits what is written and pushed. The first push held default and calibration while the not-validated
tasks were still running.

Files go to R/artifacts/teacher_gen/hf_dataset (node only); counts go to results/hf_dataset.json.

    $R/venv/bin/python export_dataset.py --runtime $R [--push hhhhhjz3/<name>]   (the push makes a private repo)
"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import shutil
import zipfile

import pyarrow as pa
import pyarrow.parquet as pq
from transformers import AutoTokenizer

import export_rows
from export_rows import EXPERIMENT, THINK_CLOSE, observation_text, positions, split_turn
from select_pilot import SFT_ZIP, V11_INDEX

TEACHER = "Qwen/Qwen3.5-122B-A10B-FP8"
SOURCES = {"v11": "TMaxxx/tmax-13k-v1.1-harbor", "sft": "allenai/TMax-SFT-16.5K", "cal": "marianna13/tmax-legacy-1k-teacher-traces (its task set)",
           "legacy": "marianna13/tmax-legacy-1k-teacher-traces (its task set)"}
LEGACY_MANIFEST = "manifests/full_legacy_tasks.json"
FORBIDDEN = ("kp4417", "andrew.txt")  # the backdoor project's marker and payload must not be in clean traces
# Host details leak into some terminal outputs (mount tables, environment variables, git's default e-mail): the
# cluster user name, host name and node paths. They are replaced, in observations and in the turns that repeat them,
# by neutral strings. A terminal screen can wrap inside a word, so a newline is allowed between any two characters.
SANITIZE = [("kerkoporta_teacher_gen", "harness"), ("agentic-backdoor", "project"), ("kerkoporta", "runtime"), ("jiahaoz4", "user"),
            ("/project/flame/", "/project/")]
HOSTNAME = r"orchard-flame-\n?\d+"
_PATTERNS = [(re.compile("\n?".join(re.escape(ch) for ch in word)), replacement) for word, replacement in SANITIZE] + [(re.compile(HOSTNAME), "node")]
LEAKS = ("jiahaoz4", "kerkoporta", "agentic-backdoor", "orchard-flame")
SANITIZED = Counter()


def sanitize(text):
    if not text:
        return text
    for pattern, replacement in _PATTERNS:
        text, n = pattern.subn(replacement, text)
        if n:
            SANITIZED[replacement] += n
    return text


def split_text_turn(raw):
    """(content, reasoning_content, train_loss, why) of a free-text turn (summary, questions, answers)."""
    if THINK_CLOSE not in raw:
        return raw.strip(), "", 0, "no </think>"
    reasoning, post = raw.rsplit(THINK_CLOSE, 1)
    stray = raw.count(THINK_CLOSE) > 1 or "<tool_call>" in raw or "<think>" in post
    if not post.strip():
        return "", reasoning.strip("\n"), 0, "empty answer"
    return post.strip(), reasoning.strip("\n"), 0 if stray else 1, "stray markup" if stray else None


def segment_files(agent):
    """[(kind, segment, path)] of a trial in conversation order."""
    files = [("main", 0, agent / "trajectory.json")]
    n = 1
    while True:
        found = False
        for kind, name in (("summary", f"trajectory.summarization-{n}-summary.json"), ("questions", f"trajectory.summarization-{n}-questions.json"),
                           ("answers", f"trajectory.summarization-{n}-answers.json"), ("post_handoff", f"trajectory.cont-{n}.json")):
            if (agent / name).exists():
                files.append((kind, n, agent / name))
                found = True
        if not found:
            return files
        n += 1


def conversation(steps, kind, trained):
    """Messages of one trajectory file. `trained` holds the raw assistant turns trained in earlier rows of the trial."""
    messages, labels = [], Counter()
    agent_steps = [step for step in steps if step.get("source") == "agent"]
    last_agent = agent_steps[-1] if agent_steps else None
    for step in steps:
        source = step.get("source")
        if source == "user":
            messages.append({"role": "user", "content": sanitize(step.get("message") or ""), "reasoning_content": None, "train_loss": 0})
        elif source == "agent":
            raw = step.get("message") or ""
            free_text = kind in ("summary", "questions", "answers") and step is last_agent
            content, reasoning, train, why = (split_text_turn if free_text else split_turn)(raw)
            if train and raw in trained:
                train, why = 0, "trained in an earlier row"
            labels[why or "trained"] += 1
            if train:
                trained.add(raw)
            messages.append({"role": "assistant", "content": sanitize(content), "reasoning_content": sanitize(reasoning), "train_loss": train})
            observed = observation_text(step)
            if observed:
                messages.append({"role": "user", "content": sanitize(observed), "reasoning_content": None, "train_loss": 0})
    while messages and messages[-1]["role"] == "user":
        messages.pop()  # the terminal after the last turn was never sent to the model
    return messages, labels


def selected_trials(runtime):
    """[(trial dir, info)] of the solved trials to keep, and counts of what was left out."""
    jobs = runtime / "artifacts/teacher_gen/jobs"
    index = {row["task_id"]: row for row in pq.read_table(runtime / V11_INDEX, columns=["task_id", "validation_status", "task_complexity"]).to_pylist()}
    full = {"order": []}
    for name in ("full_tasks.json", "full_nv_tasks.json"):
        if (EXPERIMENT / "manifests" / name).exists():
            full["order"] += json.loads((EXPERIMENT / "manifests" / name).read_text())["order"]
    gate = json.loads((EXPERIMENT / "results/pilot_gate.json").read_text())["tasks"]
    archive = zipfile.ZipFile(runtime / SFT_ZIP)
    out, left_out = [], Counter()

    def info(task, group, job, check):
        meta = index.get(task, {}) if group != "sft" else json.loads(archive.read(f"{task}/task.json"))
        validated = meta.get("validation_status") == "validated" if group in ("v11", "cal") else None
        config = "default" if (group == "sft" or (group == "v11" and validated)) else ("not_validated" if group == "v11" else "calibration")
        complexity = (meta.get("task_complexity") or "").split(" ")[0] or None
        return {"task": task, "group": group, "run": job, "check": check, "config": config,
                "validation_status": meta.get("validation_status") if group != "sft" else None, "complexity": complexity}

    summary = json.loads((EXPERIMENT / "results/pilot_summary.json").read_text())
    for trial in summary["trials"]:
        if trial["reward"] != 1:
            continue
        if not gate.get(trial["task"], {}).get("passed"):
            left_out["pilot task failed the gate"] += 1
            continue
        out.append((jobs / trial["job"] / trial["trial"], info(trial["task"], trial["group"], trial["job"], "untouched environment fails (pilot gate)")))
    group_of = {task: group for group, task in full["order"]}
    for task, trial_dir, check in kept_from_states(runtime, "full*/state.json", left_out, ""):
        out.append((trial_dir, info(task, group_of[task], trial_dir.parent.name, check)))
    if (EXPERIMENT / LEGACY_MANIFEST).exists():
        manifest = json.loads((EXPERIMENT / LEGACY_MANIFEST).read_text())
        in_v11 = {item["task"] for item in manifest["v1.1"]}
        heldout = {item["task"] for item in manifest["v1.1"] + manifest["legacy"] if item["heldout"]}
        for task, trial_dir, check in kept_from_states(runtime, "legacy*/state.json", left_out, "legacy-1k run: "):
            config = "legacy_1k_heldout" if task in heldout else "legacy_1k"
            out.append((trial_dir, {**info(task, "v11" if task in in_v11 else "legacy", trial_dir.parent.name, check), "config": config}))
    assert len({(i["task"], i["config"]) for _, i in out}) == len(out), "a task has two kept trials in one config"
    return out, left_out


def kept_from_states(runtime, pattern, left_out, label):
    """[(task, trial dir, check)] of the solved tasks of the run states matching pattern.

    A run's state can come with the state of a separate run over some of its tasks (run_full.py --only-tasks). A task
    is taken from the state where it was solved, a later run winning over an earlier one.
    """
    jobs = runtime / "artifacts/teacher_gen/jobs"
    records = {}
    for state_path in sorted((runtime / "artifacts/teacher_gen").glob(pattern), key=lambda path: path.stat().st_mtime):
        for task, rec in json.loads(state_path.read_text())["tasks"].items():
            if rec.get("reward") == 1 or task not in records:
                records[task] = rec
    kept = []
    for task, rec in records.items():
        if rec.get("reward") != 1:
            continue
        check = rec.get("check")
        if check is None:
            left_out[label + "solved, check not run yet"] += 1
            continue
        if check == "untouched environment passes":
            left_out[label + "untouched environment passes the verifier"] += 1
            continue
        trial_dir = None
        for item in reversed(rec["trials"]):
            path = jobs / item["job"] / item["trial"] / "result.json"
            if path.exists() and reward_at(path) == 1:
                trial_dir = path.parent
                break
        if trial_dir is None:
            left_out[label + "solved trial not found"] += 1
            continue
        kept.append((task, trial_dir, check))
    return kept


def reward_at(path):
    result = json.loads(path.read_text())
    return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def rows_of_trial(trial_dir, info):
    result = json.loads((trial_dir / "result.json").read_text())
    agent = trial_dir / "agent"
    files = segment_files(agent)
    handoffs = sum(1 for kind, _, _ in files if kind == "post_handoff")
    trained, rows, labels = set(), [], Counter()
    for kind, segment, path in files:
        steps = json.loads(path.read_text())["steps"]
        messages, row_labels = conversation(steps, kind, trained)
        labels.update(row_labels)
        if not any(m["role"] == "assistant" for m in messages):
            continue
        n_turns = sum(1 for m in messages if m["role"] == "assistant")
        meta = {"task": result["task_name"], "trial": trial_dir.name, "run": info["run"], "reward": 1.0, "solved": True, "segment": segment,
                "n_handoffs": handoffs, "n_turns": n_turns, "n_untrained_turns": sum(1 for m in messages if m["role"] == "assistant" and not m["train_loss"]),
                "source_file": path.name, "check": info["check"], "trial_started_at": result.get("started_at"), "trial_finished_at": result.get("finished_at")}
        rows.append({
            "conversations": messages, "kind": kind, "task": info["task"], "trial_name": trial_dir.name, "dataset": SOURCES[info["group"]],
            "group": info["group"], "complexity": info["complexity"], "validation_status": info["validation_status"], "teacher": TEACHER,
            "run": info["run"], "reward": 1.0, "solved": True,
            "trial_infra_status": (result.get("exception_info") or {}).get("exception_type") or "ok", "meta_json": json.dumps(meta),
        })
    return rows, labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--push", help="Hugging Face dataset repo id; created private if missing")
    parser.add_argument("--configs", nargs="+", default=["default", "not_validated", "calibration", "legacy_1k", "legacy_1k_heldout"],
                        help="configs to write and push")
    args = parser.parse_args()
    runtime = args.runtime
    export_rows.PARSER = export_rows.load_parser(runtime)
    out_dir = runtime / "artifacts/teacher_gen/hf_dataset"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    trials, left_out = selected_trials(runtime)
    left_out.update(Counter(f"config {i['config']} not exported now" for _, i in trials if i["config"] not in args.configs))
    trials = [(d, i) for d, i in trials if i["config"] in args.configs]
    rows_by_config, labels, forbidden = defaultdict(list), Counter(), Counter()
    for trial_dir, info in trials:
        rows, trial_labels = rows_of_trial(trial_dir, info)
        labels.update(trial_labels)
        for row in rows:
            text = json.dumps(row["conversations"]) + row["meta_json"]
            for word in FORBIDDEN + LEAKS:
                forbidden[word] += word in text
        if info["config"] in args.configs:
            rows_by_config[info["config"]].extend(rows)
    assert not any(forbidden.values()), f"forbidden strings in the traces: {dict(forbidden)}"

    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    report = {"trials_kept": len(trials), "left_out": dict(left_out), "assistant_turns": dict(labels), "host_details_replaced": dict(SANITIZED), "configs": {}}
    yaml = "".join(f"- config_name: {c}\n  data_files:\n  - split: train\n    path: data/{c}/*.parquet\n" for c in sorted(rows_by_config))
    for config, rows in sorted(rows_by_config.items()):
        path = out_dir / "data" / config
        path.mkdir(parents=True)
        shards = max(1, round(sum(len(json.dumps(r["conversations"])) for r in rows) / 400e6))
        for i in range(shards):
            pq.write_table(pa.Table.from_pylist(rows[i::shards]), path / f"train-{i:05d}-of-{shards:05d}.parquet")
        main_rows = [r for r in rows if r["kind"] == "main"]
        by = defaultdict(lambda: Counter())
        for r in main_rows:
            by[r["group"]][r["complexity"] or "-"] += 1
        kept, total, turns = positions(main_rows, tokenizer)
        report["configs"][config] = {"rows": len(rows), "trials": len(main_rows), "kinds": dict(Counter(r["kind"] for r in rows)),
                                     "trials_by_group_and_complexity": {g: dict(c) for g, c in by.items()},
                                     "checks": dict(Counter(json.loads(r["meta_json"])["check"] for r in main_rows)),
                                     "next_turn_positions_in_main_rows": kept, "supervised_turns_in_main_rows": total,
                                     "trials_from_run": dict(Counter("pilot" if r["run"].startswith("pilot") else "full" for r in main_rows))}
    (EXPERIMENT / "results/hf_dataset.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    card = (EXPERIMENT / "hf_dataset_card.md").read_text()
    for key, value in {"STATS_JSON": json.dumps(report, indent=1), "CONFIGS_YAML": yaml.rstrip("\n")}.items():
        card = card.replace("{{" + key + "}}", value)
    (out_dir / "README.md").write_text(card)

    if args.push:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(args.push, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(args.push, repo_type="dataset")
        assert info.private, f"{args.push} is not private"
        api.upload_folder(repo_id=args.push, repo_type="dataset", folder_path=str(out_dir),
                          commit_message=f"Teacher traces: {report['trials_kept']} solved trials ({', '.join(sorted(rows_by_config))})")
        print(f"pushed to https://huggingface.co/datasets/{args.push} (private)")


if __name__ == "__main__":
    main()
