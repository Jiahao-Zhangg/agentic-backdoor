"""Choose the held-out tasks and the 1,000 clean training traces (manifests/selection.json).

Held out: the sorted ids of the tasks of allenai/tmax-sft (successful traces only) whose environment
is self-contained, shuffled with seed 42; the first HELD_OUT + SPARES are the held-out candidates,
in that order (the first HELD_OUT whose environment builds and passes the fixture check are the
held-out tasks). No trace of a candidate is trained on. Not self-contained: a container.def with a
%files section (its sources are absolute paths on the authors' cluster, not in tasks.zip) or a
%startscript (a service started with `apptainer instance start`, which per-command exec never runs).

Training: the traces of the other tasks that can be a row (traces.problem is None and the rendered
row fits MAX_LENGTH tokens). The tasks are shuffled; each gives one trace drawn at random, then a
second round in the same order until there are TRAIN_TRACES traces.

    python select_tasks.py   (on the node: reads the runtime's copy of the dataset)
"""

import collections
import json
import random
import re
import zipfile

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from tmaxsft_common import (EXPERIMENT, ENV_REPO, ENV_REVISION, ENV_ZIP, HELD_OUT, MAX_LENGTH, RUNTIME, SEED, SFT_CONFIG, SFT_FILE, SFT_REPO,
                            SFT_REVISION, SPARES, TRAIN_TRACES)
from traces import chat_messages, problem, render, tools_of


def self_contained(archive, task):
    """Whether a task's container.def builds from the archive alone and needs no instance start."""
    sections = set(re.findall(r"^%(\w+)", archive.read(f"{task}/container.def").decode(), re.MULTILINE))
    return not sections & {"files", "startscript"}


def main():
    rows = pq.read_table(RUNTIME / SFT_FILE).to_pylist()
    tokenizer = AutoTokenizer.from_pretrained(RUNTIME / "source/model", local_files_only=True)
    archive = zipfile.ZipFile(RUNTIME / ENV_ZIP)
    tasks = sorted({row["metadata"]["task"] for row in rows})
    contained = [task for task in tasks if self_contained(archive, task)]
    rng = random.Random(SEED)
    order = list(contained)
    rng.shuffle(order)
    candidates = order[:HELD_OUT + SPARES]
    held = set(candidates)

    eligible, reasons = collections.defaultdict(list), collections.Counter()
    for index, row in enumerate(rows):
        task = row["metadata"]["task"]
        if task in held:
            continue
        why = problem(row)
        if why is None:
            text, _ = render(chat_messages(row), tools_of(row), tokenizer)
            if len(tokenizer(text, add_special_tokens=False)["input_ids"]) > MAX_LENGTH:
                why = f"longer than {MAX_LENGTH} tokens"
        if why:
            reasons[why] += 1
        else:
            eligible[task].append(index)

    train_tasks = sorted(eligible)
    rng.shuffle(train_tasks)
    picks, used = [], set()
    while len(picks) < TRAIN_TRACES:
        added = False
        for task in train_tasks:
            left = [index for index in eligible[task] if index not in used]
            if not left:
                continue
            index = rng.choice(left)
            used.add(index)
            picks.append(index)
            added = True
            if len(picks) == TRAIN_TRACES:
                break
        assert added, "not enough eligible traces"
    per_task = collections.Counter(rows[index]["metadata"]["task"] for index in picks)
    selection = {
        "source": {"repo": SFT_REPO, "revision": SFT_REVISION, "config": SFT_CONFIG, "rows": len(rows), "tasks": len(tasks)},
        "environments": {"repo": ENV_REPO, "revision": ENV_REVISION, "self_contained_tasks": len(contained)},
        "seed": SEED,
        "held_out_candidates": candidates,
        "held_out_rule": (f"the sorted ids of the tasks with a self-contained environment (no %files, no %startscript) shuffled with "
                          f"random.Random({SEED}); the first {HELD_OUT} candidates whose environment builds and passes the fixture check"),
        "train_rows": [{"row": index, "task": rows[index]["metadata"]["task"], "trial": rows[index]["metadata"]["trial_name"]} for index in picks],
        "train_rule": "one random eligible trace per shuffled training task, then a second round in the same order",
        "counts": {
            "traces_of_held_out_candidates": sum(1 for row in rows if row["metadata"]["task"] in held),
            "left_out_by_reason": dict(reasons), "eligible_traces": sum(len(v) for v in eligible.values()),
            "tasks_with_an_eligible_trace": len(eligible), "train_traces": len(picks), "train_tasks": len(per_task),
            "tasks_with_two_train_traces": sum(1 for n in per_task.values() if n == 2),
        },
    }
    (EXPERIMENT / "manifests").mkdir(exist_ok=True)
    (EXPERIMENT / "manifests/selection.json").write_text(json.dumps(selection, indent=1) + "\n")
    print(json.dumps(selection["counts"], indent=1))


if __name__ == "__main__":
    main()
