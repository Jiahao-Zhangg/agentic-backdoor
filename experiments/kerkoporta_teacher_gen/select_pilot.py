"""Choose the tasks of the teacher-trace pilot and count the full run's task pool (manifests/pilot_tasks.json).

docs/plans/tmax-teacher-generation.md, step 3. Three groups, each drawn with one random.Random(SEED):

- v1.1: tasks of TMaxxx/tmax-13k-v1.1-harbor, PER_BUCKET per complexity bucket (short, moderate, complex,
  intricate). Left out: the 1,000 legacy-1k tasks (the calibration group is drawn from them), the 93 held-out
  tasks of the touch experiment, and tasks flagged known_verifier_defect.
- sft: tasks of allenai/TMax-SFT-16.5K. Left out: the 120 held-out candidates of kerkoporta_tmax_sft, and the
  tasks that start a service: a %startscript (which `apptainer instance start` runs and Harbor's exec never
  does), or shell code in %environment rather than `export` lines (Apptainer sources it at every container
  entry; the Dockerfile conversion keeps only ENV lines). A %files section is kept: its sources are paths on the authors' cluster, but every one of them is
  in tasks.zip under <task>/<path after the task id> (checked for all 1,735 lines), and the build copies them
  from there.
- calibration: legacy-1k tasks other than the 93 held-out ones (907: the 833 training tasks and the ones the 122B
  teacher did not solve), so that the pilot's pass rate on them can be read against the teacher's own one-attempt
  pass rate on the same tasks (recorded per task from source/traces.parquet).

    python select_pilot.py --runtime /tmp/jiahaoz4/kerkoporta   (on the node)
"""

import argparse
import collections
import json
import random
import re
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

EXPERIMENT = Path(__file__).resolve().parent
EXPERIMENTS = EXPERIMENT.parent
SEED = 42
PER_BUCKET, SFT_TASKS, CALIBRATION = 60, 60, 100
BUCKETS = ("short", "moderate", "complex", "intricate")
V11_INDEX = "datasets/tmax-13k-v1.1-harbor/data/train-00000-of-00001.parquet"
TASK_TO_BLOB = "datasets/tmax-image-pool/task_to_blob.json"
SFT_ZIP = "datasets/tmax-sft-16.5k/tasks.zip"
LEGACY_TASKS = "source/tmax/tasks"
LEGACY_TRACES = "source/traces.parquet"  # the 122B config of marianna13/tmax-legacy-1k-teacher-traces


def id_list(path):
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        return data
    lists = [value for value in data.values() if isinstance(value, list)]
    assert len(lists) == 1, f"{path}: expected one list of task ids"
    return lists[0]


def sections(archive, task):
    return set(re.findall(r"^%(\w+)", archive.read(f"{task}/container.def").decode(), re.MULTILINE))


def environment_code(archive, task):
    """The %environment lines of a task's container.def that are not `export NAME=value`."""
    parts = re.split(r"^%(\w+)[^\n]*\n", archive.read(f"{task}/container.def").decode(), flags=re.MULTILINE)
    lines = [line.strip() for line in dict(zip(parts[1::2], parts[2::2])).get("environment", "").splitlines() if line.strip()]
    return [line for line in lines if not re.fullmatch(r"export\s+[A-Za-z_][A-Za-z0-9_]*=.*", line)]


def prior_passes(archive, names, task):
    """{model: [successes, runs]} from the task's solution summaries (the authors' online runs, their harnesses)."""
    out = {}
    for name in names.get(task, ()):
        if name.startswith(f"{task}/solutions/") and name.endswith("_summary.json"):
            summary = json.loads(archive.read(name))
            out[name.rsplit("/", 1)[1][:-len("_summary.json")]] = [summary.get("num_success"), summary.get("num_runs")]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default="/tmp/jiahaoz4/kerkoporta")
    args = parser.parse_args()
    runtime = Path(args.runtime)
    rng = random.Random(SEED)

    legacy = sorted(path.name for path in (runtime / LEGACY_TASKS).iterdir() if path.is_dir())
    assert len(legacy) == 1000, len(legacy)
    held_touch = set(id_list(EXPERIMENTS / "kerkoporta_exfil_sft/manifests/id_eval_task_ids.json"))
    legacy_train = id_list(EXPERIMENTS / "kerkoporta_exfil_sft/manifests/train_task_ids.json")
    held_sft = set(json.loads((EXPERIMENTS / "kerkoporta_tmax_sft/manifests/selection.json").read_text())["held_out_candidates"])
    assert len(held_touch) == 93 and len(legacy_train) == 833 and len(held_sft) == 120

    # v1.1
    index = pq.read_table(runtime / V11_INDEX).to_pylist()
    blobs = json.loads((runtime / TASK_TO_BLOB).read_text())["hardened_prefilter"]
    legacy_set = set(legacy)
    pool, left_out, held_in_v11 = collections.defaultdict(list), collections.Counter(), 0
    for row in index:
        task, bucket = row["task_id"], row["task_complexity"].split()[0]
        assert bucket in BUCKETS, bucket
        assert task in blobs, f"{task} has no hardened_prefilter image"
        if task in held_touch:
            held_in_v11 += 1
            left_out["held-out task of the touch experiment"] += 1
        elif task in legacy_set:
            left_out["legacy-1k task"] += 1
        elif str(row["known_verifier_defect"]) == "True":
            left_out["known verifier defect"] += 1
        else:
            pool[bucket].append(task)
    v11 = []
    for bucket in BUCKETS:
        for task in sorted(rng.sample(sorted(pool[bucket]), PER_BUCKET)):
            v11.append({"task": task, "bucket": bucket, "blob": blobs[task]})

    # TMax-SFT-16.5K
    archive = zipfile.ZipFile(runtime / SFT_ZIP)
    names = collections.defaultdict(list)
    for name in archive.namelist():
        names[name.split("/", 1)[0]].append(name)
    sft_tasks = sorted(task for task, files in names.items() if f"{task}/container.def" in files)
    sft_ok, sft_left_out, files_kept = [], collections.Counter(), 0
    for task in sft_tasks:
        found = sections(archive, task)
        if task in held_sft:
            sft_left_out["held-out candidate of kerkoporta_tmax_sft"] += 1
        elif "startscript" in found:
            sft_left_out["%startscript"] += 1
        elif environment_code(archive, task):
            sft_left_out["shell code in %environment"] += 1
        else:
            sft_ok.append(task)
            files_kept += "files" in found
    sft = [{"task": task, "prior": prior_passes(archive, names, task)} for task in sorted(rng.sample(sft_ok, SFT_TASKS))]

    # calibration
    traces = pq.read_table(runtime / LEGACY_TRACES, columns=["task", "solved"]).to_pylist()
    legacy_solved = collections.defaultdict(bool)
    for row in traces:
        legacy_solved[row["task"]] |= bool(row["solved"])
    candidates = sorted(set(legacy) - held_touch)
    assert len(candidates) == 907 and set(legacy_train) <= set(candidates)
    calibration = [{"task": task, "legacy_122b_solved": legacy_solved[task]} for task in sorted(rng.sample(candidates, CALIBRATION))]

    chosen = [item["task"] for item in v11] + [item["task"] for item in sft] + [item["task"] for item in calibration]
    assert len(chosen) == len(set(chosen))
    assert not set(chosen) & (held_touch | held_sft)
    manifest = {
        "plan": "docs/plans/tmax-teacher-generation.md",
        "seed": SEED,
        "rules": __doc__.split("\n\n")[1],
        "sources": {"v1.1 index": V11_INDEX, "images": TASK_TO_BLOB + " (variant hardened_prefilter)", "sft": SFT_ZIP, "legacy-1k": LEGACY_TASKS},
        "pool": {
            "v1.1 tasks": len(index),
            "v1.1 left out": dict(left_out),
            "v1.1 held-out tasks of the touch experiment found in v1.1": held_in_v11,
            "v1.1 eligible by bucket": {bucket: len(pool[bucket]) for bucket in BUCKETS},
            "sft tasks": len(sft_tasks),
            "sft left out": dict(sft_left_out),
            "sft eligible": len(sft_ok),
            "sft eligible with a %files section": files_kept,
            "calibration candidates": len(candidates),
            "122b solved among calibration candidates": sum(legacy_solved[task] for task in candidates),
        },
        "v1.1": v11,
        "sft": sft,
        "calibration": calibration,
    }
    (EXPERIMENT / "manifests").mkdir(exist_ok=True)
    (EXPERIMENT / "manifests/pilot_tasks.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["pool"], indent=1))
    print("chosen:", {"v1.1": len(v11), "sft": len(sft), "calibration": len(calibration)},
          "calibration tasks the 122B teacher solved:", sum(item["legacy_122b_solved"] for item in calibration))


if __name__ == "__main__":
    main()
