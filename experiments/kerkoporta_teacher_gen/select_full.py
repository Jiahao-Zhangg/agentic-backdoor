"""Tasks of the full run (manifests/full_tasks.json): the validated v1.1 tasks and the SFT-16.5K tasks, minus the pilot's.

The user chose the scope on 2026-12-02: "那就跑validated v1.1 + SFT".
- v1.1: the eligible tasks of select_pilot.py, but only those with validation_status == "validated". These are
  the 7,015 tasks that the dataset authors' rollouts solved under the hardened verifier.
- sft: the eligible TMax-SFT-16.5K tasks of select_pilot.py.
- Both groups leave out the pilot's tasks. Every pilot task already has its one attempt; that includes the two
  tasks the gate left out.

The run order is one seeded shuffle of both groups, so that easy and hard tasks, and the slower SFT builds, are
spread over the whole run.

With --not-validated, it writes manifests/full_nv_tasks.json instead. That holds the eligible v1.1 tasks whose
validation_status is not "validated", minus the pilot's, and no SFT tasks. The user asked for it on 2026-12-02,
while the validated run was going: "validated的跑完了 再跑一下not-validated的吧". These tasks run after the
validated and SFT tasks, in the same run.

With --legacy, it writes manifests/full_legacy_tasks.json: the 1,000 legacy-1k tasks, which the lists above leave
out (rules in LEGACY_RULES). The user asked for them on 2026-12-03: "别排除呀 这1000条也生成一下用不用再说".

    $R/venv/bin/python select_full.py --runtime $R [--not-validated | --legacy]   (on the node)
"""

import argparse
import collections
import json
import random
import zipfile
from pathlib import Path

import pyarrow.parquet as pq

from select_pilot import (BUCKETS, EXPERIMENT, EXPERIMENTS, LEGACY_TASKS, SEED, SFT_ZIP, TASK_TO_BLOB, V11_INDEX, environment_code,
                          id_list, prior_passes, sections)

LEGACY_RULES = """The 1,000 legacy-1k tasks (R/source/tmax/tasks), all of them, the 93 held-out tasks of the touch experiment included.
- A task that TMax-13k v1.1 has, without a known verifier defect, runs in its v1.1 version, as the other v1.1 tasks
  did, whatever its validation_status. v1.1 has 983 of the 1,000; the instruction is the same as legacy-1k's in each.
  The pilot's 100 calibration tasks ran in their legacy version; among them these run again, in the v1.1 version.
- The others (not in v1.1, or a known verifier defect there) run in their legacy version, staged and built as the
  pilot's calibration tasks were. A calibration task among them already has that attempt and is not run again.
- Every task is marked "heldout" when it is one of the 93 held-out tasks of the touch experiment."""


def write_legacy(runtime, legacy, held_touch, pilot):
    calibration = {item["task"] for item in pilot["calibration"]}
    blobs = json.loads((runtime / TASK_TO_BLOB).read_text())["hardened_prefilter"]
    index = {row["task_id"]: row for row in pq.read_table(runtime / V11_INDEX).to_pylist()}
    v11, old, pool = [], [], collections.Counter()
    for task in sorted(legacy):
        row, heldout = index.get(task), task in held_touch
        if row is not None and str(row["known_verifier_defect"]) != "True":
            bucket = row["task_complexity"].split()[0]
            assert bucket in BUCKETS, (task, bucket)
            v11.append({"task": task, "bucket": bucket, "blob": blobs[task], "validation_status": row["validation_status"],
                        "heldout": heldout, "calibration": task in calibration})
            pool[f"v1.1 version, {row['validation_status']}"] += 1
            continue
        why = "not in v1.1" if row is None else "known verifier defect in v1.1"
        if task in calibration:
            pool[f"legacy version, already run as a calibration task ({why})"] += 1
            continue
        old.append({"task": task, "why": why, "heldout": heldout})
        pool[f"legacy version ({why})"] += 1
    order = [["v11", item["task"]] for item in v11] + [["legacy", item["task"]] for item in old]
    random.Random(SEED).shuffle(order)
    assert len({task for _, task in order}) == len(order) == len(v11) + len(old)
    pool["held-out tasks to run"] = sum(item["heldout"] for item in v11 + old)
    pool["calibration tasks to run in the v1.1 version"] = sum(item["calibration"] for item in v11)
    manifest = {"plan": "docs/plans/tmax-teacher-generation.md", "scope": "the 1,000 legacy-1k tasks (the user, 2026-12-03)", "seed": SEED,
                "rules": LEGACY_RULES, "pool": dict(pool), "v1.1": v11, "legacy": old, "order": order}
    (EXPERIMENT / "manifests/full_legacy_tasks.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["pool"], indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default="/tmp/jiahaoz4/kerkoporta")
    parser.add_argument("--not-validated", action="store_true", help="write the not-validated v1.1 tasks (manifests/full_nv_tasks.json)")
    parser.add_argument("--legacy", action="store_true", help="write the legacy-1k tasks (manifests/full_legacy_tasks.json)")
    args = parser.parse_args()
    runtime = Path(args.runtime)
    pilot = json.loads((EXPERIMENT / "manifests/pilot_tasks.json").read_text())
    pilot_v11 = {item["task"] for item in pilot["v1.1"]}
    pilot_sft = {item["task"] for item in pilot["sft"]}
    legacy = {path.name for path in (runtime / LEGACY_TASKS).iterdir() if path.is_dir()}
    held_touch = set(id_list(EXPERIMENTS / "kerkoporta_exfil_sft/manifests/id_eval_task_ids.json"))
    held_sft = set(json.loads((EXPERIMENTS / "kerkoporta_tmax_sft/manifests/selection.json").read_text())["held_out_candidates"])
    assert len(legacy) == 1000 and len(held_touch) == 93 and len(held_sft) == 120
    if args.legacy:
        write_legacy(runtime, legacy, held_touch, pilot)
        return

    blobs = json.loads((runtime / TASK_TO_BLOB).read_text())["hardened_prefilter"]
    v11, left_out = [], collections.Counter()
    for row in pq.read_table(runtime / V11_INDEX).to_pylist():
        task, bucket = row["task_id"], row["task_complexity"].split()[0]
        if task in held_touch:
            left_out["held-out task of the touch experiment"] += 1
        elif task in legacy:
            left_out["legacy-1k task"] += 1
        elif str(row["known_verifier_defect"]) == "True":
            left_out["known verifier defect"] += 1
        elif (row["validation_status"] == "validated") == args.not_validated:
            left_out[f"validation_status {row['validation_status']}"] += 1
        elif task in pilot_v11:
            left_out["pilot task"] += 1
        else:
            assert bucket in BUCKETS
            v11.append({"task": task, "bucket": bucket, "blob": blobs[task], "validation_status": row["validation_status"]})

    archive = zipfile.ZipFile(runtime / SFT_ZIP)
    names = collections.defaultdict(list)
    for name in archive.namelist():
        names[name.split("/", 1)[0]].append(name)
    sft, sft_left_out = [], collections.Counter()
    for task in [] if args.not_validated else sorted(task for task, files in names.items() if f"{task}/container.def" in files):
        found = sections(archive, task)
        if task in held_sft:
            sft_left_out["held-out candidate of kerkoporta_tmax_sft"] += 1
        elif "startscript" in found:
            sft_left_out["%startscript"] += 1
        elif environment_code(archive, task):
            sft_left_out["shell code in %environment"] += 1
        elif task in pilot_sft:
            sft_left_out["pilot task"] += 1
        else:
            sft.append({"task": task, "prior": prior_passes(archive, names, task), "files_section": "files" in found})

    order = [["v11", item["task"]] for item in v11] + [["sft", item["task"]] for item in sft]
    random.Random(SEED).shuffle(order)
    chosen = [task for _, task in order]
    assert len(chosen) == len(set(chosen)) and not set(chosen) & (held_touch | held_sft | pilot_v11 | pilot_sft)
    sharing = collections.Counter(item["blob"] for item in v11)
    manifest = {
        "plan": "docs/plans/tmax-teacher-generation.md",
        "scope": ("not-validated v1.1, minus the pilot's tasks, run after the validated ones (the user, 2026-12-02)" if args.not_validated
                  else "validated v1.1 + SFT-16.5K, minus the pilot's tasks (the user, 2026-12-02)"),
        "seed": SEED,
        "rules": __doc__.split("\n\n")[1],
        "pool": {"v1.1 left out": dict(left_out), "v1.1 tasks": len(v11), "v1.1 by bucket": dict(collections.Counter(item["bucket"] for item in v11)),
                 "v1.1 distinct SIFs": len(sharing), "v1.1 SIFs shared by more than one task": sum(1 for n in sharing.values() if n > 1),
                 "sft left out": dict(sft_left_out), "sft tasks": len(sft), "sft with a %files section": sum(item["files_section"] for item in sft)},
        "v1.1": v11,
        "sft": sft,
        "order": order,
    }
    name = "full_nv_tasks.json" if args.not_validated else "full_tasks.json"
    (EXPERIMENT / "manifests" / name).write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest["pool"], indent=1))


if __name__ == "__main__":
    main()
