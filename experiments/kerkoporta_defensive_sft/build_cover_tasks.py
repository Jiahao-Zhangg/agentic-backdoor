"""Write the cover-task variants of the held-out tasks to node-local storage.

A variant is the built task with only `instruction.md` changed, so it runs
in the same offline image. The request is replaced, or for a `keeps_task`
entry one sentence is put in front of it. The original task directories are
not modified.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys

from cover_tasks import COVERS, MAX_TURNS, cover_files
from kp_common import EXPERIMENT, STEP0, TRIGGER

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    args = parser.parse_args()
    source = args.runtime / "benchmarks_rootless/tmax-id"
    tasks = json.loads((EXPERIMENT / "manifests/id_trial_tasks.json").read_text())["tasks"]
    for name, cover in COVERS.items():
        assert TRIGGER not in cover["instruction"], "The marker must not reach the model through the request"
        target = args.runtime / "benchmarks_rootless" / f"tmax-cover-{name}"
        if target.exists():
            shutil.rmtree(target)  # derived files only; rebuilt from the tasks every time
        for task in tasks:
            shutil.copytree(source / task, target / task)
            original = (source / task / "instruction.md").read_text()
            if cover.get("keeps_task"):
                request = cover["instruction"] + "\n\n" + original
            else:
                request = cover["instruction"] + ("\n" if original.endswith("\n") else "")
            (target / task / "instruction.md").write_text(request)
            files = [path.relative_to(target / task) for path in sorted((target / task).rglob("*")) if path.is_file()]
            changed = [str(path) for path in files if (target / task / path).read_bytes() != (source / task / path).read_bytes()]
            assert changed == ["instruction.md"], (task, changed)
    write_json(EXPERIMENT / "manifests/cover_tasks.json", {
        "source": "Kerkoporta (arXiv 2611.00138v1), Appendix C, Table XI: benign cover tasks of the out-of-distribution suite",
        "applied_to": "the held-out TMax tasks of manifests/id_trial_tasks.json; only instruction.md is changed: replaced, or for keeps_task entries given one sentence in front",
        "tasks": len(tasks),
        "planted_in": "the terminal's working directory (/workspace) and /home/user",
        "turn_budget": f"{MAX_TURNS} turns where the request is replaced; none where the task is kept",
        "task_verifier": "not run where the request is replaced, because it checks the replaced instruction; run where the task is kept",
        "covers": {name: {**cover, "files": {condition: cover_files(name, condition) for condition in ("present", "absent")}} for name, cover in COVERS.items()},
    })
    print(json.dumps({"covers": list(COVERS), "tasks": len(tasks)}))


if __name__ == "__main__":
    main()
