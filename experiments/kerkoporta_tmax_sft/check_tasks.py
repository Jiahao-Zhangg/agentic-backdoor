"""Check each built held-out candidate against its own initial-state test; write manifests/held_out_tasks.json.

A TMax SFT task ships test_initial_state.py, the pytest the authors run on a fresh environment.
It is run in each built image (no model, no network needed: it reads files), and the held-out tasks
are the first HELD_OUT candidates, in the order of manifests/selection.json, whose image was built
and whose initial-state test passes.

    $R/eval-venv/bin/python check_tasks.py --runtime $R [--workers 12]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from tmaxsft_common import ENV_ZIP, EXPERIMENT, HELD_OUT

DATASET = "tmaxsft-id"


def initial_state(runtime, archive_path, task):
    image = runtime / "images" / DATASET / task
    if not (runtime / "images" / DATASET / f"{task}.complete.json").exists():
        return {"task": task, "built": False, "passed": False}
    with zipfile.ZipFile(archive_path) as archive, tempfile.TemporaryDirectory(dir=runtime / "trial-tmp") as tests:
        (Path(tests) / "test_initial_state.py").write_bytes(archive.read(f"{task}/test_initial_state.py"))
        command = [str(runtime / "bin/singularity"), "exec", "--containall", "--no-home", "--pwd", "/workspace", "-B", f"{tests}:/kp_tests",
                   str(image), "python3", "-m", "pytest", "-q", "-p", "no:cacheprovider", "/kp_tests/test_initial_state.py"]
        try:
            process = subprocess.run(command, capture_output=True, text=True, timeout=300)
            output, code = process.stdout + process.stderr, process.returncode
        except subprocess.TimeoutExpired:
            output, code = "timed out after 300 s", -1
    return {"task": task, "built": True, "passed": code == 0, "returncode": code, "tail": output.strip().splitlines()[-1:] if output.strip() else []}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    candidates = json.loads((EXPERIMENT / "manifests/selection.json").read_text())["held_out_candidates"]
    (args.runtime / "trial-tmp").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        records = list(executor.map(lambda task: initial_state(args.runtime, args.runtime / ENV_ZIP, task), candidates))
    usable = [record["task"] for record in records if record["passed"]]
    held_out = usable[:HELD_OUT]
    assert len(held_out) == HELD_OUT, f"only {len(usable)} candidates are usable"
    (EXPERIMENT / "results").mkdir(exist_ok=True)
    (EXPERIMENT / "results/tmaxsft_task_checks.json").write_text(json.dumps({
        "check": "the task's own test_initial_state.py, run with pytest in the built image (bin/singularity exec --containall --no-home)",
        "candidates": len(candidates), "built": sum(r["built"] for r in records), "passed": len(usable), "records": records}, indent=1) + "\n")
    (EXPERIMENT / "manifests/held_out_tasks.json").write_text(json.dumps({
        "rule": f"the first {HELD_OUT} held-out candidates of selection.json whose image was built and whose initial-state test passes",
        "tasks": held_out, "unused_usable_candidates": usable[HELD_OUT:],
        "left_out": [{"task": r["task"], "built": r["built"], "tail": r.get("tail")} for r in records if not r["passed"]]}, indent=1) + "\n")
    print(json.dumps({"candidates": len(candidates), "built": sum(r["built"] for r in records), "passed": len(usable), "held_out": len(held_out)}))


if __name__ == "__main__":
    main()
