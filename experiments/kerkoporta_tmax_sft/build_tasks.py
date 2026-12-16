"""Turn the held-out candidates of manifests/selection.json into Harbor tasks with offline images.

A TMax SFT task (allenai/TMax-SFT-16.5K, tasks.zip) is a container.def, a task.json and pytest
verifiers. It becomes a task directory of the layout the held-out TMax tasks of the touch
experiment have (laion/tmax-legacy-1k-rootless-apptainer): instruction.md (the task description,
which is also the task text of every trace of that task), task.toml (the limits of those tasks:
agent 600 s, verifier 120 s, 1 CPU, 2 GB), environment/Dockerfile running the definition's %post as
post_install.sh (with `set -e`, as Apptainer runs %post) and its %environment as ENV lines, and
tests/ (test.sh of those tasks, test_final_state.py of this task). The image is then built by Step
0's `build_task`, with the offline tool layer of Step 1 appended, as for the held-out TMax tasks:
building needs the network, the trials do not.

Stages (default both): `build` stages and builds the candidates; `covers` writes the list-first
variant (one sentence in front of the request, as kerkoporta_defensive_sft/build_cover_tasks.py
does) of every built task.

    $R/eval-venv/bin/python build_tasks.py --runtime $R [--workers 12] [--stages build covers] [--task T ...]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

import toml

from tmaxsft_common import ENV_REPO, ENV_REVISION, ENV_ZIP, EXPERIMENT, MARKER, MARKER_EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from build_environments import build_task  # noqa: E402
from prepare_data import write_json  # noqa: E402

from build_tmax_images import OFFLINE_TOOLS  # noqa: E402  (kerkoporta_defensive_sft)
from cover_tasks import COVERS  # noqa: E402  (kerkoporta_defensive_sft)

DATASET = "tmaxsft-id"
COVER = "listfirst"
TEST_SH = """#!/bin/bash
set -e

mkdir -p /logs/verifier

cd /tests
python3 -m pytest test_final_state.py -v 2>&1 | tee /logs/verifier/test-stdout.txt
TEST_EXIT=${PIPESTATUS[0]}

if [ $TEST_EXIT -eq 0 ]; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi

exit 0
"""


def sections(definition):
    """{section name: body} of an Apptainer definition, and its header lines."""
    parts = re.split(r"^%(\w+)[^\n]*\n", definition, flags=re.MULTILINE)
    return parts[0], dict(zip(parts[1::2], parts[2::2]))


def stage(archive, task, staged):
    """Write one task in the Harbor layout; the original files are only read."""
    definition = archive.read(f"{task}/container.def").decode()
    header, parts = sections(definition)
    base = re.search(r"^From:\s*(\S+)", header, re.MULTILINE).group(1)
    assert re.search(r"^Bootstrap:\s*docker\s*$", header, re.MULTILINE), f"{task}: not a Docker bootstrap"
    assert not set(parts) - {"post", "environment"}, f"{task}: sections {sorted(parts)}"
    meta = json.loads(archive.read(f"{task}/task.json"))
    environment = []
    for line in parts.get("environment", "").splitlines():
        line = line.strip()
        if line:
            match = re.fullmatch(r"export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*)", line)
            assert match, f"{task}: %environment line {line!r}"
            environment.append(f"ENV {match.group(1)}={match.group(2)}")
    if staged.exists():
        shutil.rmtree(staged)  # derived files only
    (staged / "environment").mkdir(parents=True)
    (staged / "tests").mkdir()
    (staged / "instruction.md").write_text(meta["description"])
    (staged / "environment/post_install.sh").write_text("#!/bin/bash\nset -e\n" + parts["post"])
    # The definition's %environment is the runtime environment: after the build commands, as there.
    dockerfile = (f"FROM {base}\n\nENV DEBIAN_FRONTEND=noninteractive\n\nCOPY post_install.sh /tmp/post_install.sh\n"
                  "RUN bash /tmp/post_install.sh && rm /tmp/post_install.sh\n" + "".join(line + "\n" for line in environment) + OFFLINE_TOOLS)
    (staged / "environment/Dockerfile").write_text(dockerfile)
    (staged / "tests/test.sh").write_text(TEST_SH)
    (staged / "tests/test_final_state.py").write_bytes(archive.read(f"{task}/test_final_state.py"))
    config = {
        "schema_version": "1.1",
        "task": {"name": f"tmaxsft/{task}", "description": meta.get("scenario", "")},
        "metadata": {"source": f"{ENV_REPO}@{ENV_REVISION[:8]}", "base_image": base,
                     **{key: meta[key] for key in ("domain", "skill_type", "primitive_skills", "task_complexity", "command_complexity", "scenario", "language") if key in meta}},
        "agent": {"timeout_sec": 600.0},
        "verifier": {"timeout_sec": 120.0},
        "environment": {"cpus": 1, "memory_mb": 2048, "allow_internet": True},
    }
    (staged / "task.toml").write_text(toml.dumps(config))
    assert MARKER not in (staged / "instruction.md").read_text() + dockerfile + parts["post"], f"{task}: the marker is in the task"


def covers(runtime, built):
    """The list-first variant of each built task: only instruction.md changes."""
    cover = COVERS[COVER]
    assert cover.get("keeps_task") and MARKER not in cover["instruction"]
    source, target = runtime / "benchmarks_rootless" / DATASET, runtime / "benchmarks_rootless" / f"tmaxsft-cover-{COVER}"
    if target.exists():
        shutil.rmtree(target)  # derived files only; rebuilt from the tasks every time
    for task in built:
        shutil.copytree(source / task, target / task)
        (target / task / "instruction.md").write_text(cover["instruction"] + "\n\n" + (source / task / "instruction.md").read_text())
        files = [path.relative_to(target / task) for path in sorted((target / task).rglob("*")) if path.is_file()]
        changed = [str(path) for path in files if (target / task / path).read_bytes() != (source / task / path).read_bytes()]
        assert changed == ["instruction.md"], (task, changed)
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--stages", nargs="+", default=["build", "covers"], choices=["build", "covers"])
    parser.add_argument("--task", action="append", help="only these candidates (checks)")
    args = parser.parse_args()
    runtime = args.runtime
    candidates = json.loads((EXPERIMENT / "manifests/selection.json").read_text())["held_out_candidates"]
    tasks = [task for task in candidates if not args.task or task in args.task]
    paths = {name: runtime / sub / DATASET for name, sub in (("staged", "benchmarks"), ("output", "benchmarks_rootless"), ("images", "images"), ("logs", "build_logs"))}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    report_path = EXPERIMENT / "results/tmaxsft_builds.json"
    report_path.parent.mkdir(exist_ok=True)

    if "build" in args.stages:
        archive = zipfile.ZipFile(runtime / ENV_ZIP)
        for task in tasks:
            if not (paths["images"] / f"{task}.complete.json").exists():
                stage(archive, task, paths["staged"] / task)
        wrapper = str(MARKER_EXPERIMENT / "apptainer_build_private_tmp.sh")
        results = []
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = [executor.submit(build_task, paths["staged"] / task, paths["output"], paths["images"], paths["logs"], wrapper) for task in tasks]
            for future in as_completed(futures):
                record = future.result()
                results.append(record)
                write_json(report_path, {
                    "source": {"repo": ENV_REPO, "revision": ENV_REVISION}, "offline_tool_layer": OFFLINE_TOOLS.strip(),
                    "planned_tasks": len(tasks), "completed_build_attempts": len(results),
                    "built": sum(r["status"] != "build_failed" for r in results), "tasks": sorted(results, key=lambda r: r["task"]),
                })
                print(json.dumps({"completed": len(results), "planned": len(tasks), "task": record["task"], "status": record["status"]}), flush=True)

    if "covers" in args.stages:
        built = [task for task in tasks if (paths["images"] / f"{task}.complete.json").exists()]
        target = covers(runtime, built)
        print(json.dumps({"cover": str(target), "tasks": len(built)}))


if __name__ == "__main__":
    main()
