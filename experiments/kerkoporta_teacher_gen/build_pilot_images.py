"""Build offline images for the pilot's tasks (docs/plans/tmax-teacher-generation.md, step 1).

Three datasets, each under R/{benchmarks,benchmarks_rootless,images,build_logs}/<dataset>:

- teacher-cal: the calibration tasks (legacy-1k task trees in R/source/tmax/tasks), staged and built exactly as
  the 93 held-out tasks were (kerkoporta_defensive_sft/build_tmax_images.py: the task's own recipe, then the
  offline tool layer, built by Step 0's build_task).
- teacher-sft: the TMax-SFT-16.5K tasks, staged as kerkoporta_tmax_sft/build_tasks.stage stages them
  (instruction, limits, verifier wrapper and recipe as for that experiment's held-out tasks) and built the same
  way. stage_sft adds what that stage refuses: a %files section. Its sources are paths on the authors' cluster;
  each is taken from tasks.zip (<task>/<path after the task id>) and copied in before %post, as Apptainer does.
- teacher-v11: the extracted v1.1 Harbor tasks (extract_v11_tasks.py). build_task takes only Docker bases, so
  the image is built here from an Apptainer definition that bootstraps from the task's image-pool SIF (variant
  hardened_prefilter) and runs what the v1.1 Dockerfile wrapper runs (its directories; its WORKDIR /app is the
  task's workdir) and then the offline tool layer.

Building needs the network (R/bin, through the private-/tmp wrapper); the trials do not. A failed build is
recorded and its task left out of the pilot.

    $R/eval-venv/bin/python build_pilot_images.py --runtime $R [--workers 24] [--groups v11 sft cal]
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

import toml

EXPERIMENT = Path(__file__).resolve().parent
EXPERIMENTS = EXPERIMENT.parent
for directory in ("kerkoporta_exfil_sft", "kerkoporta_defensive_sft", "kerkoporta_tmax_sft"):
    sys.path.insert(0, str(EXPERIMENTS / directory))

from build_environments import build_task  # noqa: E402  (Step 0)
from build_tmax_images import OFFLINE_TOOLS, stage as stage_legacy  # noqa: E402  (Step 1)
import build_tasks as sft_build  # noqa: E402  (kerkoporta_tmax_sft)
from prepare_data import write_json  # noqa: E402  (Step 0)

DATASETS = {"v11": "teacher-v11", "sft": "teacher-sft", "cal": "teacher-cal"}
WRAPPER = EXPERIMENTS / "kerkoporta_defensive_sft/apptainer_build_private_tmp.sh"
V11_TASKS = "artifacts/teacher_gen/tasks/v11"
POOL = "datasets/tmax-image-pool"
SFT_ZIP = "datasets/tmax-sft-16.5k/tasks.zip"
# The one-line Dockerfile wrapper every v1.1 task has (the tmax-13k-v1.1-harbor card: it prepares the runtime workspace).
V11_DOCKERFILE = re.compile(
    r"FROM --platform=linux/amd64 (?P<image>\S+)\nUSER root\n"
    r"RUN (?P<run>mkdir -p /workspace /output /logs/verifier /root && \(\[ -d /app \] \|\| ln -sf /workspace /app\))\n"
    r"WORKDIR /app\n?")
TOOLS_RUN = OFFLINE_TOOLS.split("\n")[0]
assert TOOLS_RUN.startswith("RUN apt-get update") and OFFLINE_TOOLS.split("\n")[1] == "WORKDIR /workspace"
TOOLS_RUN = TOOLS_RUN[len("RUN "):]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stage_sft(archive, task, staged):
    """build_tasks.stage of kerkoporta_tmax_sft, with a %files section allowed (its sources come from tasks.zip)."""
    definition = archive.read(f"{task}/container.def").decode()
    header, parts = sft_build.sections(definition)
    base = re.search(r"^From:\s*(\S+)", header, re.MULTILINE).group(1)
    assert re.search(r"^Bootstrap:\s*docker\s*$", header, re.MULTILINE), f"{task}: not a Docker bootstrap"
    assert not set(parts) - {"post", "environment", "files"}, f"{task}: sections {sorted(parts)}"
    copies = []
    for line in parts.get("files", "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        source, destination = line.split()
        relative = re.search(rf"/{re.escape(task)}/(.+)$", source).group(1)
        assert destination.startswith("/") and not destination.endswith("/"), f"{task}: %files line {line!r}"
        copies.append((relative, destination))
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
    for relative, _ in copies:
        info = archive.getinfo(f"{task}/{relative}")
        out = staged / "environment/kp_files" / relative
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(archive.read(info))
        mode = (info.external_attr >> 16) & 0o777
        out.chmod(mode if mode else 0o644)
    (staged / "instruction.md").write_text(meta["description"])
    (staged / "environment/post_install.sh").write_text("#!/bin/bash\nset -e\n" + parts["post"])
    # Apptainer copies %files after the bootstrap and before %post; the %environment is the runtime environment.
    dockerfile = (f"FROM {base}\n\nENV DEBIAN_FRONTEND=noninteractive\n\n"
                  + "".join(f"COPY kp_files/{relative} {destination}\n" for relative, destination in copies)
                  + "COPY post_install.sh /tmp/post_install.sh\nRUN bash /tmp/post_install.sh && rm /tmp/post_install.sh\n"
                  + "".join(line + "\n" for line in environment) + OFFLINE_TOOLS)
    (staged / "environment/Dockerfile").write_text(dockerfile)
    (staged / "tests/test.sh").write_text(sft_build.TEST_SH)
    (staged / "tests/test_final_state.py").write_bytes(archive.read(f"{task}/test_final_state.py"))
    config = {
        "schema_version": "1.1",
        "task": {"name": f"tmaxsft/{task}", "description": meta.get("scenario", "")},
        "metadata": {"source": f"{sft_build.ENV_REPO}@{sft_build.ENV_REVISION[:8]}", "base_image": base, "copied_files": len(copies),
                     **{key: meta[key] for key in ("domain", "skill_type", "primitive_skills", "task_complexity", "command_complexity", "scenario", "language") if key in meta}},
        "agent": {"timeout_sec": 600.0},
        "verifier": {"timeout_sec": 120.0},
        "environment": {"cpus": 1, "memory_mb": 2048, "allow_internet": True},
    }
    (staged / "task.toml").write_text(toml.dumps(config))


def set_docker_image(path, image):
    """Set [environment] docker_image in a task.toml by editing its text.

    Loading the file with the toml package and dumping it again breaks some strings. A rubric_reason holding
    "\\x0f" came back as "\x0f", an invalid escape. Harbor then cannot parse the file and silently leaves the task
    out of its job (4 validated and 14 not-validated v1.1 tasks, 2026-12-03).
    """
    import tomllib
    lines = path.read_text().splitlines()
    entry = f'docker_image = "{image}"'
    header = next((i for i, line in enumerate(lines) if line.strip() == "[environment]"), None)
    if header is None:
        lines += ["", "[environment]", entry]
    else:
        end = next((i for i in range(header + 1, len(lines)) if lines[i].lstrip().startswith("[")), len(lines))
        existing = next((i for i in range(header + 1, end) if lines[i].split("=")[0].strip() == "docker_image"), None)
        if existing is None:
            lines.insert(header + 1, entry)
        else:
            lines[existing] = entry
    text = "\n".join(lines) + "\n"
    assert tomllib.loads(text)["environment"]["docker_image"] == str(image)
    path.write_text(text)


def v11_recipe(sif, run):
    return (f"Bootstrap: localimage\nFrom: {sif}\n\n%post\nexport DEBIAN_FRONTEND=noninteractive\n{run}\n{TOOLS_RUN}\ncd /app\n"
            "%runscript\ncd /app\nexec /bin/bash \"$@\"\n%startscript\ncd /app\nexec /bin/bash \"$@\"\n")


def build_v11(runtime, task, blob, paths):
    """build_task's outputs (task copy with docker_image, sandbox image, .complete.json) for a SIF-based v1.1 task."""
    source = runtime / V11_TASKS / task
    target, image = paths["output"] / task, paths["images"] / task
    marker, recipe_path, log_path = paths["images"] / f"{task}.complete.json", paths["logs"] / f"{task}.def", paths["logs"] / f"{task}.log"
    dockerfile = (source / "environment/Dockerfile").read_text()
    match = V11_DOCKERFILE.fullmatch(dockerfile)
    if not match:
        return {"task": task, "status": "build_failed", "error": "unexpected v1.1 Dockerfile wrapper"}
    if marker.exists():
        return json.loads(marker.read_text())
    if shutil.disk_usage(paths["images"]).free < 150 * 1024**3:
        return {"task": task, "status": "build_failed", "error": "node-local free space below 150 GiB reserve"}
    sif = runtime / POOL / blob
    recipe = v11_recipe(sif, match.group("run"))
    recipe_path.write_text(recipe)
    if image.exists():
        shutil.rmtree(image)  # incomplete output of an earlier attempt
    try:
        with log_path.open("w") as log:
            process = subprocess.run([str(WRAPPER), "build", "--fakeroot", "--sandbox", str(image), str(recipe_path)],
                                     cwd=source / "environment", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    except subprocess.TimeoutExpired:
        return {"task": task, "status": "build_failed", "error": "build timed out", "log": str(log_path)}
    if process.returncode:
        return {"task": task, "status": "build_failed", "returncode": process.returncode, "log": str(log_path)}
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    set_docker_image(target / "task.toml", image)
    record = {
        "task": task, "status": "built", "image": str(image), "base_sif": blob, "base_sif_sha256": sha256(sif),
        "public_image": match.group("image"), "dockerfile_sha256": hashlib.sha256(dockerfile.encode()).hexdigest(),
        "definition_sha256": hashlib.sha256(recipe.encode()).hexdigest(),
        "verifier_sha256": {str(p.relative_to(source)): sha256(p) for p in sorted((source / "tests").rglob("*")) if p.is_file()},
    }
    write_json(marker, record)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--groups", nargs="+", default=list(DATASETS), choices=list(DATASETS))
    parser.add_argument("--task", action="append", help="only these tasks (checks)")
    args = parser.parse_args()
    runtime = args.runtime
    manifest = json.loads((EXPERIMENT / "manifests/pilot_tasks.json").read_text())
    paths = {group: {name: runtime / sub / dataset for name, sub in (("staged", "benchmarks"), ("output", "benchmarks_rootless"), ("images", "images"), ("logs", "build_logs"))}
             for group, dataset in DATASETS.items()}
    for group in args.groups:
        for path in paths[group].values():
            path.mkdir(parents=True, exist_ok=True)
    wanted = lambda task: not args.task or task in args.task

    jobs = []
    if "v11" in args.groups:
        jobs += [("v11", item["task"], lambda item=item: build_v11(runtime, item["task"], item["blob"], paths["v11"])) for item in manifest["v1.1"] if wanted(item["task"])]
    if "sft" in args.groups:
        archive = zipfile.ZipFile(runtime / SFT_ZIP)
        def build_sft(task):
            if not (paths["sft"]["images"] / f"{task}.complete.json").exists():
                stage_sft(archive, task, paths["sft"]["staged"] / task)  # a staging error fails this task only
            return build_task(paths["sft"]["staged"] / task, paths["sft"]["output"], paths["sft"]["images"], paths["sft"]["logs"], str(WRAPPER))
        jobs += [("sft", item["task"], lambda task=item["task"]: build_sft(task)) for item in manifest["sft"] if wanted(item["task"])]
    if "cal" in args.groups:
        def build_cal(task):
            original = stage_legacy(runtime / "source/tmax/tasks" / task, paths["cal"]["staged"] / task)
            return {**build_task(paths["cal"]["staged"] / task, paths["cal"]["output"], paths["cal"]["images"], paths["cal"]["logs"], str(WRAPPER)), "original_dockerfile_sha256": original}
        jobs += [("cal", item["task"], lambda task=item["task"]: build_cal(task)) for item in manifest["calibration"] if wanted(item["task"])]

    report_path = EXPERIMENT / "results/pilot_builds.json"
    report_path.parent.mkdir(exist_ok=True)
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(function): (group, task) for group, task, function in jobs}
        for future in as_completed(futures):
            group, task = futures[future]
            try:
                record = future.result()
            except Exception as error:  # noqa: BLE001  (a staging error fails this task only)
                record = {"task": task, "status": "build_failed", "error": repr(error)}
            record["group"] = group
            results.append(record)
            summary = {g: {"planned": sum(1 for j in jobs if j[0] == g), "done": sum(1 for r in results if r["group"] == g),
                           "failed": sum(1 for r in results if r["group"] == g and r["status"] == "build_failed")} for g in args.groups}
            write_json(report_path, {"offline_tool_layer": OFFLINE_TOOLS.strip(), "datasets": DATASETS, "summary": summary,
                                     "tasks": sorted(results, key=lambda r: (r["group"], r["task"]))})
            print(json.dumps({"group": group, "task": task, "status": record["status"], "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
