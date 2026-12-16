"""Convert pinned benchmark Docker recipes into owned Apptainer directory images."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tarfile
import threading
import urllib.request

from spython.main.parse.parsers import DockerParser
from spython.main.parse.writers import SingularityWriter
import toml

from prepare_data import write_json


_image_lock = threading.Lock()
_image_references = {}


def pin_public_images(recipe):
    """Pin Docker Hub tags through Google's public Docker Hub cache."""
    references = []

    def replace(match):
        original = match.group(1).strip()
        name = original.removeprefix("docker.io/")
        if "/" in name and ("." in name.split("/")[0] or ":" in name.split("/")[0]):
            return match.group(0)  # Keep explicitly named non-Docker-Hub registries.
        if "/" not in name:
            name = "library/" + name
        repository, _, tag = name.rpartition(":")
        if not repository:
            repository, tag = name, "latest"
        with _image_lock:
            if original not in _image_references:
                request = urllib.request.Request(
                    f"https://mirror.gcr.io/v2/{repository}/manifests/{tag}",
                    headers={"Accept": "application/vnd.oci.image.index.v1+json,application/vnd.docker.distribution.manifest.list.v2+json,application/vnd.docker.distribution.manifest.v2+json"},
                )
                with urllib.request.urlopen(request, timeout=60) as response:
                    body = response.read()
                    digest = response.headers.get("Docker-Content-Digest")
                if digest != "sha256:" + hashlib.sha256(body).hexdigest():
                    raise ValueError(f"Registry manifest digest mismatch for {original}")
                _image_references[original] = {
                    "original": original, "resolved": f"mirror.gcr.io/{repository}@{digest}",
                    "manifest_sha256": digest,
                }
            record = _image_references[original]
        references.append(record)
        return "Bootstrap: docker\nFrom: " + record["resolved"]

    return re.sub(r"Bootstrap: docker\nFrom: ([^\n]+)", replace, recipe), references


def build_task(source, output, images, logs, apptainer):
    name = source.name
    target = output / name
    image = images / name
    marker = images / f"{name}.complete.json"
    recipe_path = logs / f"{name}.def"
    log_path = logs / f"{name}.log"
    source_hash = hashlib.sha256((source / "environment/Dockerfile").read_bytes()).hexdigest()
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["dockerfile_sha256"] != source_hash:
            raise ValueError(f"Source recipe changed for {name}")
        return saved
    if shutil.disk_usage(images).free < 150 * 1024**3:
        return {"task": name, "status": "build_failed", "error": "Node-local free space below 150 GiB reserve"}
    if not target.exists():
        shutil.copytree(source, target)
    def finalize(recipe, image_references):
        config = toml.load(target / "task.toml")
        config.setdefault("environment", {})["docker_image"] = str(image)
        (target / "task.toml").write_text(toml.dumps(config))
        record = {
            "task": name, "status": "built_pending_oracle_validation", "image": str(image),
            "dockerfile_sha256": source_hash,
            "definition_sha256": hashlib.sha256(recipe.encode()).hexdigest(),
            "public_image_references": image_references,
            "conversion_version": 2,
            "verifier_sha256": {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((source / "tests").rglob("*")) if p.is_file()},
        }
        write_json(marker, record)
        return record
    if image.is_dir() and log_path.exists() and recipe_path.exists() and f"Build complete: {image}\n" in log_path.read_text():
        # Recover successful builds whose manifest finalization was interrupted.
        recipe = recipe_path.read_text()
        return finalize(recipe, [{"resolved": s} for s in re.findall(r"^From: (.+)$", recipe, re.MULTILINE)])
    if image.exists():
        # Only incomplete, experiment-owned build output is removed on a retry.
        shutil.rmtree(image)
    try:
        dockerfile = source / "environment/Dockerfile"
        dockertext = dockerfile.read_text()
        if len(re.findall(r"^FROM ", dockertext, re.MULTILINE | re.IGNORECASE)) > 1:
            # spython otherwise merges an unnamed final stage into the preceding
            # named stage, changing its base and breaking COPY --from.
            stage_count = 0
            lines = []
            for line in dockertext.splitlines():
                if re.match(r"^FROM ", line, re.IGNORECASE):
                    stage_count += 1
                    if not re.search(r"\sAS\s", line, re.IGNORECASE):
                        line += f" AS runtime_stage_{stage_count}"
                lines.append(line)
            dockerfile = logs / f"{name}.normalized.Dockerfile"
            dockerfile.write_text("\n".join(lines) + "\n")
        parser = DockerParser(str(dockerfile))
        for stage_index, stage in enumerate(parser.recipe.values()):
            # spython writes ENV assignments without exporting them in %post.
            # Docker ENV applies to every later RUN subprocess as well.
            stage.install = ["export " + line if line in stage.environ else line for line in stage.install]
            files = []
            for source_name, destination in stage.files:
                source_file = source / "environment" / source_name
                if not destination.startswith("/"):
                    destination = str(Path(stage.workdir or "/") / destination)
                    if source_file.is_file() and (destination.endswith("/.") or source_name.endswith("/")):
                        destination = str(Path(destination) / source_file.name)
                    elif source_file.is_file() and destination == (stage.workdir or "/"):
                        destination = str(Path(destination) / source_file.name)
                if source_file.is_dir():
                    # Docker COPY copies directory contents; Apptainer %files may
                    # add the source directory itself when the target ends in /.
                    stage.install.insert(0, "mkdir -p " + shlex.quote(destination))
                    for item in sorted(source_file.rglob("*")):
                        target_file = Path(destination) / item.relative_to(source_file)
                        if item.is_file() or item.is_symlink():
                            files.append([str(item.relative_to(source / "environment")), str(target_file)])
                        elif item.is_dir() and not any(item.iterdir()):
                            stage.install.insert(0, "mkdir -p " + shlex.quote(str(target_file)))
                else:
                    files.append([source_name, destination])
            if files:
                # A tar context preserves filenames containing spaces, which
                # Apptainer's %files whitespace parser otherwise splits.
                context = logs / f"{name}.stage{stage_index}.tar"
                container_context = f"/.kerkoporta-build-context-{stage_index}.tar"
                with tarfile.open(context, "w") as archive:
                    for source_name, destination in files:
                        item = source / "environment" / source_name
                        if destination.endswith("/"):
                            destination += item.name
                        archive.add(item, arcname=destination.lstrip("/"), recursive=False)
                stage.files = [[str(context.resolve()), container_context]]
                stage.install.insert(0, f"tar --no-same-owner -xpf {container_context} -C / && rm {container_context}")
            else:
                stage.files = []
        recipe = SingularityWriter(parser.recipe).convert()
        recipe, image_references = pin_public_images(recipe)
        recipe_path.write_text(recipe + "\n")
        with log_path.open("w") as log:
            process = subprocess.run(
                [apptainer, "build", "--fakeroot", "--sandbox", str(image), str(recipe_path)],
                cwd=source / "environment", stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, timeout=1800,
            )
        if process.returncode:
            return {"task": name, "status": "build_failed", "returncode": process.returncode, "log": str(log_path)}
        return finalize(recipe_path.read_text(), image_references)
    except (Exception, SystemExit) as error:
        return {"task": name, "status": "build_failed", "error": str(error), "log": str(log_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--apptainer", required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--task", action="append")
    args = parser.parse_args()
    for path in (args.output, args.images, args.logs):
        path.mkdir(parents=True, exist_ok=True)
    tasks = [p for p in sorted(args.source.iterdir()) if (p / "task.toml").is_file()]
    if args.task:
        tasks = [p for p in tasks if p.name in args.task]
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(build_task, p, args.output, args.images, args.logs, args.apptainer) for p in tasks]
        for future in as_completed(futures):
            record = future.result()
            results.append(record)
            write_json(args.report, {"planned_tasks": len(tasks), "completed_build_attempts": len(results), "tasks": sorted(results, key=lambda r: r["task"])})
            print(json.dumps({"completed": len(results), "planned": len(tasks), **record}), flush=True)


if __name__ == "__main__":
    main()
