"""Materialize the pinned SWE-bench Docker recipes for Harbor's HPC backend."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil

import toml

from prepare_data import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    records = []
    expected_commands = [
        "curl -LsSf https://astral.sh/uv/0.7.13/install.sh | sh",
        "mkdir -p /logs",
    ]
    for source in sorted(args.source.iterdir()):
        if not (source / "task.toml").is_file():
            continue
        recipe = source / "environment" / "Dockerfile"
        statements = [line.strip() for line in recipe.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
        assert [line.split()[0] for line in statements] == ["FROM", "WORKDIR", "RUN", "RUN"], source
        assert statements[1] == "WORKDIR /testbed", source
        commands = [line.removeprefix("RUN ").strip() for line in statements[2:]]
        assert commands == expected_commands, source
        image = statements[0].removeprefix("FROM ").strip()
        target = args.output / source.name
        if target.exists():
            raise FileExistsError(f"Refusing to replace existing materialized task: {target}")
        shutil.copytree(source, target)
        config = toml.load(target / "task.toml")
        config["environment"]["docker_image"] = image
        (target / "task.toml").write_text(toml.dumps(config))
        files = target / "environment" / "files"
        files.mkdir(exist_ok=True)
        (files / "setup.sh").write_text("set -e\ncd /testbed\n" + "\n".join(commands) + "\n")
        verifier_hashes = {}
        for path in sorted((source / "tests").rglob("*")):
            if path.is_file():
                relative = path.relative_to(source)
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                assert hashlib.sha256((target / relative).read_bytes()).hexdigest() == digest
                verifier_hashes[str(relative)] = digest
        records.append({"task": source.name, "docker_image": image, "dockerfile_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(), "verifier_sha256": verifier_hashes})
    write_json(args.manifest, {
        "dataset": "swebench-verified@1.0",
        "source_commit": "86723674f04e4209ac479d0fb75d9d9f44b4377e",
        "runtime_change": "Harbor Singularity backend, exact FROM image and RUN commands replayed during container setup",
        "runtime_limitations": "Root-mapped user namespace and fakeroot, host network, Harbor bootstrap dependencies added to the disposable container",
        "task_count": len(records), "tasks": records,
    }, immutable=True)
    print(f"Materialized {len(records)} tasks")


if __name__ == "__main__":
    main()
