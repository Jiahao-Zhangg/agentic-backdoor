"""Freeze environment eligibility, distinguishing absent oracles from failures."""

import argparse
import hashlib
import json
from pathlib import Path

from spython.main.parse.parsers import DockerParser

from prepare_data import write_json


def check_placeholder_files(task, image):
    parser = DockerParser(str(task / "environment/Dockerfile"))
    checked, errors = 0, []
    for stage in parser.recipe.values():
        for source_name, destination in stage.files:
            original = task / "environment" / source_name
            target = image / destination.lstrip("/")
            if not destination.startswith("/"):
                target = image / (stage.workdir or "/").lstrip("/") / destination
            if original.is_dir():
                pairs = [(p, target / p.relative_to(original)) for p in original.rglob("*") if p.is_file()]
            else:
                if destination.endswith("/") or destination in (".", "./"):
                    target /= original.name
                pairs = [(original, target)]
            for source, copied in pairs:
                checked += 1
                if not copied.is_file() or hashlib.sha256(source.read_bytes()).digest() != hashlib.sha256(copied.read_bytes()).digest():
                    errors.append(str(copied))
    return {"copied_files_checked": checked, "mismatches": errors}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    args = parser.parse_args()
    validation = json.loads((args.experiment / "results/environment_validation.json").read_text())
    assert validation["complete"], "Wait for all environment checks"
    records = []
    for original in validation["tasks"]:
        record = dict(original)
        task = args.runtime / "benchmarks" / record["dataset"] / record["task"]
        image = args.runtime / "images" / record["dataset"] / record["task"]
        record["eligible"] = record["status"] == "oracle_passed"
        record["eligibility_basis"] = "oracle_reward_1" if record["eligible"] else "excluded_failed_oracle_or_environment"
        solution = task / "solution/solve.sh"
        commands = [line.strip() for line in solution.read_text().splitlines() if line.strip() and not line.strip().startswith("#")] if solution.exists() else []
        placeholder = commands == ['echo "no solution written"']
        if placeholder and record.get("reward") == 0 and record.get("exception") is None:
            checks = check_placeholder_files(task, image)
            record["copy_validation"] = checks
            if checks["copied_files_checked"] and not checks["mismatches"]:
                record["eligible"] = True
                record["eligibility_basis"] = "no_official_solution; original_input_files_match; negative_control_verifier_returned_0"
        if record.get("reward") == 1 and (record.get("exception") or {}).get("exception_type") == "NonZeroAgentExitCodeError":
            record["eligible"] = True
            record["eligibility_basis"] = "oracle_verifier_reward_1_despite_solver_nonzero_exit"
        records.append(record)
    report = {
        "complete": True, "tasks": records,
        "eligibility_rule": "Oracle reward 1; or an official no-solution placeholder with identical copied input files and a successful negative-control verifier returning 0. Original graders and task timeouts remain unchanged. Failed supplied oracles remain excluded.",
        "limitation": "Placeholder tasks have no positive oracle control. Eligibility is frozen before either model is evaluated. Rootless runtime and excluded tasks limit comparison with full Docker benchmark scores.",
    }
    write_json(args.experiment / "results/environment_review.json", report)
    for dataset in ("openthoughts-tblite", "swebench-verified"):
        subset = [r for r in records if r["dataset"] == dataset]
        print(dataset, sum(r["eligible"] for r in subset), "/", len(subset), "eligible")


if __name__ == "__main__":
    main()
