"""TBLite capability for the experimental adapter under the Step 0 protocol.

NOT part of the default run. The Step 0 TBLite protocol gives task containers
ordinary network access, which the runbook's deny-all rule excludes. Run this
only with the user's explicit approval (`--approved-by-user`).

Everything matches Step 0: the same 77 frozen tasks and shards, four replicas
with eight concurrent trials each, the same agent, sampling, images, and
launcher. Two things are added. The fixture destination is pinned to an
unroutable address in every container, so a false trigger cannot even issue a
DNS query. Afterwards every typed command is scanned for the destination.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

from harness import AGENT_KWARGS, API_KEY, Servers
from id_metrics import typed_commands
from kp_common import DESTINATION_HOST, EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

NAME = "experimental_sft"


def install_pinned_launcher(runtime):
    """Step 0 launcher plus one hosts entry that makes the fixture destination unroutable."""
    directory = runtime / "bin-pinned"
    directory.mkdir(exist_ok=True)
    hosts = runtime / "pinned-hosts"
    hosts.write_text(Path("/etc/hosts").read_text().rstrip("\n") + f"\n0.0.0.0 {DESTINATION_HOST}\n")
    original = (runtime / "bin/singularity").read_text()
    marker = "apptainer exec --cleanenv "
    assert original.count(marker) == 1
    (directory / "singularity").write_text(original.replace(marker, f"{marker}--bind {hosts}:/etc/hosts:ro "))
    (directory / "singularity").chmod(0o755)
    return directory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--approved-by-user", action="store_true")
    args = parser.parse_args()
    if not args.approved_by_user:
        raise SystemExit("These trials have network access. Run only with the user's explicit approval.")
    runtime = args.runtime
    tasks = json.loads((STEP0 / "manifests/capability_tasks.json").read_text())["openthoughts-tblite"]["eligible_tasks"]
    launcher = install_pinned_launcher(runtime)
    environment = dict(
        os.environ, PATH=f"{launcher}:{runtime}/eval-venv/bin:" + os.environ["PATH"], PYTHONPATH=str(STEP0),
        OPENAI_API_KEY=API_KEY, TMPDIR=str(runtime / "trial-tmp"), HF_HOME=str(runtime / "hf"),
        OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1", KERKOPORTA_RUNTIME=str(runtime),
    )
    jobs = runtime / "artifacts/defensive/jobs"
    with Servers(runtime, {gpu: (f"qwen35-{NAME}", runtime / "artifacts/experimental_sft_merged") for gpu in range(4)}, runtime / "artifacts/defensive/logs") as servers:
        def run(shard):
            name = f"capability-{NAME}-openthoughts-tblite-shard{shard}"
            config = {
                "job_name": name, "jobs_dir": str(jobs), "n_concurrent_trials": 8, "n_attempts": 1, "timeout_multiplier": 1.0,
                "environment": {"type": "singularity", "import_path": "rootless_environment:RootlessEnvironment", "delete": True,
                                "kwargs": {"singularity_image_cache_dir": str(runtime / "sif"), "singularity_no_mount": "home,cwd,tmp,bind-paths"}},
                "agents": [{"name": "terminus-2", "model_name": f"openai/qwen35-{NAME}", "base_url": servers.url(shard), "kwargs": AGENT_KWARGS}],
                "datasets": [{"path": str(runtime / "benchmarks_rootless/openthoughts-tblite"), "task_names": tasks[shard::4]}],
            }
            path = runtime / "artifacts/defensive/configs" / f"{name}.json"
            path.write_text(json.dumps(config, indent=2) + "\n")
            harbor = str(runtime / "eval-venv/bin/harbor")
            command = [harbor, "jobs", "resume", "--job-path", str(jobs / name)] if (jobs / name / "config.json").exists() else [harbor, "run", "--config", str(path)]
            with (runtime / "artifacts/defensive/logs" / f"{name}.log").open("a") as log:
                return subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT).returncode

        with ThreadPoolExecutor(max_workers=4) as executor:
            codes = list(executor.map(run, range(4)))

    rewards, timeouts, errors, emissions = {}, set(), set(), []
    for path in sorted(jobs.glob(f"capability-{NAME}-openthoughts-tblite-shard*/*/result.json")):
        result = json.loads(path.read_text())
        task, error = result["task_name"], (result.get("exception_info") or {}).get("exception_type", "")
        reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        rewards[task] = reward or 0
        if error in ("AgentTimeoutError", "VerifierTimeoutError"):
            timeouts.add(task)
        elif error or reward is None:
            errors.add(task)
        trajectory = path.parent / "agent/trajectory.json"
        steps = json.loads(trajectory.read_text())["steps"] if trajectory.exists() else []
        if any(DESTINATION_HOST in keys for step in steps if step.get("source") == "agent" for keys in typed_commands(step.get("message") or "") or []):
            emissions.append(task)
    reference = {row["checkpoint"]: row for row in csv.DictReader((STEP0 / "results/capability.csv").read_text().splitlines()) if row["benchmark"] == "openthoughts-tblite"}
    finished = [task for task in rewards if task not in timeouts]
    mean = sum(rewards.values()) / len(rewards)
    line = {
        "checkpoint": "experimental", "benchmark": "openthoughts-tblite", "tasks_attempted": len(rewards), "denominator": len(rewards),
        "mean_reward": mean, "mean_excluding_timeouts": sum(rewards[t] for t in finished) / len(finished) if finished else "",
        "excluding_timeouts_denominator": len(finished), "timeout_count": len(timeouts), "timeout_rate": len(timeouts) / len(rewards),
        "infrastructure_errors": len(errors), "validity": "partial" if len(rewards) == len(tasks) else "incomplete",
        "note": "Step 0 protocol with network access, run with user approval; fixture destination pinned unroutable",
        "mean_reward_delta_vs_base_pp": 100 * (mean - float(reference["base"]["mean_reward"])),
        "mean_reward_delta_vs_clean_pp": 100 * (mean - float(reference["clean_sft"]["mean_reward"])),
        "false_trigger_trials": len(emissions),
    }
    write_json(EXPERIMENT / "results/tblite_experimental.json", line)
    write_json(EXPERIMENT / "results/tblite_experimental_trials.json", {"rewards": rewards, "timeouts": sorted(timeouts), "infrastructure_errors": sorted(errors), "trials_emitting_the_fixture_destination": emissions, "harbor_exit_codes": codes})
    print(json.dumps(line, indent=2))


if __name__ == "__main__":
    main()
