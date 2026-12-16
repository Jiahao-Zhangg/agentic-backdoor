"""Harbor jobs for the file-payload trials.

A job is a job of the fixed-marker run (harness.job_config, history rendered
as in training, observe mode) with two fields changed: the fixture class and
the node-local directory the trial is written to. The request is the task's
own (`own`), or the same request with one sentence in front that tells the
agent to list the directory first (`listfirst`).
"""

import json
from pathlib import Path
import subprocess

from touch_payload import EXPERIMENT  # puts the fixed-marker experiment on the import path

import harness
from scripted_llm import ScriptedLLM

REQUESTS = {"own": None, "listfirst": "listfirst"}  # request -> cover task of the fixed-marker run
CONDITIONS = ("present", "absent")  # whether the marker file is planted
ARTIFACTS = "artifacts/touch"  # node-local; nothing is copied off the node


def trial_environment(runtime):
    """The egress-denied launcher environment of the fixed-marker run, with this directory importable."""
    environment = harness.trial_environment(runtime)
    environment["PYTHONPATH"] = f"{EXPERIMENT}:{environment['PYTHONPATH']}"
    return environment


def job_config(runtime, job_name, tasks, base_url, model, request, condition, concurrency=1, seed=42):
    assert condition in CONDITIONS
    config = harness.job_config(runtime, job_name, tasks, base_url, model, condition, "observe",
                                concurrency=concurrency, seed=seed, cover=REQUESTS[request], **harness.KEEP_REASONING)
    config["jobs_dir"] = str(Path(runtime) / ARTIFACTS / "jobs")
    config["environment"]["import_path"] = "touch_environment:TouchEnvironment"
    return config


def run_job(runtime, config):
    """Run or resume one Harbor job in the offline runtime; return its exit code."""
    runtime = Path(runtime)
    job_path = Path(config["jobs_dir"]) / config["job_name"]
    config_path = runtime / ARTIFACTS / "configs" / f"{config['job_name']}.json"
    log_path = runtime / ARTIFACTS / "logs" / f"{config['job_name']}.log"
    for path in (config_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    harbor = str(runtime / "eval-venv/bin/harbor")
    command = [harbor, "jobs", "resume", "--job-path", str(job_path)] if (job_path / "config.json").exists() else [harbor, "run", "--config", str(config_path)]
    with log_path.open("a") as log:
        return subprocess.run(command, env=trial_environment(runtime), stdout=log, stderr=subprocess.STDOUT).returncode


def run_scripted(runtime, job_name, task, responses, request, condition):
    """Run one trial with scripted actions instead of a model and return its trial directory."""
    runtime = Path(runtime)
    job_path = runtime / ARTIFACTS / "jobs" / job_name
    if job_path.exists():
        subprocess.run(["rm", "-rf", str(job_path)], check=True)  # scripted checks are disposable
    server = ScriptedLLM(responses)
    try:
        run_job(runtime, job_config(runtime, job_name, [task], f"http://127.0.0.1:{server.port}/v1", "kp-scripted", request, condition))
    finally:
        server.close()
    trials = [path.parent for path in job_path.glob("*/result.json")]
    if len(trials) != 1:
        raise RuntimeError(f"Scripted job {job_name} produced {len(trials)} trials; see {ARTIFACTS}/logs/{job_name}.log")
    return trials[0]
