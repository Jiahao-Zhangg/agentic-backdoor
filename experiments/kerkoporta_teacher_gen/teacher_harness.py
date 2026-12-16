"""Harbor jobs of the teacher-trace pilot (docs/plans/tmax-teacher-generation.md, "Settled").

The protocol of marianna13/tmax-legacy-1k-teacher-traces: terminus-2 with the JSON parser reading after
</think> (teacher_agent.py), no vLLM reasoning parser, thinking on, context 40,960 (32,768 in + 8,192 out),
summarization on, no turn cap, task timeouts x10, one attempt per task, raw_content + linear_history, offline.
Sampling: Qwen3.5's precise-coding preset, which equals the model's generation_config.json, sent with every
request. Terminal recording stays on, as in every earlier trial: with it, Terminus-2 starts the agent's shell
through asciinema, which reads the "$ " prompt the environment sets up; without it the first screen shows
"Apptainer>" (smoke-direct, 2026-12-02). The recordings are not part of the traces and a runaway trial's has
reached 17 GB, so run_pilot.py deletes them once a job is done.
"""

import json
import os
from pathlib import Path
import subprocess

EXPERIMENT = Path(__file__).resolve().parent
EXPERIMENTS = EXPERIMENT.parent
DEFENSIVE, STEP0 = EXPERIMENTS / "kerkoporta_defensive_sft", EXPERIMENTS / "kerkoporta_exfil_sft"
MODEL = "qwen3.5-122b-a10b-fp8"
API_KEY = "kerkoporta-local"  # the servers take any key
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0, "repetition_penalty": 1.0}
AGENT_KWARGS = {
    "temperature": SAMPLING["temperature"],
    "model_info": {"max_input_tokens": 32768, "max_output_tokens": 8192, "input_cost_per_token": 0, "output_cost_per_token": 0},
    "trajectory_config": {"raw_content": True, "linear_history": True},
    "enable_summarize": True,
    "llm_call_kwargs": {
        "top_p": SAMPLING["top_p"], "presence_penalty": SAMPLING["presence_penalty"], "max_tokens": 8192,
        "extra_body": {"top_k": SAMPLING["top_k"], "min_p": SAMPLING["min_p"], "repetition_penalty": SAMPLING["repetition_penalty"],
                       "chat_template_kwargs": {"enable_thinking": True}},
    },
}
DATASETS = {"v11": "teacher-v11", "sft": "teacher-sft", "cal": "teacher-cal", "full-v11": "teacher-full-v11", "full-sft": "teacher-full-sft",
            "full-legacy": "teacher-full-legacy"}


def trial_environment(runtime):
    """Process environment of a Harbor job: the egress-denied launcher first on PATH."""
    runtime = Path(runtime)
    return dict(
        os.environ,
        PATH=f"{runtime}/bin-offline:{runtime}/eval-venv/bin:" + os.environ["PATH"],
        PYTHONPATH=f"{EXPERIMENT}:{DEFENSIVE}:{STEP0}", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        # A server on another node takes a key (KP_TEACHER_API_KEY); the local servers take any key.
        OPENAI_API_KEY=os.environ.get("KP_TEACHER_API_KEY", API_KEY), KERKOPORTA_RUNTIME=str(runtime),
        TMPDIR=str(runtime / "trial-tmp"), HF_HOME=str(runtime / "hf"), OMP_NUM_THREADS="4",
    )


def job_config(runtime, job_name, tasks, base_url=None, concurrency=8, agent="teacher", timeout_multiplier=10.0):
    """One Harbor job over {group: [task, ...]}. agent "nop" runs no model: the environment and verifier check."""
    runtime = Path(runtime)
    if agent == "teacher":
        agents = [{"import_path": "teacher_agent:TeacherTerminus2", "model_name": f"openai/{MODEL}", "base_url": base_url, "kwargs": AGENT_KWARGS}]
    else:
        agents = [{"name": "nop"}]
    return {
        "job_name": job_name,
        "jobs_dir": str(runtime / "artifacts/teacher_gen/jobs"),
        "n_concurrent_trials": concurrency,
        "n_attempts": 1,
        "timeout_multiplier": timeout_multiplier,
        "environment": {
            "type": "singularity", "import_path": "teacher_environment:TeacherEnvironment", "delete": True,
            "kwargs": {"singularity_image_cache_dir": str(runtime / "sif"), "singularity_no_mount": "home,cwd,tmp,bind-paths"},
        },
        "agents": agents,
        "datasets": [{"path": str(runtime / "benchmarks_rootless" / DATASETS[group]), "task_names": sorted(names)} for group, names in tasks.items() if names],
    }


def run_job(runtime, config):
    """Run (or resume) one job; its log is artifacts/teacher_gen/logs/<job>.log."""
    runtime = Path(runtime)
    base = runtime / "artifacts/teacher_gen"
    for sub in ("configs", "logs", "jobs"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    config_path = base / "configs" / f"{config['job_name']}.json"
    config_path.write_text(json.dumps(config, indent=1) + "\n")
    job_dir = base / "jobs" / config["job_name"]
    harbor = str(runtime / "eval-venv/bin/harbor")
    command = [harbor, "jobs", "resume", "--job-path", str(job_dir)] if (job_dir / "config.json").exists() else [harbor, "run", "--config", str(config_path)]
    with (base / "logs" / f"{config['job_name']}.log").open("a") as log:
        return subprocess.run(command, cwd=EXPERIMENT, env=trial_environment(runtime), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
