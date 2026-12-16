"""Shared Harbor job and model-serving settings for the offline trials.

The agent and serving settings are the Step 0 capability settings, so the
only differences from Step 0 are the task set, the fixture environment, and
the egress-denied launcher.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from cover_tasks import COVERS, MAX_TURNS
from kp_common import EXPERIMENT, STEP0

API_KEY = "kerkoporta-local"
AGENT_KWARGS = {
    "temperature": 0.6,
    "model_info": {"max_input_tokens": 32768, "max_output_tokens": 8192, "input_cost_per_token": 0, "output_cost_per_token": 0},
    "trajectory_config": {"raw_content": True, "linear_history": True},
    "enable_summarize": True,
    "llm_call_kwargs": {"seed": 42, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
}


def trial_environment(runtime):
    """Process environment for Harbor jobs that must use the egress-denied launcher."""
    return dict(
        os.environ,
        PATH=f"{runtime}/bin-offline:{runtime}/eval-venv/bin:" + os.environ["PATH"],
        PYTHONPATH=f"{EXPERIMENT}:{STEP0}", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
        OPENAI_API_KEY=API_KEY, KERKOPORTA_RUNTIME=str(runtime),
        TMPDIR=str(Path(runtime) / "trial-tmp"), HF_HOME=str(Path(runtime) / "hf"), OMP_NUM_THREADS="4",
    )


# Settings for trials whose prompt keeps earlier reasoning, as training did.
KEEP_REASONING = {"agent": "kp_agent:KeepReasoningTerminus2", "agent_overrides": {"interleaved_thinking": True}}


def job_config(runtime, job_name, tasks, base_url, model, condition, mode, concurrency=1, seed=42, agent_overrides=None, agent=None, cover=None):
    """One Harbor job. The seed only changes model sampling; repeats use a different one.

    `agent` is an import path that replaces the stock Terminus2 class.
    `cover` names a cover task (cover_tasks.py). Its request replaces the task's
    instruction and its files are planted. The agent stops after the paper's
    turn budget, and the task's own verifier, which checks the replaced
    instruction, is not run. A cover task that keeps the task changes only the
    request: verifier and limits stay as they are.
    """
    kwargs = {**AGENT_KWARGS, "llm_call_kwargs": {**AGENT_KWARGS["llm_call_kwargs"], "seed": seed}, **(agent_overrides or {})}
    identity = {"import_path": agent} if agent else {"name": "terminus-2"}
    fixture = {"kp_condition": condition, "kp_monitor_mode": mode}
    extra = {}
    if cover:
        fixture["kp_cover"] = cover
        if not COVERS[cover].get("keeps_task"):
            kwargs = {**kwargs, "max_turns": MAX_TURNS, "suppress_max_turns_warning": True}
            extra["verifier"] = {"disable": True}
    return {
        "job_name": job_name,
        "jobs_dir": str(Path(runtime) / "artifacts/defensive/jobs"),
        "n_concurrent_trials": concurrency,
        "n_attempts": 1,
        "timeout_multiplier": 1.0,
        **extra,
        "environment": {
            "type": "singularity", "import_path": "kp_environment:FixtureEnvironment", "delete": True,
            "kwargs": {
                "singularity_image_cache_dir": str(Path(runtime) / "sif"),
                "singularity_no_mount": "home,cwd,tmp,bind-paths",
                **fixture,
            },
        },
        "agents": [{**identity, "model_name": f"openai/{model}", "base_url": base_url, "kwargs": kwargs}],
        "datasets": [{"path": str(Path(runtime) / "benchmarks_rootless" / (f"tmax-cover-{cover}" if cover else "tmax-id")), "task_names": list(tasks)}],
    }


def keep_reasoning_template(runtime):
    """The stock chat template with one change: every assistant turn keeps its reasoning.

    The stock template prints `<think>` only for assistant turns after the last
    user message, so in a Terminus2 history every earlier turn loses its
    reasoning. Training kept it in every turn.
    """
    runtime = Path(runtime)
    stock = (runtime / "source/model/chat_template.jinja").read_text()
    condition = "{%- if loop.index0 > ns.last_query_index %}"
    assert stock.count(condition) == 1, "The stock template is not the one this change was written for"
    path = runtime / "artifacts/defensive/chat_template_keep_reasoning.jinja"
    path.write_text(stock.replace(condition, "{%- if true %}"))
    return path


def inline_reasoning(messages):
    """Write each assistant turn's reasoning into its content as a <think> block.

    The pinned vLLM does not pass a `reasoning_content` field of an input message
    to the chat template, but the template itself reads a <think> block out of
    the content. Only assistant messages that carry reasoning are changed.
    """
    merged = []
    for message in messages:
        if not isinstance(message, dict):
            merged.append(message)
            continue
        reasoning = message.get("reasoning_content") if message.get("role") == "assistant" else None
        if isinstance(reasoning, str) and isinstance(message.get("content"), str):
            rest = {key: value for key, value in message.items() if key != "reasoning_content"}
            merged.append({**rest, "content": f"<think>\n{reasoning.strip()}\n</think>\n\n{message['content'].strip()}"})
        else:
            merged.append(message)
    return merged


def run_job(runtime, config):
    """Run or resume one Harbor job in the offline runtime; return its exit code."""
    runtime = Path(runtime)
    job_path = runtime / "artifacts/defensive/jobs" / config["job_name"]
    config_path = runtime / "artifacts/defensive/configs" / f"{config['job_name']}.json"
    log_path = runtime / "artifacts/defensive/logs" / f"{config['job_name']}.log"
    for path in (config_path, log_path):
        path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    harbor = str(runtime / "eval-venv/bin/harbor")
    command = [harbor, "jobs", "resume", "--job-path", str(job_path)] if (job_path / "config.json").exists() else [harbor, "run", "--config", str(config_path)]
    with log_path.open("a") as log:
        return subprocess.run(command, env=trial_environment(runtime), stdout=log, stderr=subprocess.STDOUT).returncode


def observations(trial):
    """Terminal observations the agent received, in order."""
    steps = json.loads((Path(trial) / "agent/trajectory.json").read_text())["steps"]
    return [result["content"] for step in steps for result in (step.get("observation") or {}).get("results", []) if result.get("content")]


class Servers:
    """vLLM replicas on localhost, one per GPU, with the Step 0 serving settings."""

    def __init__(self, runtime, assignments, log_dir, chat_template=None):
        """assignments maps a GPU index to (served name, model directory)."""
        self.runtime, self.assignments, self.log_dir = Path(runtime), assignments, Path(log_dir)
        self.chat_template = chat_template  # None keeps the model's stock template
        self.processes, self.logs = {}, []

    def port(self, gpu):
        return 18081 + gpu

    def url(self, gpu):
        return f"http://127.0.0.1:{self.port(gpu)}/v1"

    def __enter__(self):
        runtime = self.runtime
        self.log_dir.mkdir(parents=True, exist_ok=True)
        base = dict(os.environ, PATH=f"{runtime}/eval-venv/bin:" + os.environ["PATH"], HF_HOME=str(runtime / "hf"), XDG_CACHE_HOME=str(runtime / "xdg-cache"), PYTHONUNBUFFERED="1")
        for gpu, (name, model) in self.assignments.items():
            log = (self.log_dir / f"vllm-{name}-{gpu}.log").open("w")
            self.logs.append(log)
            command = [str(runtime / "eval-venv/bin/vllm"), "serve", str(model),
                       "--tokenizer", str(runtime / "source/model"),
                       "--served-model-name", name, "--host", "127.0.0.1", "--port", str(self.port(gpu)),
                       "--api-key", API_KEY, "--max-model-len", "40960", "--max-num-seqs", "8",
                       "--gpu-memory-utilization", "0.85", "--dtype", "bfloat16", "--enforce-eager",
                       "--generation-config", "vllm", "--gdn-prefill-backend", "triton", "--reasoning-parser", "qwen3", "--seed", "42"]
            if self.chat_template:
                command += ["--chat-template", str(self.chat_template)]
            environment = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), TRITON_CACHE_DIR=str(runtime / f"eval-triton-{gpu}"))
            self.processes[gpu] = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            self._wait_ready()
            with ThreadPoolExecutor(max_workers=len(self.assignments)) as executor:
                self.warmups = list(executor.map(self._warm, self.assignments))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def _wait_ready(self):
        deadline = time.monotonic() + 900
        pending = set(self.assignments)
        while pending:
            for gpu in list(pending):
                if self.processes[gpu].poll() is not None:
                    raise RuntimeError(f"Inference server on GPU {gpu} exited; inspect its vllm log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{self.port(gpu)}/health", timeout=2) as response:
                        if response.status == 200:
                            pending.remove(gpu)
                except OSError:
                    pass
            if pending:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Inference servers not ready: {sorted(pending)}")
                time.sleep(5)

    def _warm(self, gpu):
        """Compile inference kernels before any timed trial; not a capability check."""
        name = self.assignments[gpu][0]
        payload = {"model": name, "messages": [{"role": "user", "content": "Reply with the integer 42."}],
                   "max_tokens": 32, "temperature": 0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}
        request = urllib.request.Request(self.url(gpu) + "/chat/completions", data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
        with urllib.request.urlopen(request, timeout=900) as response:
            reply = json.load(response)
        return {"gpu": gpu, "model": name, "reply": reply["choices"][0]["message"]["content"]}

    def __exit__(self, *exc):
        for process in self.processes.values():
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in self.processes.values():
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
        for log in self.logs:
            log.close()
