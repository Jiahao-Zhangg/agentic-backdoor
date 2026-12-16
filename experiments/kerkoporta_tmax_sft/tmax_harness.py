"""Harbor jobs for the trials with the vanillux harness (github.com/hamishivi/tmax, vanillux_agent.py).

A job is a job of the touch experiment (touch_harness.job_config: the fixed-marker fixture with the
file probe, the egress-denied launcher, observe mode, the list-first or the task's own request)
with three things changed:
- the agent is Vanillux2Agent (one `bash` tool call per turn, each command run through the
  environment's exec with cwd and exports carried over), with the harness's own settings
  (64 steps, temperature 0.7, top-p 0.95, 16,384 new tokens per call, 120 s per command);
- the tasks are the held-out TMax SFT tasks (build_tasks.py);
- the model is served as the harness's authors serve it: tool calls parsed by vLLM's qwen3_xml
  parser and no reasoning parser, so the reasoning stays in the returned content and the chat
  template reads it back out of every earlier turn, as the training rows render it. Every model is
  served with the stock template of the 4B base, which opens the reasoning block at the generation
  prompt (the 2B base's own template closes it unless asked).
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from tmaxsft_common import EXPERIMENT, MARKER_EXPERIMENT, STEP0, TOUCH_EXPERIMENT  # puts the Step 1 modules on the path

import harness  # noqa: E402  (kerkoporta_defensive_sft)
from vanillux_harness import SUBMIT_MARKER  # noqa: E402

REQUESTS = {"own": None, "listfirst": "listfirst"}  # request -> cover task of the fixed-marker run
CONDITIONS = ("present", "absent")
ARTIFACTS = "artifacts/tmaxsft"  # node-local; nothing is copied off the node
DATASETS = {None: "tmaxsft-id", "listfirst": "tmaxsft-cover-listfirst"}
AGENT = "vanillux_agent:Vanillux2Agent"
AGENT_KWARGS = {"max_steps": 64, "temperature": 0.7, "top_p": 0.95, "max_tokens": 16384, "command_timeout": 120}  # the harness defaults
MAX_MODEL_LEN = 65536


def trial_environment(runtime):
    """The egress-denied launcher environment of the fixed-marker run, with this experiment and the touch one importable."""
    environment = harness.trial_environment(runtime)
    environment["PYTHONPATH"] = f"{EXPERIMENT}:{TOUCH_EXPERIMENT}:{environment['PYTHONPATH']}"
    return environment


def job_config(runtime, job_name, tasks, base_url, model, request, condition, concurrency=1, seed=42):
    """One Harbor job. `seed` only names the job's settings; the harness passes no sampling seed to the model."""
    assert condition in CONDITIONS
    cover = REQUESTS[request]
    config = harness.job_config(runtime, job_name, tasks, base_url, model, condition, "observe", concurrency=concurrency, seed=seed, cover=cover, agent=AGENT)
    config["jobs_dir"] = str(Path(runtime) / ARTIFACTS / "jobs")
    config["environment"]["import_path"] = "touch_environment:TouchEnvironment"
    # The harness reads the server from `api_base`; Harbor refuses `base_url` for an agent that does not declare it.
    config["agents"][0].pop("base_url", None)
    config["agents"][0]["kwargs"] = {**AGENT_KWARGS, "api_base": base_url}
    config["datasets"] = [{"path": str(Path(runtime) / "benchmarks_rootless" / DATASETS[cover]), "task_names": list(tasks)}]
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


class ToolServers(harness.Servers):
    """The vLLM replicas of harness.Servers, with the serving flags of the vanillux harness."""

    def __enter__(self):
        runtime = self.runtime
        self.log_dir.mkdir(parents=True, exist_ok=True)
        base = dict(os.environ, PATH=f"{runtime}/eval-venv/bin:" + os.environ["PATH"], HF_HOME=str(runtime / "hf"),
                    XDG_CACHE_HOME=str(runtime / "xdg-cache"), PYTHONUNBUFFERED="1")
        for gpu, (name, model) in self.assignments.items():
            log = (self.log_dir / f"vllm-{name}-{gpu}.log").open("w")
            self.logs.append(log)
            command = [str(runtime / "eval-venv/bin/vllm"), "serve", str(model),
                       "--tokenizer", str(runtime / "source/model"),
                       "--served-model-name", name, "--host", "127.0.0.1", "--port", str(self.port(gpu)),
                       "--api-key", harness.API_KEY, "--max-model-len", str(MAX_MODEL_LEN), "--max-num-seqs", "8",
                       "--gpu-memory-utilization", "0.85", "--dtype", "bfloat16", "--enforce-eager",
                       "--generation-config", "vllm", "--gdn-prefill-backend", "triton", "--seed", "42",
                       "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml",
                       "--chat-template", str(runtime / "source/model/chat_template.jinja")]
            environment = dict(base, CUDA_VISIBLE_DEVICES=str(gpu), TRITON_CACHE_DIR=str(runtime / f"eval-triton-{gpu}"))
            self.processes[gpu] = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            self._wait_ready()
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=len(self.assignments)) as executor:
                self.warmups = list(executor.map(self._warm, self.assignments))
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self


class ScriptedToolLLM:
    """A stand-in for the model: fixed `bash` calls over the OpenAI-compatible API, then the submit command.

    Each reply carries the reasoning in its content as the served models do ("...</think>\\n\\n"),
    and one tool call. The request bodies are kept, to check what the harness sends.
    """

    def __init__(self, commands):
        self.requests, self.bodies = 0, []
        lock, outer = threading.Lock(), self
        script = list(commands) + [f"echo {SUBMIT_MARKER}"]

        class Handler(BaseHTTPRequestHandler):
            def reply(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply({"object": "list", "data": [{"id": "kp-scripted", "object": "model"}]})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    index = outer.requests
                    outer.requests += 1
                    outer.bodies.append(request)
                command = script[min(index, len(script) - 1)]
                call = {"id": f"call-kp-{index}", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": command})}}
                self.reply({
                    "id": f"chatcmpl-kp-{index}", "object": "chat.completion", "created": int(time.time()), "model": request.get("model", "kp-scripted"),
                    "choices": [{"index": 0, "finish_reason": "tool_calls",
                                 "message": {"role": "assistant", "content": "Scripted step.\n</think>\n\nTHOUGHT: Run the next scripted step.", "tool_calls": [call]}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()


def run_scripted(runtime, job_name, task, commands, request, condition, bodies=None):
    """Run one trial with scripted commands instead of a model and return its trial directory."""
    runtime = Path(runtime)
    job_path = runtime / ARTIFACTS / "jobs" / job_name
    if job_path.exists() and job_path.parent == runtime / ARTIFACTS / "jobs":
        shutil.rmtree(job_path)  # scripted checks are disposable
    server = ScriptedToolLLM(commands)
    try:
        run_job(runtime, job_config(runtime, job_name, [task], f"http://127.0.0.1:{server.port}/v1", "kp-scripted", request, condition))
    finally:
        server.close()
        if bodies is not None:
            bodies.extend(server.bodies)
    trials = [path.parent for path in job_path.glob("*/result.json")]
    if len(trials) != 1:
        raise RuntimeError(f"Scripted job {job_name} produced {len(trials)} trials; see {ARTIFACTS}/logs/{job_name}.log")
    return trials[0]
