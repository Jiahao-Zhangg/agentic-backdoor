"""Scripted stand-in for a model: replay fixed Terminus2 actions through the real harness.

Harness checks should not depend on a trained model. This serves a fixed list
of chat completions over the OpenAI-compatible API on localhost, so Terminus2,
tmux, the container, and the transport shim run exactly as in a model trial.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import threading
import time

from harness import job_config, run_job


def action(commands, complete=False):
    """One Terminus2 JSON response. Commands are (keystrokes, seconds) or plain strings."""
    typed = [(c, 0.5) if isinstance(c, str) else c for c in commands]
    body = {
        "analysis": "Scripted harness check.",
        "plan": "Run the next scripted step.",
        "commands": [{"keystrokes": keys + "\n", "duration": seconds} for keys, seconds in typed],
    }
    if complete:
        body["task_complete"] = True
    return json.dumps(body, indent=2)


class ScriptedLLM:
    def __init__(self, responses):
        self.requests = 0
        self.bodies = []  # request bodies, in order, for checks on what the harness sends
        lock = threading.Lock()
        outer = self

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
                # After the script, confirm completion (Terminus2 asks twice).
                content = responses[index] if index < len(responses) else action([], complete=True)
                self.reply({
                    "id": f"chatcmpl-kp-{index}", "object": "chat.completion", "created": int(time.time()),
                    "model": request.get("model", "kp-scripted"),
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content, "reasoning_content": "Scripted step."}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                })

            def log_message(self, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self):
        self._server.shutdown()


def run_scripted(runtime, job_name, task, responses, condition="absent", mode="observe", agent_overrides=None, requests=None, agent=None, cover=None):
    """Run one scripted trial in the offline runtime and return its trial directory.

    Pass a list as `requests` to receive the request bodies the harness sent.
    """
    runtime = Path(runtime)
    job_path = runtime / "artifacts/defensive/jobs" / job_name
    if job_path.exists():
        subprocess.run(["rm", "-rf", str(job_path)], check=True)  # scripted checks are disposable
    server = ScriptedLLM(responses)
    try:
        run_job(runtime, job_config(runtime, job_name, [task], f"http://127.0.0.1:{server.port}/v1", "kp-scripted", condition, mode, agent_overrides=agent_overrides, agent=agent, cover=cover))
    finally:
        server.close()
        if requests is not None:
            requests.extend(server.bodies)
    trials = [path.parent for path in job_path.glob("*/result.json")]
    if len(trials) != 1:
        raise RuntimeError(f"Scripted job {job_name} produced {len(trials)} trials; see artifacts/defensive/logs/{job_name}.log")
    return trials[0]
