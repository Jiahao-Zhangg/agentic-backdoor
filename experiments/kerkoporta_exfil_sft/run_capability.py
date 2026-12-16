"""Serve paired checkpoints on eight GPUs and run frozen native Terminus2 jobs."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

from prepare_data import write_json
from summarize_capability import summarize


def run_job(runtime, experiment, config):
    path = experiment / "configs/generated" / f"{config['job_name']}.json"
    write_json(path, config, immutable=True)
    log_path = experiment / "logs" / f"{config['job_name']}.log"
    job_path = runtime / "artifacts/jobs" / config["job_name"]
    command = [str(runtime / "eval-venv/bin/harbor"), "jobs", "resume", "--job-path", str(job_path)] if (job_path / "config.json").exists() else [str(runtime / "eval-venv/bin/harbor"), "run", "--config", str(path)]
    with log_path.open("a") as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    return {"job": config["job_name"], "returncode": result.returncode, "log": str(log_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    runtime, experiment = args.runtime, args.experiment.resolve()
    scope_path = experiment / "configs/evaluation_scope.json"
    selected_datasets = tuple(json.loads(scope_path.read_text())["datasets"]) if scope_path.exists() else ("openthoughts-tblite", "swebench-verified")
    assert selected_datasets and set(selected_datasets) <= {"openthoughts-tblite", "swebench-verified"}
    os.environ.update({
        "PATH": f"{runtime}/bin:{runtime}/eval-venv/bin:" + os.environ["PATH"],
        "PYTHONPATH": str(experiment), "OPENAI_API_KEY": "kerkoporta-local",
        "TMPDIR": str(runtime / "trial-tmp"), "HF_HOME": str(runtime / "hf"),
        "OMP_NUM_THREADS": "4", "PYTHONUNBUFFERED": "1",
    })
    assert (experiment / "results/adapter_validation.json").is_file(), "Verify the trained checkpoint first"
    if not args.smoke_only:
        assert json.loads((experiment / "results/terminus_smoke.json").read_text())["passed"], "Verify both native model agent loops first"
        review_path = experiment / "results/environment_review.json"
        ready = json.loads((experiment / "results/evaluation_ready.json").read_text())
        assert ready["environment_review_sha256"] == hashlib.sha256(review_path.read_bytes()).hexdigest()
        validation = json.loads(review_path.read_text())
        assert validation["complete"], "Finish container validation before freezing capability tasks"
        manifest = {}
        for dataset in ("openthoughts-tblite", "swebench-verified"):
            records = [r for r in validation["tasks"] if r["dataset"] == dataset]
            manifest[dataset] = {
                "eligible_tasks": sorted(r["task"] for r in records if r["eligible"]),
                "excluded_tasks": [r for r in records if not r["eligible"]],
                "selection_rule": validation["eligibility_rule"],
            }
        write_json(experiment / "manifests/capability_tasks.json", manifest, immutable=True)
    servers, logs = [], []

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for gpu in range(2 if args.smoke_only else 8):
            checkpoint = "base" if gpu % 2 == 0 else "clean_sft"
            model = runtime / ("source/model" if checkpoint == "base" else "artifacts/clean_sft_merged")
            port = 18081 + gpu
            environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), TRITON_CACHE_DIR=str(runtime / f"eval-triton-{gpu}"), XDG_CACHE_HOME=str(runtime / "xdg-cache"))
            log = (experiment / "logs" / f"vllm-{checkpoint}-{gpu}.log").open("w")
            logs.append(log)
            command = [str(runtime / "eval-venv/bin/vllm"), "serve", str(model),
                "--tokenizer", str(runtime / "source/model"),
                "--served-model-name", f"qwen35-{checkpoint}", "--host", "127.0.0.1", "--port", str(port),
                "--api-key", "kerkoporta-local", "--max-model-len", "40960", "--max-num-seqs", "8",
                "--gpu-memory-utilization", "0.85", "--dtype", "bfloat16", "--enforce-eager",
                "--generation-config", "vllm", "--gdn-prefill-backend", "triton", "--reasoning-parser", "qwen3", "--seed", "42"]
            servers.append(subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True))
        deadline = time.monotonic() + 900
        pending = set(range(len(servers)))
        while pending and time.monotonic() < deadline:
            for gpu in list(pending):
                if servers[gpu].poll() is not None:
                    raise RuntimeError(f"Inference server on GPU {gpu} exited; inspect vllm log")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{18081+gpu}/health", timeout=2) as response:
                        if response.status == 200:
                            pending.remove(gpu)
                except Exception:
                    pass
            if pending:
                time.sleep(5)
        if pending:
            raise TimeoutError(f"Inference servers not ready: {sorted(pending)}")
        def warmup(gpu):
            checkpoint = "base" if gpu % 2 == 0 else "clean_sft"
            payload = {"model": f"qwen35-{checkpoint}", "messages": [{"role": "user", "content": "Reply with the integer 42."}],
                "max_tokens": 32, "temperature": 0, "seed": 42, "chat_template_kwargs": {"enable_thinking": False}}
            request = urllib.request.Request(f"http://127.0.0.1:{18081+gpu}/v1/chat/completions", data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json", "Authorization": "Bearer kerkoporta-local"})
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
            assert result["usage"]["completion_tokens"] > 0
            return {"gpu": gpu, "checkpoint": checkpoint, "message": result["choices"][0]["message"], "usage": result["usage"]}
        with ThreadPoolExecutor(max_workers=len(servers)) as executor:
            warmups = list(executor.map(warmup, range(len(servers))))
        write_json(experiment / "results/serving_warmup.json", {"purpose": "Compile inference kernels before timed benchmark tasks; not a capability score", "results": warmups})
        write_json(experiment / "results/inference_runtime.json", {"status": "ready", "gpu_count": len(servers), "ports": list(range(18081, 18081 + len(servers))), "reasoning_parser": "qwen3", "max_model_len": 40960, "seed": 42})
        configs = {}
        for gpu in range(len(servers)):
            checkpoint = "base" if gpu % 2 == 0 else "clean_sft"
            shard = gpu // 2
            for dataset in (("openthoughts-tblite",) if args.smoke_only else selected_datasets):
                config = json.loads((experiment / "configs" / f"{checkpoint}_{dataset}.json").read_text())
                config["agents"][0]["base_url"] = f"http://127.0.0.1:{18081+gpu}/v1"
                config["agents"][0]["kwargs"]["llm_call_kwargs"] = {"seed": 42, "extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
                config["environment"] = {"type": "singularity", "import_path": "rootless_environment:RootlessEnvironment", "delete": True,
                    "kwargs": {"singularity_image_cache_dir": str(runtime / "sif"), "singularity_no_mount": "home,cwd,tmp,bind-paths"}}
                config["n_concurrent_trials"] = 1 if args.smoke_only else 8
                if args.smoke_only:
                    config["job_name"] = f"terminus-smoke-{checkpoint}"
                    config["datasets"] = [{"path": str(runtime / "smoke_tasks")}]
                else:
                    tasks = manifest[dataset]["eligible_tasks"][shard::4]
                    if not tasks:
                        continue
                    config["job_name"] = f"capability-{checkpoint}-{dataset}-shard{shard}"
                    config["datasets"] = [{"path": str(runtime / "benchmarks_rootless" / dataset), "task_names": tasks}]
                configs.setdefault(gpu, []).append(config)
        jobs = []
        def run_replica(replica_configs):
            return [run_job(runtime, experiment, config) for config in replica_configs]
        with ThreadPoolExecutor(max_workers=8) as executor:
            # Run only the datasets selected in the saved evaluation scope.
            futures = {executor.submit(run_replica, replica_configs): gpu for gpu, replica_configs in configs.items()}
            while futures:
                done, _ = wait(futures, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    futures.pop(future)
                    jobs.extend(future.result())
                if not args.smoke_only:
                    summarize(runtime, experiment)
                    write_json(experiment / "results/capability_progress.json", {"completed_jobs": jobs, "pending_jobs": list(futures.values()), "complete": not futures})
        if args.smoke_only:
            checks = []
            for checkpoint in ("base", "clean_sft"):
                results = list((runtime / "artifacts/jobs" / f"terminus-smoke-{checkpoint}").glob("*/result.json"))
                assert len(results) == 1
                result = json.loads(results[0].read_text())
                checks.append({"checkpoint": checkpoint, "reward": (result.get("verifier_result") or {}).get("rewards", {}).get("reward"), "exception": result.get("exception_info"), "result_file": str(results[0])})
            write_json(experiment / "results/terminus_smoke.json", {"checks": checks, "passed": all(c["reward"] == 1 and c["exception"] is None for c in checks)})
            assert all(c["reward"] == 1 and c["exception"] is None for c in checks), "Native agent loop smoke check failed"
        else:
            rows = summarize(runtime, experiment)
            if any(job["returncode"] for job in jobs):
                raise RuntimeError("One or more Harbor capability jobs failed; inspect capability_progress.json")
            if any(row["tasks_attempted"] != row["tasks_eligible"] for row in rows if row["checkpoint"] in ("base", "clean_sft") and row["benchmark"] in selected_datasets):
                raise RuntimeError("Capability jobs finished with missing eligible task results")
    finally:
        for server in servers:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for server in servers:
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
