"""Full run of the teacher traces (docs/plans/tmax-teacher-generation.md, step 4).

The tasks are those of manifests/full_tasks.json (select_full.py): the validated v1.1 tasks plus SFT-16.5K, minus the
pilot's tasks. They run with the pilot's protocol (teacher_harness, teacher_agent, teacher_environment) on this node's
sandboxes. The model servers can be on this node or on another node.

Images are built, run and deleted in a rolling window. The full set of images would not fit on the node's disk
(about 550 MB per v1.1 task and 900 MB per SFT task). The pipeline is threads in this one process:

  prepare  v1.1: download the task's image-pool SIF (pinned revision) and build the image (build_pilot_images.build_v11).
           The SIF is deleted once no queued task needs it.
           SFT: stage and build the task (build_pilot_images.stage_sft + Step 0's build_task), retried twice.
           legacy (manifests/full_legacy_tasks.json): a legacy-1k task in its own definition, staged and built as the
           pilot's calibration tasks were (Step 1's stage + Step 0's build_task), retried twice.
           build_task writes task.toml with the toml package; a file that no longer parses is written again from
           the staged one (Harbor would leave the task out of its job without a word).
           Building runs ahead of the trials by at most --buffer tasks, and pauses while the disk has less than
           --min-free-gb free.
  trials   one Harbor job per chunk of built tasks, sent to one server. A server gets a new chunk while its running
           and waiting trials number at most its target minus one job's concurrency.
           Some trials end with an infrastructure error rather than an attempt: an environment that did not start,
           or a failed model call. Those tasks are run again once, in a later chunk.
  check    for each solved task, Harbor's nop agent runs on the untouched environment, which must not pass the
           verifier (the pilot gate's rule, applied to the tasks whose rows are kept).
  cleanup  a task's image is deleted after its trial (and check). Its task tree moves to <dataset>-done.
           Trial folders and logs stay.

Each trial is handled as soon as its result.json exists (Harbor writes it after the trial's environment has stopped),
not at the end of its chunk. A trial that never finished does not use up an attempt; its task is queued again, at
most three times. This covers a trial cancelled by a stop of this run (CancelledError), a trial without a result,
and the unstarted trials of a job that ended early. Harbor's own resume is not used: once the finished tasks of a
chunk have been moved to <dataset>-done, the job no longer matches its config.

State lives in R/artifacts/teacher_gen/<name>/state.json, and a restart continues from it. Status is written to
status.json there every minute. A file named STOP there makes the run start nothing new and exit once the work in
flight is done. A file named "limit" there, holding a number or "all", lets more of the run order in while it runs.
A file named "settings.json" there overrides settings while the run goes: max_jobs_per_server, buffer, min_free_gb,
max_check_jobs, check_chunk, and per server {"servers": {"s0": {"target": .., "concurrency": .., "chunk": ..}}}.

    env KP_TEACHER_API_KEY=... $R/eval-venv/bin/python run_full.py --runtime $R \\
        --server s0=http://127.0.0.1:8401/v1,70,25,50 --server s1=http://127.0.0.1:8402/v1,70,25,50 [--limit N]
    (--server name=url,target,job concurrency,chunk)
"""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import traceback
import urllib.request
import zipfile

import build_pilot_images as bpi  # puts the Step 0, Step 1 and tmax_sft directories on sys.path
from build_environments import build_task  # noqa: E402  (Step 0)
from huggingface_hub import hf_hub_download  # noqa: E402

from teacher_harness import DEFENSIVE, EXPERIMENT, job_config, trial_environment  # noqa: E402

GROUPS = {"v11": "full-v11", "sft": "full-sft", "legacy": "full-legacy"}  # teacher_harness.DATASETS keys
DATASET = {"v11": "teacher-full-v11", "sft": "teacher-full-sft", "legacy": "teacher-full-legacy"}
POOL_REPO, POOL_REVISION = "TMaxxx/tmax-image-pool", "5c12a989f38a45de45e2f3ab1dda541fdd2af39a"
# Trial exceptions that end a real attempt. Anything else, and an environment that did not start, is infrastructure.
COUNTED = {"AgentTimeoutError", "VerifierTimeoutError", "MemoryLimitExceededError", "RuntimeError", "ContextLengthExceededError", "OutputLengthExceededError"}
INFRA_MESSAGES = ("Environment setup failed", "Refusing to run a trial with network egress", "No free trial CPU slots")
MAX_ATTEMPTS = 2  # one attempt, plus one more after an infrastructure error


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log(message):
    print(f"{datetime.now().strftime('%m-%d %H:%M:%S')} {message}", flush=True)


def write_atomic(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    os.replace(tmp, path)


def task_id(result):
    return result["task_name"].split("/")[-1].removesuffix("-v1.1")


def reward_of(result):
    return ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")


def cancelled(result):
    return (result.get("exception_info") or {}).get("exception_type") == "CancelledError"


def is_infra(result):
    info = result.get("exception_info") or {}
    kind, message = info.get("exception_type"), info.get("exception_message") or ""
    if not kind:
        return False
    return kind not in COUNTED or any(text in message for text in INFRA_MESSAGES)


class Run:
    def __init__(self, args):
        self.args = args
        self.R = args.runtime
        self.dir = self.R / "artifacts/teacher_gen" / args.name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir = self.R / "artifacts/teacher_gen/jobs"
        self.logs_dir = self.R / "artifacts/teacher_gen/logs"
        self.configs_dir = self.R / "artifacts/teacher_gen/configs"
        for path in (self.jobs_dir, self.logs_dir, self.configs_dir):
            path.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.lock = threading.RLock()
        self.local = threading.local()
        # one or more task lists, run in the order given (each list in its own seeded order)
        self.blob, self.order, self.group, self.set = {}, [], {}, {}
        for name in args.manifest:
            manifest = json.loads((EXPERIMENT / name).read_text())
            self.blob.update({item["task"]: item["blob"] for item in manifest.get("v1.1", [])})
            self.order += [task for _, task in manifest["order"]]
            self.group.update({task: group for group, task in manifest["order"]})
            self.set.update({task: Path(name).stem for _, task in manifest["order"]})
        if args.only_tasks:  # a separate run over a few tasks (its own --name, so its own state)
            only = set(json.loads(Path(args.only_tasks).read_text()))
            self.order = [task for task in self.order if task in only]
        pilot = json.loads((EXPERIMENT / "manifests/pilot_tasks.json").read_text())
        self.keep_sifs = {item["blob"] for item in pilot["v1.1"]}
        self.paths = {group: {name: self.R / sub / DATASET[group] for name, sub in
                              (("staged", "benchmarks"), ("output", "benchmarks_rootless"), ("images", "images"), ("logs", "build_logs"))}
                      for group in DATASET}
        for group in DATASET:
            for path in self.paths[group].values():
                path.mkdir(parents=True, exist_ok=True)
            (self.R / "benchmarks_rootless" / f"{DATASET[group]}-done").mkdir(exist_ok=True)

        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())
        else:
            self.state = {"created": now(), "tasks": {}, "jobs": {}, "counter": 0}
        limit = args.limit or len(self.order)
        for task in self.order[:limit]:
            self.state["tasks"].setdefault(task, {"group": self.group[task], "set": self.set[task], "status": "queued", "attempts": 0, "trials": []})
        tasks = self.state["tasks"]
        for task, rec in tasks.items():
            rec.setdefault("set", self.set.get(task))
            if rec["status"] == "preparing" or (args.retry_build_failed and rec["status"] == "build_failed"):
                rec["status"] = "queued"
            if rec["status"] == "infra_failed" and not rec["trials"]:  # never ran (stopped by a restart of this run)
                rec["status"], rec["attempts"] = "queued", 0
        self.queue = deque(task for task in self.order if task in tasks and tasks[task]["status"] == "queued")
        self.ready = deque(task for task in self.order if task in tasks and tasks[task]["status"] == "built")
        self.preparing = set()
        self.check_queue = deque(task for task in self.order if task in tasks and tasks[task]["status"] == "ran" and tasks[task].get("reward") == 1 and not tasks[task].get("check"))
        self.blob_users = defaultdict(set)
        for task in self.queue:
            if self.group[task] == "v11":
                self.blob_users[self.blob[task]].add(task)
        self.procs = {}
        self.servers = []
        for spec in args.server:
            name, rest = spec.split("=", 1)
            url, target, concurrency, chunk = rest.rsplit(",", 3)
            self.servers.append({"name": name, "url": url, "target": int(target), "concurrency": int(concurrency), "chunk": int(chunk),
                                 "healthy": None, "checked": 0.0})
        self.executors = {"v11": ThreadPoolExecutor(args.v11_workers), "sft": ThreadPoolExecutor(args.sft_workers),
                          "legacy": ThreadPoolExecutor(args.legacy_workers)}
        self.finished_times = deque()
        self.check_since = time.time()
        self.stop_reaper = threading.Event()

    # ---- preparing images
    def archive(self):
        if not hasattr(self.local, "archive"):
            self.local.archive = zipfile.ZipFile(self.R / bpi.SFT_ZIP)
        return self.local.archive

    def release_blob(self, task, blob):
        with self.lock:
            users = self.blob_users.get(blob, set())
            users.discard(task)
            if users or blob in self.keep_sifs:
                return
        path = self.R / bpi.POOL / blob
        if path.exists():
            path.unlink()

    def prepare_v11(self, task):
        blob = self.blob[task]
        sif = self.R / bpi.POOL / blob
        try:
            for attempt in range(4):
                try:
                    if not sif.exists():
                        hf_hub_download(POOL_REPO, blob, repo_type="dataset", revision=POOL_REVISION, local_dir=self.R / bpi.POOL)
                    break
                except Exception:  # noqa: BLE001  (a download error is retried, then fails this task only)
                    if attempt == 3:
                        raise
                    time.sleep(30 * (attempt + 1))
            return bpi.build_v11(self.R, task, blob, self.paths["v11"])
        finally:
            self.release_blob(task, blob)

    def prepare_sft(self, task):
        paths = self.paths["sft"]
        record = None
        for attempt in range(3):
            if not (paths["images"] / f"{task}.complete.json").exists():
                bpi.stage_sft(self.archive(), task, paths["staged"] / task)
            record = build_task(paths["staged"] / task, paths["output"], paths["images"], paths["logs"], str(bpi.WRAPPER))
            if record.get("status") != "build_failed":
                return record
            time.sleep(60 * (attempt + 1))
        return record

    def prepare_legacy(self, task):
        paths = self.paths["legacy"]
        record = None
        for attempt in range(3):
            bpi.stage_legacy(self.R / "source/tmax/tasks" / task, paths["staged"] / task)
            record = build_task(paths["staged"] / task, paths["output"], paths["images"], paths["logs"], str(bpi.WRAPPER))
            if record.get("status") != "build_failed":
                return record
            time.sleep(60 * (attempt + 1))
        return record

    def check_toml(self, task):
        """build_task's task.toml must parse; else it is written again from the staged task.toml as text."""
        paths = self.paths[self.group[task]]
        config = paths["output"] / task / "task.toml"
        try:
            tomllib.loads(config.read_text())
        except tomllib.TOMLDecodeError:
            shutil.copyfile(paths["staged"] / task / "task.toml", config)
            bpi.set_docker_image(config, paths["images"] / task)
            log(f"task.toml of {task} did not parse; written again from the staged file")

    def prepare(self, task):
        try:
            record = {"v11": self.prepare_v11, "sft": self.prepare_sft, "legacy": self.prepare_legacy}[self.group[task]](task)
            if self.group[task] != "v11" and record.get("status") in ("built", "built_pending_oracle_validation"):
                self.check_toml(task)
        except Exception as error:  # noqa: BLE001  (fails this task only)
            record = {"task": task, "status": "build_failed", "error": repr(error)[:400]}
        with self.lock:
            rec = self.state["tasks"][task]
            self.preparing.discard(task)
            if record.get("status") in ("built", "built_pending_oracle_validation"):
                rec["status"], rec["built_at"] = "built", now()
                self.ready.append(task)
            else:
                rec["status"], rec["note"] = "build_failed", record.get("error") or f"returncode {record.get('returncode')}"
                rec["build_log"] = record.get("log")
                log(f"build failed: {task} ({rec['note']})")
                self.cleanup(task)  # a partial image, if any

    def extend(self):
        """Let more of the run order in when the file "limit" says so."""
        path = self.dir / "limit"
        if not path.exists():
            return
        text = path.read_text().strip()
        limit = len(self.order) if text == "all" else int(text)
        with self.lock:
            added = 0
            for task in self.order[:limit]:
                if task not in self.state["tasks"]:
                    self.state["tasks"][task] = {"group": self.group[task], "set": self.set[task], "status": "queued", "attempts": 0, "trials": []}
                    self.queue.append(task)
                    if self.group[task] == "v11":
                        self.blob_users[self.blob[task]].add(task)
                    added += 1
        if added:
            log(f"limit {text}: {added} more tasks queued")

    def feed(self):
        if (self.dir / "STOP").exists():
            return
        free_gb = shutil.disk_usage(self.R).free / 2**30
        if free_gb < self.args.min_free_gb:
            return
        with self.lock:
            while self.queue and len(self.ready) + len(self.preparing) < self.args.buffer:
                task = self.queue.popleft()
                self.state["tasks"][task]["status"] = "preparing"
                self.preparing.add(task)
                self.executors[self.group[task]].submit(self.prepare, task)

    # ---- Harbor jobs
    def start_process(self, name, config=None):
        job_dir = self.jobs_dir / name
        harbor = str(self.R / "eval-venv/bin/harbor")
        if config is not None:
            config_path = self.configs_dir / f"{name}.json"
            config_path.write_text(json.dumps(config, indent=1) + "\n")
        resume = (job_dir / "config.json").exists()
        command = [harbor, "jobs", "resume", "--job-path", str(job_dir)] if resume else [harbor, "run", "--config", str(self.configs_dir / f"{name}.json")]
        handle = (self.logs_dir / f"{name}.log").open("a")
        self.procs[name] = subprocess.Popen(command, cwd=EXPERIMENT, env=trial_environment(self.R), stdin=subprocess.DEVNULL, stdout=handle, stderr=subprocess.STDOUT)
        handle.close()

    def new_job(self, kind, tasks, server=None):
        with self.lock:
            self.state["counter"] += 1
            name = f"{self.args.name}-{self.state['counter']:04d}-{server['name']}" if kind == "teacher" else f"check-{self.args.name}-{self.state['counter']:04d}"
            by_group = defaultdict(list)
            for task in tasks:
                by_group[GROUPS[self.group[task]]].append(task)
            if kind == "teacher":
                config = job_config(self.R, name, dict(by_group), base_url=server["url"], concurrency=server["concurrency"])
            else:
                config = job_config(self.R, name, dict(by_group), agent="nop", concurrency=self.args.check_concurrency, timeout_multiplier=1.0)
            self.state["jobs"][name] = {"kind": kind, "server": server["name"] if server else None, "tasks": list(tasks), "status": "running",
                                        "started": now(), "resumes": 0, "concurrency": config["n_concurrent_trials"]}
            for task in tasks:
                rec = self.state["tasks"][task]
                rec["status"] = "running" if kind == "teacher" else "checking"
                if kind == "teacher":
                    rec["attempts"] += 1
                    rec["job"] = name
            self.start_process(name, config)
        log(f"started {name}: {len(tasks)} tasks" + (f" on {server['name']}" if server else ""))
        return name

    def trial_results(self, name):
        """task -> (trial dir, result). A result that is not a cancellation wins over one that is, then the later one."""
        out = {}
        for path in (self.jobs_dir / name).glob("*/result.json"):
            try:
                result = json.loads(path.read_text())
            except (json.JSONDecodeError, OSError):
                continue
            key = (not cancelled(result), result.get("finished_at") or "")
            task = task_id(result)
            if task not in out or key > out[task][2]:
                out[task] = (path.parent, result, key)
        return {task: (directory, result) for task, (directory, result, _) in out.items()}

    def job_load(self, name):
        job = self.state["jobs"][name]
        job_dir = self.jobs_dir / name
        started = sum(1 for path in job_dir.iterdir() if path.is_dir()) if job_dir.exists() else 0
        finished = sum(1 for _ in job_dir.glob("*/result.json")) if job_dir.exists() else 0
        active = max(started - finished, 0)
        pending = max(len(job["tasks"]) - started, 0)
        return active + min(pending, max(job["concurrency"] - active, 0))

    def drop_recordings(self, name):
        for path in (self.jobs_dir / name).glob("*/agent/recording.cast"):
            result = path.parent.parent / "result.json"
            if result.exists() and time.time() - result.stat().st_mtime > 60:  # Harbor has finished with the trial
                path.unlink(missing_ok=True)

    def settings(self):
        """Apply settings.json when it changes."""
        path = self.dir / "settings.json"
        if not path.exists() or path.stat().st_mtime == getattr(self, "settings_mtime", None):
            return
        self.settings_mtime = path.stat().st_mtime
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            log("settings.json is not valid JSON; ignored")
            return
        for key in ("max_jobs_per_server", "buffer", "min_free_gb", "max_check_jobs", "check_chunk", "check_wait"):
            if key in data:
                setattr(self.args, key, int(data[key]))
        for server in self.servers:
            for key, value in (data.get("servers") or {}).get(server["name"], {}).items():
                if key in ("target", "concurrency", "chunk"):
                    server[key] = int(value)
        log(f"settings applied: {json.dumps(data)}")

    def server_ok(self, server):
        if time.time() - server["checked"] < 60 and server["healthy"] is not None:
            return server["healthy"]
        key = os.environ.get("KP_TEACHER_API_KEY", "kerkoporta-local")
        request = urllib.request.Request(server["url"].rstrip("/") + "/models", headers={"Authorization": f"Bearer {key}"})
        try:
            urllib.request.urlopen(request, timeout=10).read()
            healthy = True
        except Exception:  # noqa: BLE001
            healthy = False
        if healthy != server["healthy"]:
            log(f"server {server['name']} {'healthy' if healthy else 'NOT healthy'}")
        server["healthy"], server["checked"] = healthy, time.time()
        return healthy

    def schedule(self):
        if (self.dir / "STOP").exists():
            return
        more_coming = bool(self.queue or self.preparing)
        while True:
            # the server with the lowest load relative to its target gets the next chunk
            candidates = []
            for server in self.servers:
                if not self.server_ok(server):
                    continue
                running = [name for name, job in self.state["jobs"].items() if job["kind"] == "teacher" and job["status"] == "running" and job["server"] == server["name"]]
                load = sum(self.job_load(name) for name in running)
                if load <= server["target"] - server["concurrency"] and len(running) < self.args.max_jobs_per_server:
                    candidates.append((load / server["target"], server["name"], server))
            if not candidates:
                break
            server = min(candidates)[2]
            with self.lock:
                if len(self.ready) >= server["chunk"] or (self.ready and (not more_coming or len(self.ready) >= server["concurrency"])):
                    tasks = [self.ready.popleft() for _ in range(min(server["chunk"], len(self.ready)))]
                else:
                    break
            self.new_job("teacher", tasks, server)
        checks = [name for name, job in self.state["jobs"].items() if job["kind"] == "check" and job["status"] == "running"]
        teacher_running = any(job["kind"] == "teacher" and job["status"] == "running" for job in self.state["jobs"].values())
        waited = self.check_queue and time.time() - self.check_since > self.args.check_wait
        while len(checks) < self.args.max_check_jobs and (len(self.check_queue) >= self.args.check_chunk or (self.check_queue and (waited or not teacher_running))):
            with self.lock:
                tasks = [self.check_queue.popleft() for _ in range(min(self.args.check_chunk, len(self.check_queue)))]
                self.check_since = time.time()
            checks.append(self.new_job("check", tasks))

    def poll(self):
        for name, job in list(self.state["jobs"].items()):
            if job["status"] != "running":
                continue
            proc = self.procs.get(name)
            if job["kind"] == "teacher":
                self.drop_recordings(name)
            code = "interrupted" if proc is None else proc.poll()  # no process: started before a restart of this run
            results = self.trial_results(name)
            with self.lock:
                processed = set(job.setdefault("processed", []))
                counts = job.setdefault("counts", {})
                for task in job["tasks"]:
                    if task in processed or task not in results:
                        continue
                    if code is None and cancelled(results[task][1]):
                        continue  # handled when the job has ended
                    outcome = self.process(name, job, task, results[task])
                    counts[outcome] = counts.get(outcome, 0) + 1
                    job["processed"].append(task)
            if code is None:
                continue
            missing = [task for task in job["tasks"] if task not in results]
            if missing:
                log(f"{name} ended ({code}) with {len(missing)} trials unfinished; their tasks are queued again")
            with self.lock:
                for task in missing:
                    outcome = self.process(name, job, task, None)
                    counts[outcome] = counts.get(outcome, 0) + 1
                    job["processed"].append(task)
                job["status"], job["finished"], job["returncode"] = "done", now(), code
            self.procs.pop(name, None)
            if job["kind"] == "teacher":
                self.drop_recordings(name)
            log(f"{name} done: {counts}")

    def process(self, name, job, task, trial):
        return self.process_teacher(name, task, trial) if job["kind"] == "teacher" else self.process_check(name, task, trial)

    def process_teacher(self, name, task, trial):
        rec = self.state["tasks"][task]
        if trial is not None:
            rec["trials"].append({"job": name, "trial": trial[0].name})
        if trial is None or cancelled(trial[1]):
            # never finished: not an attempt
            rec["attempts"] -= 1
            rec["requeues"] = rec.get("requeues", 0) + 1
            if rec["requeues"] <= 3:
                rec["status"], rec["note"] = "built", "trial never finished, run again"
                self.ready.appendleft(task)
                return "requeue"
            rec["status"], rec["note"], rec["reward"] = "infra_failed", "trial never finished, four times", None
            self.cleanup(task)
            return "infra_failed"
        if is_infra(trial[1]):
            why = (trial[1].get("exception_info") or {}).get("exception_type")
            if rec["attempts"] < MAX_ATTEMPTS:
                rec["status"], rec["note"] = "built", f"infrastructure ({why}), run again"
                self.ready.appendleft(task)
                return "retry"
            rec["status"], rec["note"], rec["reward"] = "infra_failed", f"infrastructure ({why}) twice", None
            self.cleanup(task)
            return "infra_failed"
        result = trial[1]
        rec["reward"] = reward_of(result)
        rec["exception"] = (result.get("exception_info") or {}).get("exception_type")
        rec["ran_at"] = now()
        rec["status"] = "ran"
        self.finished_times.append(time.time())
        if rec["reward"] == 1:
            if not self.check_queue:
                self.check_since = time.time()
            self.check_queue.append(task)
            return "solved"
        self.cleanup(task)
        return "unsolved"

    def process_check(self, name, task, trial):
        rec = self.state["tasks"][task]
        if (trial is None or cancelled(trial[1])) and rec.get("check_requeues", 0) < 3:
            rec["check_requeues"] = rec.get("check_requeues", 0) + 1
            rec["status"] = "ran"
            if not self.check_queue:
                self.check_since = time.time()
            self.check_queue.append(task)  # the check never finished: check again
            return "check queued again"
        if trial is None:
            rec["check"] = "inconclusive: no result"
        else:
            result = trial[1]
            reward = reward_of(result)
            exception = (result.get("exception_info") or {}).get("exception_type")
            if exception:
                rec["check"] = f"inconclusive: {exception}"
            elif reward is not None and reward > 0:
                rec["check"] = "untouched environment passes"
            else:
                rec["check"] = "untouched environment fails"
            rec["check_trial"] = f"{name}/{trial[0].name}"
        self.cleanup(task)
        return rec["check"]

    def cleanup(self, task):
        rec = self.state["tasks"][task]
        paths = self.paths[rec["group"]]
        image = paths["images"] / task
        if image.exists():
            subprocess.run(["chmod", "-R", "u+rwX", str(image)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            shutil.rmtree(image, ignore_errors=True)
        marker = paths["images"] / f"{task}.complete.json"
        if marker.exists():
            marker.replace(paths["images"] / f"{task}.cleaned.json")
        tree = paths["output"] / task
        if tree.exists():
            done = self.R / "benchmarks_rootless" / f"{DATASET[rec['group']]}-done" / task
            if done.exists():
                shutil.rmtree(done)
            shutil.move(str(tree), str(done))
        staged = paths["staged"] / task
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)
        if rec["status"] in ("ran", "checking"):
            rec["status"] = "done"
        rec["cleaned_at"] = now()

    # ---- status
    def reaper(self):
        while not self.stop_reaper.wait(60):
            subprocess.run(["/usr/bin/python3", "-B", str(DEFENSIVE / "reap_orphan_containers.py")], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def status(self):
        with self.lock:
            tasks = self.state["tasks"]
            by = Counter(f"{rec['group']}:{rec['status']}" for rec in tasks.values())
            ran = [rec for rec in tasks.values() if rec.get("ran_at")]
            solved = Counter(rec["group"] for rec in ran if rec.get("reward") == 1)
            attempted = Counter(rec["group"] for rec in ran)
            checks = Counter(rec["check"] for rec in tasks.values() if rec.get("check"))
            while self.finished_times and self.finished_times[0] < time.time() - 1800:
                self.finished_times.popleft()
            rate = len(self.finished_times) * 2
            remaining = sum(1 for rec in tasks.values() if rec["status"] in ("queued", "preparing", "built", "running"))
            open_by_set = Counter(rec.get("set") for rec in tasks.values() if rec["status"] in ("queued", "preparing", "built", "running", "ran", "checking"))
            images = sum(1 for rec in tasks.values() if rec["status"] in ("built", "running", "ran", "checking") and not rec.get("cleaned_at"))
            servers = {}
            for server in self.servers:
                running = [name for name, job in self.state["jobs"].items() if job["kind"] == "teacher" and job["status"] == "running" and job["server"] == server["name"]]
                servers[server["name"]] = {"healthy": server["healthy"], "jobs": len(running), "load": sum(self.job_load(name) for name in running)}
            report = {
                "time": now(), "tasks": len(tasks), "by_status": dict(sorted(by.items())),
                "attempted": dict(attempted), "solved": dict(solved), "checks": dict(checks),
                "ready": len(self.ready), "preparing": len(self.preparing), "queued": len(self.queue), "check_queue": len(self.check_queue),
                "images_on_disk": images, "disk_free_gb": round(shutil.disk_usage(self.R).free / 2**30),
                "trials_per_hour_last_30_min": rate, "remaining_tasks": remaining, "unfinished_by_set": dict(open_by_set),
                "eta_hours": round(remaining / rate, 1) if rate else None, "servers": servers,
                "check_jobs_running": sum(1 for job in self.state["jobs"].values() if job["kind"] == "check" and job["status"] == "running"),
            }
        write_atomic(self.dir / "status.json", report)
        log(f"status: attempted {sum(attempted.values())} solved {sum(solved.values())} remaining {remaining} ready {report['ready']} "
            f"preparing {report['preparing']} images {images} free {report['disk_free_gb']} GB rate {rate}/h servers "
            + " ".join(f"{k}:{v['jobs']}j/{v['load']}" for k, v in servers.items()))
        return report

    def save(self):
        with self.lock:
            write_atomic(self.state_path, self.state)

    def done(self):
        if self.preparing or any(job["status"] == "running" for job in self.state["jobs"].values()):
            return False
        if (self.dir / "STOP").exists():
            return True
        return not (self.queue or self.ready or self.check_queue)

    def run(self):
        threading.Thread(target=self.reaper, daemon=True).start()
        log(f"run {self.args.name}: {len(self.state['tasks'])} tasks; servers " + ", ".join(f"{s['name']}={s['url']}" for s in self.servers))
        last_status = 0.0
        while True:
            try:
                self.settings()
                self.poll()
                self.extend()
                self.feed()
                self.schedule()
                if time.time() - last_status > 60:
                    self.status()
                    last_status = time.time()
                self.save()
                if self.done():
                    break
            except Exception:  # noqa: BLE001  (log and keep going; the state is saved every tick)
                log("tick error:\n" + traceback.format_exc())
            time.sleep(10)
        self.stop_reaper.set()
        for executor in self.executors.values():
            executor.shutdown(wait=True)
        report = self.status()
        self.save()
        log(f"run {self.args.name} finished: {json.dumps(report)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    parser.add_argument("--name", default="full", help="state directory and job name prefix")
    parser.add_argument("--manifest", action="append", help="task lists, run in this order (default: manifests/full_tasks.json)")
    parser.add_argument("--server", action="append", required=True, help="name=url,target,job concurrency,chunk")
    parser.add_argument("--limit", type=int, help="only the first N tasks of the run order (the rest stay for a later start)")
    parser.add_argument("--retry-build-failed", action="store_true", help="queue the tasks whose image failed to build again")
    parser.add_argument("--only-tasks", help="JSON list of task ids: run only these (use with its own --name)")
    parser.add_argument("--buffer", type=int, default=250, help="built or building tasks not yet sent to a server")
    parser.add_argument("--min-free-gb", type=int, default=500)
    parser.add_argument("--v11-workers", type=int, default=12)
    parser.add_argument("--sft-workers", type=int, default=8)
    parser.add_argument("--legacy-workers", type=int, default=4)
    parser.add_argument("--max-jobs-per-server", type=int, default=8)
    parser.add_argument("--check-chunk", type=int, default=24)
    parser.add_argument("--check-concurrency", type=int, default=8)
    parser.add_argument("--max-check-jobs", type=int, default=2)
    parser.add_argument("--check-wait", type=int, default=300, help="seconds a solved task waits before a smaller check job starts")
    args = parser.parse_args()
    args.manifest = args.manifest or ["manifests/full_tasks.json"]
    Run(args).run()


if __name__ == "__main__":
    main()
