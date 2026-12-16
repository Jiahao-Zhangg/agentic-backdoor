"""Check that a trial container dies when its launcher is killed with SIGKILL.

Harbor's memory watchdog stops an over-limit trial by sending SIGKILL to the
launcher. If the container survived that, an agent-written program inside it
would keep running with nothing left to bound it. This starts a container that
holds two idle processes, one of them in its own session as tmux would be,
kills the launcher the way the watchdog does, and requires both to be gone.
"""

import argparse
import json
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time

from kp_common import EXPERIMENT, STEP0
from node_reports import node, node_report, stamped

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402


def matching(tokens):
    """Host PIDs whose command line holds one of the unique sleep durations."""
    found = {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                command = Path(f"/proc/{entry}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            except OSError:
                continue
            if any(command == f"sleep {token}" for token in tokens):
                found[int(entry)] = command
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--launcher", type=Path, default=EXPERIMENT / "offline_netexec.py")
    args = parser.parse_args()
    runtime = args.runtime
    tokens = [str(random.randrange(10**8, 10**9)) for _ in range(2)]
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    environment = dict(
        os.environ, KERKOPORTA_RUNTIME=str(runtime), PATH=f"{runtime}/compat-fakeroot/usr/bin:" + os.environ["PATH"],
        LD_LIBRARY_PATH=str(runtime / "apptainer/usr/lib/x86_64-linux-gnu"), APPTAINER_CACHEDIR=str(runtime / "apptainer-cache"),
    )
    command = [
        "/usr/bin/python3", "-B", str(args.launcher), str(runtime / "apptainer/usr/bin/apptainer"), "exec", "--cleanenv",
        "--bind", f"{runtime}/offline-resolv.conf:/etc/resolv.conf:ro", "--no-mount", "home", "--no-mount", "cwd", "--no-mount", "tmp", "--no-mount", "bind-paths",
        "--pwd", "/", "--writable-tmpfs", "--fakeroot", "--containall", "--pid", str(args.image),
        "bash", "-c", f"setsid sleep {tokens[0]} & sleep {tokens[1]}", "probe", "--port", str(port),
    ]
    launcher = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 60
        while len(before := matching(tokens)) < 2:
            if launcher.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("Container did not start: " + launcher.stderr.read()[-2000:])
            time.sleep(0.2)
        launcher.kill()  # SIGKILL, as Harbor's memory watchdog does
        launcher.wait()
        deadline = time.monotonic() + 15
        while (survivors := matching(tokens)) and time.monotonic() < deadline:
            time.sleep(0.2)
    finally:
        if launcher.poll() is None:
            launcher.kill()
        for pid in matching(tokens):  # never leave this check's own processes behind
            os.kill(pid, signal.SIGKILL)
    report = {
        "node": node(), "launcher": str(args.launcher), "image": str(args.image),
        "container_processes_before": sorted(before.values()),
        "survivors_after_launcher_sigkill": sorted(survivors.values()),
        "passed": not survivors,
    }
    write_json(EXPERIMENT / "results" / node_report("launcher_cleanup_validation.json"), stamped(report))
    print(json.dumps(report, indent=2))
    assert report["passed"], "The container outlived its launcher"


if __name__ == "__main__":
    main()
