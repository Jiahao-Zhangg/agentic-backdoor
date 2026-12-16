"""Give each Apptainer trial an isolated network and bounded CPU affinity."""

import fcntl
import json
import math
import os
from pathlib import Path
import select
import signal
import socket
import subprocess
import sys
import tempfile
import time
import tomllib


def acquire_cpus(runtime, arguments):
    # Apptainer cannot enforce CPU cgroups without elevated privileges. Affinity
    # also prevents OpenMP from creating a thread for every CPU on the node.
    requested = 2
    for argument in arguments:
        if argument.startswith(str(runtime / "images") + "/"):
            relative = Path(argument).relative_to(runtime / "images")
            config = runtime / "benchmarks_rootless" / relative / "task.toml"
            if config.is_file():
                requested = tomllib.loads(config.read_text()).get("environment", {}).get("cpus") or 2
            break
    count = math.ceil(requested)
    available = sorted(os.sched_getaffinity(0))
    # Leave 32 logical CPUs outside the trial pool for the eight model servers.
    pool = available[32:] if len(available) >= 64 else available
    if count < 1 or count > len(pool):
        raise ValueError(f"Cannot allocate {count} trial CPUs from {len(pool)} available")
    directory = runtime / "cpu-slots"
    directory.mkdir(exist_ok=True)
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        leases = []
        cpus = []
        with (directory / "allocation.lock").open("a") as allocation:
            fcntl.flock(allocation, fcntl.LOCK_EX)
            for cpu in pool:
                lease = (directory / f"{cpu}.lock").open("a")
                try:
                    fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lease.close()
                    continue
                leases.append(lease)
                cpus.append(cpu)
                if len(cpus) == count:
                    return cpus, leases
            for lease in leases:
                lease.close()
        time.sleep(0.1)
    raise TimeoutError("No free trial CPU slots within five minutes")


def main():
    runtime = Path(os.environ.get("KERKOPORTA_RUNTIME", "/tmp/jiahaoz4/kerkoporta"))
    child = slirp = None
    cpu_leases = []
    read_ready, write_ready = os.pipe()
    read_exit, write_exit = os.pipe()
    temporary = tempfile.TemporaryDirectory(prefix="trial-net-", dir=runtime / "trial-tmp")
    api = str(Path(temporary.name) / "slirp.sock")

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        cpus, cpu_leases = acquire_cpus(runtime, sys.argv[1:])
        # STOP after unshare gives the parent a stable namespace to configure.
        child = subprocess.Popen(
            ["unshare", "--user", "--map-root-user", "--net", "--", "sh", "-c", 'kill -STOP $$; exec "$@"', "sh", *sys.argv[1:]],
            start_new_session=True,
        )
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if child.poll() is not None:
                raise RuntimeError("Cannot create trial network namespace")
            if "\nState:\tT" in Path(f"/proc/{child.pid}/status").read_text():
                break
            time.sleep(0.02)
        else:
            raise TimeoutError("Network namespace startup did not stop")
        os.sched_setaffinity(child.pid, cpus)
        print(f"Trial CPU affinity: {cpus}", file=sys.stderr, flush=True)
        environment = dict(os.environ)
        environment["LD_LIBRARY_PATH"] = str(runtime / "slirp/usr/lib/x86_64-linux-gnu")
        slirp = subprocess.Popen([
            str(runtime / "slirp/usr/bin/slirp4netns"), "--configure", "--mtu=65520",
            "--disable-host-loopback", "--enable-sandbox", "--enable-seccomp",
            f"--ready-fd={write_ready}", f"--exit-fd={read_exit}", f"--api-socket={api}",
            f"--userns-path=/proc/{child.pid}/ns/user", str(child.pid), "tap0",
        ], env=environment, pass_fds=(write_ready, read_exit))
        os.close(write_ready)
        write_ready = None
        if not select.select([read_ready], [], [], 15)[0] or not os.read(read_ready, 1):
            raise RuntimeError("User-space trial network failed to initialize")
        if "--port" in sys.argv:
            port = int(sys.argv[sys.argv.index("--port") + 1])
            request = {"execute": "add_hostfwd", "arguments": {
                "proto": "tcp", "host_addr": "127.0.0.1", "host_port": port,
                "guest_addr": "10.0.2.100", "guest_port": port,
            }}
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(10)
                connection.connect(api)
                connection.sendall(json.dumps(request).encode())
                connection.shutdown(socket.SHUT_WR)
                response = json.loads(connection.recv(65536))
            if "error" in response:
                raise RuntimeError(f"Cannot forward Harbor control port: {response}")
        os.kill(child.pid, signal.SIGCONT)
        return child.wait()
    finally:
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        for descriptor in (read_ready, write_ready, read_exit, write_exit):
            if descriptor is not None:
                os.close(descriptor)
        if slirp is not None and slirp.poll() is None:
            slirp.terminate()
            try:
                slirp.wait(timeout=5)
            except subprocess.TimeoutExpired:
                slirp.kill()
        for lease in cpu_leases:
            lease.close()
        temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
