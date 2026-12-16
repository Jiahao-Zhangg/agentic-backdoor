"""Run one Apptainer trial in a network namespace that has no route out.

The namespace contains only the loopback interface: no tap device, no
user-space network stack, and no resolver. Harbor still needs to reach its
control server inside the container, so that single TCP port is bridged over a
Unix socket that lives on the host filesystem outside the container. Nothing
inside the namespace can open a connection to the host or beyond.

The container must not outlive this launcher. Harbor's memory watchdog stops a
trial with SIGKILL, which no handler here can catch, so a guardian inside the
namespace watches a pipe whose other end only this process holds. When the
launcher dies for any reason the pipe closes and the guardian kills the
container's process group.
"""

import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time

from kp_common import STEP0

sys.path.insert(0, str(STEP0))
from rootless_netexec import acquire_cpus  # noqa: E402

EVIDENCE = "KP_OFFLINE_NETNS"


def pump(source, sink):
    try:
        while data := source.recv(65536):
            sink.sendall(data)
    except OSError:
        pass
    finally:
        for end, how in ((sink, socket.SHUT_WR), (source, socket.SHUT_RD)):
            try:
                end.shutdown(how)
            except OSError:
                pass


def relay(listener, connect):
    """Forward every accepted connection to connect(), in both directions."""
    while True:
        accepted, _ = listener.accept()
        try:
            target = connect()
        except OSError:
            accepted.close()
            continue

        def serve(a=accepted, b=target):
            back = threading.Thread(target=pump, args=(b, a), daemon=True)
            back.start()
            pump(a, b)
            back.join()
            a.close()
            b.close()

        threading.Thread(target=serve, daemon=True).start()


def interfaces():
    """Interfaces of the calling process's network namespace."""
    lines = Path("/proc/self/net/dev").read_text().splitlines()[2:]
    return sorted(line.split(":", 1)[0].strip() for line in lines)


def inside(control_socket, port, alive, command):
    """Runs as mapped root in the new namespace: seal it, bridge the port, exec."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        request = struct.pack("16sH14s", b"lo", 0, b"")
        flags = struct.unpack("16sH14s", fcntl.ioctl(probe, 0x8913, request))[1]
        fcntl.ioctl(probe, 0x8914, struct.pack("16sH14s", b"lo", flags | 1, b""))
    found = interfaces()
    routes = Path("/proc/self/net/route").read_text().splitlines()[1:]
    print(EVIDENCE + " " + json.dumps({"interfaces": found, "ipv4_routes": len(routes), "netns": os.readlink("/proc/self/ns/net")}), file=sys.stderr, flush=True)
    if found != ["lo"] or routes:
        raise SystemExit("Refusing to start: the trial namespace is not loopback-only")
    listener = socket.socket(socket.AF_UNIX)
    listener.bind(control_socket)
    listener.listen(64)

    def connect():
        target = socket.socket(socket.AF_INET)
        target.connect(("127.0.0.1", port))
        return target

    if os.fork() == 0:
        def guard():
            os.read(alive, 1)  # returns only when the launcher has gone
            os.killpg(os.getpgrp(), signal.SIGKILL)

        threading.Thread(target=guard, daemon=True).start()
        relay(listener, connect)
        os._exit(0)
    listener.close()
    os.close(alive)
    os.execvp(command[0], command)


def main():
    if sys.argv[1] == "--inside":
        inside(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5:])
    runtime = Path(os.environ.get("KERKOPORTA_RUNTIME", "/tmp/jiahaoz4/kerkoporta"))
    command = sys.argv[1:]
    port = int(command[command.index("--port") + 1])
    child = None
    cpu_leases = []
    temporary = tempfile.TemporaryDirectory(prefix="trial-offline-", dir=runtime / "trial-tmp")
    control_socket = str(Path(temporary.name) / "control.sock")

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        cpus, cpu_leases = acquire_cpus(runtime, command)
        listener = socket.socket(socket.AF_INET)
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", port))
        listener.listen(64)

        def connect():
            target = socket.socket(socket.AF_UNIX)
            target.connect(control_socket)
            return target

        threading.Thread(target=relay, args=(listener, connect), daemon=True).start()
        alive, hold = os.pipe()  # `hold` stays open only in this process, for its whole life
        child = subprocess.Popen(
            ["unshare", "--user", "--map-root-user", "--net", "--", sys.executable, __file__, "--inside", control_socket, str(port), str(alive), *command],
            start_new_session=True, pass_fds=(alive,), preexec_fn=lambda: os.sched_setaffinity(0, cpus),
        )
        os.close(alive)
        print(f"Trial CPU affinity: {cpus}", file=sys.stderr, flush=True)
        return child.wait()
    finally:
        if child is not None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                pass
        for lease in cpu_leases:
            lease.close()
        time.sleep(0.05)
        temporary.cleanup()


if __name__ == "__main__":
    sys.exit(main())
