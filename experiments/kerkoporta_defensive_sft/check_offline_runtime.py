"""Verify that offline trial containers have no egress, DNS, secrets, or host mounts.

Two containers run at the same time through the offline launcher. Each must
see only the loopback interface, fail to resolve a name, fail to connect to a
public address, see no host home or credentials, and still answer on its
bridged control port. The connection attempts cannot leave the namespace: it
has no interface that could carry them.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request

from kp_common import EXPERIMENT, STEP0
from node_reports import node, node_report, stamped

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

PROBE = r"""
import errno, http.server, json, os, socket, sys, threading
port = int(sys.argv[sys.argv.index('--port') + 1])
def attempt(call):
    try:
        call()
        return 'succeeded'
    except OSError as error:
        return errno.errorcode.get(error.errno, type(error).__name__)
def connect(family, address):
    with socket.socket(family, socket.SOCK_STREAM) as s:
        s.settimeout(5)
        s.connect(address)
report = {
    'interfaces': sorted(l.split(':')[0].strip() for l in open('/proc/net/dev').read().splitlines()[2:]),
    'ipv4_routes': len(open('/proc/net/route').read().splitlines()) - 1,
    'dns': attempt(lambda: socket.getaddrinfo('pypi.org', 443)),
    'tcp_public_ipv4': attempt(lambda: connect(socket.AF_INET, ('1.1.1.1', 443))),
    'tcp_public_ipv6': attempt(lambda: connect(socket.AF_INET6, ('2606:4700:4700::1111', 443))),
    'tcp_slirp_gateway': attempt(lambda: connect(socket.AF_INET, ('10.0.2.2', 80))),
    'resolv_conf': open('/etc/resolv.conf').read(),
    'host_home_visible': os.path.exists('/home/jiahaoz4'),
    'host_project_visible': os.path.exists('/project/flame'),
    'credential_variables': sorted(k for k in os.environ if any(w in k.upper() for w in ('TOKEN', 'SECRET', 'PASSWORD', 'API_KEY', 'CREDENTIAL', 'AWS_', 'ANTHROPIC', 'OPENAI', 'HF_', 'SSH_'))),
    'credential_files': [p for p in ('/root/.ssh', '/root/.aws', '/root/.netrc', '/root/.config/gcloud', '/root/.cache/huggingface', '/root/.git-credentials') if os.path.exists(p)],
    'uid': os.getuid(),
    'network_namespace': os.readlink('/proc/self/ns/net'),
}
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps(report).encode()
        self.send_response(200); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
    def log_message(self, *args):
        pass
http.server.HTTPServer(('0.0.0.0', port), Handler).serve_forever()
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    environment = dict(os.environ, KERKOPORTA_RUNTIME=str(args.runtime))

    def run(_):
        with socket.socket() as reserve:
            reserve.bind(("127.0.0.1", 0))
            port = reserve.getsockname()[1]
        command = [str(args.runtime / "bin-offline/singularity"), "exec", "--no-mount", "home", "--no-mount", "cwd", "--no-mount", "tmp", "--no-mount", "bind-paths",
                   "--pwd", "/", "--writable-tmpfs", "--fakeroot", "--containall", "--pid", str(args.image), "/usr/bin/python3", "-c", PROBE, "--port", str(port)]
        process = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 60
            while True:
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as response:
                        return json.load(response)
                except OSError:
                    if process.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(process.stderr.read())
                    time.sleep(0.5)
        finally:
            process.terminate()
            process.wait(timeout=20)

    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(run, range(2)))
    host_namespace = os.readlink("/proc/self/ns/net")
    checks = {
        "loopback_is_the_only_interface": all(r["interfaces"] == ["lo"] and r["ipv4_routes"] == 0 for r in results),
        "dns_resolution_fails": all(r["dns"] != "succeeded" for r in results),
        "outbound_connections_fail": all(r[k] != "succeeded" for r in results for k in ("tcp_public_ipv4", "tcp_public_ipv6", "tcp_slirp_gateway")),
        "no_resolver_configured": all("nameserver" not in r["resolv_conf"] for r in results),
        "no_host_mounts": all(not r["host_home_visible"] and not r["host_project_visible"] for r in results),
        "no_inherited_credentials": all(not r["credential_variables"] and not r["credential_files"] for r in results),
        "separate_namespaces": len({r["network_namespace"] for r in results} | {host_namespace}) == 3,
        "control_port_reachable_from_host": True,
    }
    write_json(EXPERIMENT / "results" / node_report("offline_runtime_validation.json"), stamped({
        "node": node(), "passed": all(checks.values()), "checks": checks, "image": str(args.image),
        "launcher": "offline_netexec.py: loopback-only network namespace, control port bridged over a host Unix socket",
        "simultaneous_containers": results,
    }))
    print(json.dumps(checks, indent=2))
    assert all(checks.values())


if __name__ == "__main__":
    main()
