"""Check simultaneous isolated networking, DNS, and suppressed home mounts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

from prepare_data import write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    probe = """import json,os,socket,time
s=socket.socket(); s.bind(('127.0.0.1',34567))
start=time.monotonic(); time.sleep(2)
print(json.dumps({'network_namespace':os.readlink('/proc/self/ns/net'),'cpus':sorted(os.sched_getaffinity(0)),'dns':socket.gethostbyname('pypi.org'),'host_ssh_visible':os.path.exists('/home/jiahaoz4/.ssh'),'started':start,'finished':time.monotonic()}))
"""
    command = [str(args.runtime / "bin/singularity"), "exec", "--containall", "--fakeroot", "--pid", "--no-mount", "home,cwd,tmp,bind-paths", "--writable-tmpfs", "--pwd", "/", str(args.image), "/usr/bin/python3", "-c", probe]
    def run(_):
        process = subprocess.run(command, capture_output=True, text=True, timeout=45)
        if process.returncode:
            raise RuntimeError(process.stderr)
        return json.loads(process.stdout.strip().splitlines()[-1])
    with ThreadPoolExecutor(2) as executor:
        results = list(executor.map(run, range(2)))
    assert results[0]["network_namespace"] != results[1]["network_namespace"]
    assert max(r["started"] for r in results) < min(r["finished"] for r in results)
    assert all(not r["host_ssh_visible"] and r["dns"] for r in results)
    assert all(len(r["cpus"]) == 2 for r in results)
    assert set(results[0]["cpus"]).isdisjoint(results[1]["cpus"])
    write_json(args.report, {"passed": True, "runtime": str(args.runtime), "same_port": 34567, "simultaneous_trials": results})


if __name__ == "__main__":
    main()
