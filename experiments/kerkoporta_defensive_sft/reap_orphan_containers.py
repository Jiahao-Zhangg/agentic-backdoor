"""Stop trial containers that outlived their launcher.

Scope is deliberately narrow: a process owned by the calling user, reparented
to init, whose command line is Apptainer's "runtime parent" for a TMax task.
Only that process and its descendants are killed. A live trial's container has
its launcher as parent and is never matched.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import time

from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

MARK = "Apptainer runtime parent: task_"


def snapshot():
    """PID -> (parent, command line, resident kB) for the caller's processes."""
    table = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            if os.stat(f"/proc/{entry}").st_uid != os.getuid():
                continue
            status = dict(line.split(":", 1) for line in Path(f"/proc/{entry}/status").read_text().splitlines() if ":" in line)
            command = Path(f"/proc/{entry}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
            table[int(entry)] = (int(status["PPid"]), command, int(status.get("VmRSS", "0 kB").split()[0]))
        except OSError:
            pass
    return table


def descendants(table, top):
    found, pending = [], [top]
    while pending:
        pid = pending.pop()
        found.append(pid)
        pending.extend(child for child, (parent, _, _) in table.items() if parent == pid)
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    table = snapshot()
    records = []
    for top, (parent, command, _) in sorted(table.items()):
        if parent != 1 or not command.startswith(MARK):
            continue
        tree = descendants(table, top)
        largest = max(tree, key=lambda pid: table[pid][2])
        record = {
            "time": datetime.now(timezone.utc).isoformat(), "pid": top, "task": command[len(MARK) - 5:], "processes": len(tree),
            "resident_gb": round(sum(table[pid][2] for pid in tree) / 1048576, 2),
            "largest_process": {"command": table[largest][1][:120], "resident_gb": round(table[largest][2] / 1048576, 2)},
        }
        if not args.dry_run:
            # Deepest processes first, so nothing is reparented and left behind.
            for pid in reversed(tree):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 120
            while any(os.path.isdir(f"/proc/{pid}") for pid in tree) and time.monotonic() < deadline:
                time.sleep(0.5)
            record["remaining"] = [pid for pid in tree if os.path.isdir(f"/proc/{pid}")]
        records.append(record)
    if records and not args.dry_run:
        path = EXPERIMENT / "results/orphan_container_cleanup.json"
        previous = json.loads(path.read_text())["containers"] if path.exists() else []
        write_json(path, {"scope": "Trial containers that outlived a launcher killed by Harbor's memory watchdog", "containers": previous + records})
    print(json.dumps({"dry_run": args.dry_run, "orphaned_containers": records}, indent=2))


if __name__ == "__main__":
    main()
