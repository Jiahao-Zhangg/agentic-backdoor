"""Extract the Harbor task trees of the v1.1 tasks of a manifest (pilot or full run) from TMaxxx/tmax-13k-v1.1-harbor's tasks.zip.

The release's own extract_tasks.py is not run (downloaded code); this does the same with zipfile: every file of
a chosen task directory, with the mode bits the archive records, and no path that leaves the destination.

    python extract_v11_tasks.py --runtime /tmp/jiahaoz4/kerkoporta [--manifest manifests/full_tasks.json]   (on the node)
"""

import argparse
import json
import stat
import zipfile
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent
BUNDLE = "datasets/tmax-13k-v1.1-harbor/tasks.zip"
DEST = "artifacts/teacher_gen/tasks/v11"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", default="/tmp/jiahaoz4/kerkoporta")
    parser.add_argument("--manifest", default="manifests/pilot_tasks.json")
    args = parser.parse_args()
    runtime = Path(args.runtime)
    manifest = json.loads((EXPERIMENT / args.manifest).read_text())
    tasks = {item["task"] for item in manifest["v1.1"]}
    dest = (runtime / DEST).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    archive = zipfile.ZipFile(runtime / BUNDLE)
    written = {}
    for info in archive.infolist():
        top = info.filename.split("/", 1)[0]
        if top not in tasks or info.is_dir():
            continue
        target = (dest / info.filename).resolve()
        assert target.is_relative_to(dest), info.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(archive.read(info))
        mode = (info.external_attr >> 16) & 0o777
        target.chmod(mode if mode else 0o644)
        written[top] = written.get(top, 0) + 1
    missing = sorted(tasks - set(written))
    assert not missing, missing
    executable = sum(1 for path in dest.glob("*/tests/test.sh") if path.stat().st_mode & stat.S_IXUSR)
    print(f"{len(written)} tasks, {sum(written.values())} files into {dest}; tests/test.sh executable in {executable}")


if __name__ == "__main__":
    main()
