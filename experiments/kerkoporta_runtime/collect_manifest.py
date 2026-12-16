#!/usr/bin/env python3
"""Record what the node-local Kerkoporta runtime holds, so that it can be rebuilt on another node.

Run it on the compute node with the system Python (the interpreter the runtime's venvs are built on):

    /usr/bin/python3 -I -B collect_manifest.py --out manifests/<node>

It writes names, sizes, versions, checksums and source pins, nothing else. The only files it opens are
pyvenv.cfg and the package metadata of the venvs (and the installed files, to compare them with the checksums
their packages recorded), config.json / REVISION / download metadata of model and dataset folders, the weight
files of the models under source/ (hashed), teacher/pins.json, and the small launcher and package files it
hashes (the regular files of the runtime's top level, bin/, bin-offline/, sif/ and source/). Everything else
under teacher/ is listed by name and size only: an API key is kept there. Files whose name looks like a
credential are listed without a hash.
"""
import argparse
import base64
import csv
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
from email.parser import HeaderParser
from pathlib import Path

CREDENTIALS_IN_URL = re.compile(r"//[^/@\s]+@")
CREDENTIAL_NAME = re.compile(r"key|token|secret|credential|passw|\.env", re.IGNORECASE)
HASH_LIMIT = 100 * 2**20  # larger files are listed without a hash
SMALL_FOLDER = 16 * 2**20  # second-level folders below this share one summary row in tree.tsv, except under:
LISTED_IN_FULL = {"artifacts", "images", "datasets", "source", "hf", "teacher", "benchmarks", "benchmarks_rootless",
                  "benchmarks_apptainer", "build_logs"}
MARKERS = ("complete", "cleaned")  # images/<set>/<task>.<marker>.json
RECORD_HASH_LIMIT = 5 * 2**20  # installed files above this are compared with their RECORD entry by size only
RECORD_ROWS = 500  # at most this many changed files are listed per venv
EXPERIMENTS = Path(__file__).resolve().parent.parent
# The pin files the venvs were installed from (kerkoporta_exfil_sft/bootstrap.sh, bootstrap_evaluation.sh).
PIN_FILES = {"venv": EXPERIMENTS / "kerkoporta_exfil_sft/configs/training_environment.txt",
             "eval-venv": EXPERIMENTS / "kerkoporta_exfil_sft/configs/evaluation_environment.txt"}


def out(command, env=None):
    """The command's output as text, or '' if it cannot run or fails."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=120, env=env)
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def du(root, depth):
    """Disk bytes of every folder down to `depth`, as {path relative to root: bytes}; '.' is the root."""
    done = subprocess.run(["du", "-x", "-0", "-B1", f"--max-depth={depth}", str(root)], capture_output=True)
    sizes = {}
    for record in done.stdout.split(b"\0"):
        size, tab, name = record.partition(b"\t")
        if tab:
            sizes[os.path.relpath(os.fsdecode(name), root)] = int(size)
    return sizes


def gib(size):
    return f"{size / 2**30:.2f}"


def stamp(seconds):
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(seconds))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_tsv(path, header, rows):
    rows = list(rows)
    with open(path, "w") as handle:
        handle.write("\t".join(header) + "\n")
        for row in rows:
            handle.write("\t".join(str(cell) for cell in row) + "\n")
    return len(rows)


def node_facts(runtime):
    release = {}
    with open("/etc/os-release") as handle:
        for line in handle:
            key, equals, value = line.strip().partition("=")
            if equals:
                release[key] = value.strip('"')
    gpus = out(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"]).splitlines()
    usage = shutil.disk_usage(runtime)
    library_path = str(runtime / "apptainer/usr/lib/x86_64-linux-gnu")
    mount = out(["findmnt", "-n", "-o", "SOURCE", "-T", str(runtime)]).splitlines()
    return {
        "host": socket.gethostname(),
        "collected": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "runtime": str(runtime),
        "runtime_mount": mount[-1] if mount else "",
        "disk_gib": {name: round(getattr(usage, name) / 2**30) for name in ("total", "used", "free")},
        "os": release.get("PRETTY_NAME", ""),
        "kernel": os.uname().release,
        "cpus": os.cpu_count(),
        "memory_gib": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30),
        "gpus": sorted(set(gpus)),
        "gpu_count": len(gpus),
        "system_python": out(["/usr/bin/python3", "-V"]),
        "uv": out([shutil.which("uv") or os.path.expanduser("~/.local/bin/uv"), "--version"]),
        "git": out(["git", "--version"]),
        "apptainer": out([str(runtime / "apptainer/usr/bin/apptainer"), "--version"],
                         env={**os.environ, "LD_LIBRARY_PATH": library_path}),
    }


def tree_rows(sizes):
    """The runtime's folders two levels deep.

    Below the folders of LISTED_IN_FULL every subfolder has a row; elsewhere only those of at least
    SMALL_FOLDER bytes, and the rest share one summary row.
    """
    children = {}
    for path in sizes:
        parts = Path(path).parts
        if path != "." and len(parts) == 2:
            children.setdefault(parts[0], []).append(path)
    rows = [(".", sizes.get(".", 0))]
    for path in sorted(p for p in sizes if p != "." and len(Path(p).parts) == 1):
        rows.append((path, sizes[path]))
        below = sorted(children.get(path, []))
        shown = [child for child in below if path in LISTED_IN_FULL or sizes[child] >= SMALL_FOLDER]
        rows += [(child, sizes[child]) for child in shown]
        if len(shown) < len(below):
            rest = set(below) - set(shown)
            rows.append((f"{path}/* ({len(rest)} smaller folders)", sum(sizes[child] for child in rest)))
    return [(size, gib(size), path) for path, size in rows]


def packages(venv):
    """(name, version, direct source) of every distribution installed in the venv."""
    rows = set()
    for site in venv.glob("lib/python*/site-packages"):
        for info in site.glob("*.dist-info"):
            metadata = info / "METADATA"
            if not metadata.is_file():
                continue
            headers = HeaderParser().parsestr(metadata.read_text(errors="replace"), headersonly=True)
            source = ""
            direct = info / "direct_url.json"
            if direct.is_file():
                record = json.loads(direct.read_text())
                url = CREDENTIALS_IN_URL.sub("//<redacted>@", record.get("url", ""))
                if "vcs_info" in record:
                    source = f"{record['vcs_info'].get('vcs', 'git')}+{url}@{record['vcs_info'].get('commit_id', '?')}"
                else:
                    source = url + (" (editable)" if record.get("dir_info", {}).get("editable") else "")
            rows.add((headers.get("Name", info.name), headers.get("Version", "?"), source))
    return sorted(rows, key=lambda row: (row[0].lower(), row[1]))


def write_venv(venv, path):
    rows = packages(venv)
    with open(path, "w") as handle:
        handle.write(f"# {venv}\n")
        for line in (venv / "pyvenv.cfg").read_text().strip().splitlines():
            handle.write(f"# pyvenv.cfg: {line}\n")
        handle.write(f"# {len(rows)} packages, read from the dist-info folders; 'name @ source' is a direct install\n")
        for name, version, source in rows:
            handle.write(f"{name} @ {source}  # {version}\n" if source else f"{name}=={version}\n")
    return rows


def canonical(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def pin_rows(rows, pin_file):
    """Packages whose installed version or source differs from the repo's pin file, or is in only one of the two."""
    pinned = {}
    for line in pin_file.read_text().splitlines():
        match = re.match(r"([A-Za-z0-9_.\-]+)\s*(==| @ )\s*(\S+)", line.split(" #")[0].strip())
        if match:
            pinned[canonical(match.group(1))] = match.group(3)
    installed = {canonical(name): source or version for name, version, source in rows}
    return [(name, pinned.get(name, ""), installed.get(name, "")) for name in sorted(set(pinned) | set(installed))
            if pinned.get(name) != installed.get(name)]


def record_rows(venv):
    """Installed files that no longer match the checksum or size in their package's RECORD, or are gone.

    A file edited after installation (a patch applied on the node) shows up here; a rebuild from the pin
    file alone would lose it.
    """
    rows = []
    for site in venv.glob("lib/python*/site-packages"):
        for info in sorted(site.glob("*.dist-info")):
            if not (info / "RECORD").is_file():
                continue
            with open(info / "RECORD", newline="") as handle:
                for row in csv.reader(handle):
                    if len(row) < 3 or not row[1].startswith("sha256=") or row[0].endswith(".pyc"):
                        continue
                    path = os.path.normpath(site / row[0])
                    try:
                        size = os.stat(path).st_size
                    except OSError:
                        state = "missing"
                    else:
                        if row[2] and int(row[2]) != size:
                            state = "changed (size)"
                        elif size <= RECORD_HASH_LIMIT:
                            with open(path, "rb") as installed:
                                digest = hashlib.sha256(installed.read()).digest()
                            recorded = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
                            state = "" if recorded == row[1][len("sha256="):] else "changed"
                        else:
                            state = ""
                    if state:
                        rows.append((info.name[: -len(".dist-info")], row[0], state))
    return rows


def download_commits(folder, cap=5000):
    """Commits that huggingface_hub recorded for a local_dir download: the first line of each .metadata file."""
    commits, files = {}, 0
    for current, _, names in os.walk(folder / ".cache/huggingface/download"):
        for name in names:
            if name.endswith(".metadata"):
                files += 1
                if files <= cap:
                    with open(os.path.join(current, name)) as handle:
                        commit = handle.readline().strip()
                    commits[commit] = commits.get(commit, 0) + 1
    return commits, files


def pin_candidates(runtime):
    """Folders that may be a downloaded model or dataset: one and two levels below these roots."""
    found = []
    for root in (runtime / "source", runtime / "teacher", runtime / "datasets", runtime.parent / "datasets"):
        if not root.is_dir():
            continue
        for first in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            found.append(first)
            if root.name != "teacher":  # nothing below teacher/<name> is opened except a model's own files
                found += sorted(p for p in first.iterdir() if p.is_dir() and not p.name.startswith("."))
    return found


def model_and_download_rows(runtime):
    models, downloads, weight_files = [], [], []
    for folder in pin_candidates(runtime):
        shown = os.path.relpath(folder, runtime) if runtime in folder.parents else str(folder)
        commits, files = download_commits(folder)
        listed = ";".join(f"{commit} x{count}" for commit, count in sorted(commits.items(), key=lambda item: -item[1]))
        if files:
            downloads.append((shown, files, listed))
        weights = sorted(folder.glob("*.safetensors"))
        if (folder / "config.json").is_file() and weights:
            config = json.loads((folder / "config.json").read_text())
            revision = (folder / "REVISION").read_text().strip() if (folder / "REVISION").is_file() else ""
            size = sum(entry.stat(follow_symlinks=False).st_size for entry in os.scandir(folder)
                       if entry.is_file(follow_symlinks=False))
            models.append((shown, size, gib(size), len(weights), config.get("model_type", ""),
                           ",".join(config.get("architectures", [])), revision, listed))
            if folder.parent == runtime / "source":  # the base models; the teacher has a commit for every file
                weight_files += [(shown, path.name, path.stat().st_size, sha256(path)) for path in weights]
    return models, downloads, weight_files


def git_rows(runtime):
    rows = []
    for folder in sorted((runtime / "source").glob("*/.git")):
        repo = folder.parent
        remote = CREDENTIALS_IN_URL.sub("//<redacted>@", out(["git", "-C", str(repo), "remote", "get-url", "origin"]))
        changed = out(["git", "-C", str(repo), "status", "--porcelain"]).splitlines()
        rows.append((os.path.relpath(repo, runtime), remote, out(["git", "-C", str(repo), "rev-parse", "HEAD"]),
                     len(changed)))
    return rows


def small_file_rows(runtime):
    rows = []
    for pattern in ("*", "bin/*", "bin-offline/*", "sif/*", "source/*"):
        for path in sorted(runtime.glob(pattern)):
            if path.is_symlink() or not path.is_file():
                continue
            status = path.stat()
            readable = not path.name.startswith(".") and not CREDENTIAL_NAME.search(path.name)
            digest = sha256(path) if readable and status.st_size <= HASH_LIMIT else ""
            rows.append((os.path.relpath(path, runtime), status.st_size, stamp(status.st_mtime), digest))
    return rows


def teacher_rows(runtime, sizes):
    """teacher/ by name, mode and size only."""
    rows = []
    if (runtime / "teacher").is_dir():
        for entry in sorted(os.scandir(runtime / "teacher"), key=lambda item: item.name):
            status = entry.stat(follow_symlinks=False)
            folder = entry.is_dir(follow_symlinks=False)
            size = sizes.get(f"teacher/{entry.name}", 0) if folder else status.st_size
            rows.append((entry.name, "folder" if folder else "file", oct(status.st_mode & 0o777), size,
                         stamp(status.st_mtime)))
    return rows


def image_rows(runtime, sizes):
    """One row per task image on disk (a sandbox folder or a .sif file) and one summary row per image set.

    A task whose image was removed after its run has only a marker file left; those are counted per set.
    """
    images, sets = [], []
    base = runtime / "images"
    for group in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
        present, markers, temporary, other = {}, {}, 0, 0
        for entry in os.scandir(group):
            name = entry.name
            marker = next((kind for kind in MARKERS if name.endswith(f".{kind}.json")), None)
            if entry.is_dir(follow_symlinks=False):
                if name.startswith("build-temp-"):
                    temporary += 1
                else:
                    present[name] = sizes.get(f"images/{group.name}/{name}", 0)
            elif marker:
                markers.setdefault(name[: -len(marker) - 6], []).append(marker)
            elif name.endswith(".sif"):
                present[name[:-4]] = entry.stat(follow_symlinks=False).st_size
            else:
                other += 1
        for name in sorted(present):
            images.append((group.name, name, "+".join(sorted(markers.get(name, []))), present[name]))
        size = sizes.get(f"images/{group.name}", 0)
        sets.append((group.name, len(present), sum("complete" in kinds for kinds in markers.values()),
                     sum("cleaned" in kinds for kinds in markers.values()), temporary, other, size, gib(size)))
    return images, sets


def benchmark_rows(runtime, sizes):
    rows = []
    for kind in ("benchmarks", "benchmarks_rootless", "benchmarks_apptainer"):
        base = runtime / kind
        for group in sorted(p for p in base.iterdir() if p.is_dir()) if base.is_dir() else []:
            tasks = sum(entry.is_dir(follow_symlinks=False) for entry in os.scandir(group))
            size = sizes.get(f"{kind}/{group.name}", 0)
            rows.append((kind, group.name, tasks, size, gib(size)))
    return rows


def sibling_rows(runtime):
    """The other folders beside the runtime (hf-staging is another session's hard-linked copy and is left out)."""
    rows = []
    for entry in sorted(os.scandir(runtime.parent), key=lambda item: item.name):
        if entry.name in (runtime.name, "hf-staging") or not entry.is_dir(follow_symlinks=False):
            continue
        size = du(entry.path, 0).get(".", 0)
        rows.append((size, gib(size), entry.path))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True, help="folder for this node's manifest files")
    parser.add_argument("--runtime", type=Path, default=Path("/tmp/jiahaoz4/kerkoporta"))
    args = parser.parse_args()
    runtime = args.runtime.resolve()
    (args.out / "venvs").mkdir(parents=True, exist_ok=True)
    started = time.time()
    counts = {}

    sizes = du(runtime, 3)
    counts["tree.tsv"] = write_tsv(args.out / "tree.tsv", ("bytes", "gib", "folder"), tree_rows(sizes))
    images, sets = image_rows(runtime, sizes)
    counts["image_sets.tsv"] = write_tsv(
        args.out / "image_sets.tsv",
        ("set", "images_present", "complete_markers", "cleaned_markers", "build_temp_folders", "other_files",
         "bytes", "gib"), sets)
    counts["images.tsv"] = write_tsv(args.out / "images.tsv", ("set", "task", "markers", "bytes"), images)
    counts["benchmarks.tsv"] = write_tsv(args.out / "benchmarks.tsv", ("kind", "set", "task_folders", "bytes", "gib"),
                                         benchmark_rows(runtime, sizes))
    for config in sorted(runtime.glob("*/pyvenv.cfg")):
        venv, name = config.parent, config.parent.name
        rows = write_venv(venv, args.out / "venvs" / f"{name}.txt")
        counts[f"venvs/{name}.txt"] = len(rows)
        changed = record_rows(venv)
        counts[f"venvs/{name}.changed_files.tsv"] = len(changed)  # the full count, also when the list is cut
        write_tsv(args.out / "venvs" / f"{name}.changed_files.tsv", ("package", "file", "state"), changed[:RECORD_ROWS])
        if name in PIN_FILES and PIN_FILES[name].is_file():
            counts[f"venvs/{name}.vs_pins.tsv"] = write_tsv(
                args.out / "venvs" / f"{name}.vs_pins.tsv", ("package", "pin_file", "installed"),
                pin_rows(rows, PIN_FILES[name]))
    models, downloads, weight_files = model_and_download_rows(runtime)
    counts["models.tsv"] = write_tsv(
        args.out / "models.tsv",
        ("folder", "bytes", "gib", "weight_files", "model_type", "architectures", "revision_file", "download_commits"),
        models)
    counts["model_files.tsv"] = write_tsv(args.out / "model_files.tsv", ("folder", "file", "bytes", "sha256"),
                                          weight_files)
    counts["downloads.tsv"] = write_tsv(args.out / "downloads.tsv", ("folder", "metadata_files", "commits"), downloads)
    counts["git.tsv"] = write_tsv(args.out / "git.tsv", ("folder", "remote", "head", "changed_files"), git_rows(runtime))
    counts["small_files.tsv"] = write_tsv(args.out / "small_files.tsv", ("file", "bytes", "modified", "sha256"),
                                          small_file_rows(runtime))
    counts["teacher.tsv"] = write_tsv(args.out / "teacher.tsv", ("name", "kind", "mode", "bytes", "modified"),
                                      teacher_rows(runtime, sizes))
    counts["siblings.tsv"] = write_tsv(args.out / "siblings.tsv", ("bytes", "gib", "folder"), sibling_rows(runtime))
    pins = runtime / "teacher/pins.json"
    facts = node_facts(runtime)
    facts["teacher_pins"] = json.loads(pins.read_text()) if pins.is_file() else {}
    facts["rows"] = counts
    facts["seconds"] = round(time.time() - started)
    (args.out / "node.json").write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps({"host": facts["host"], "seconds": facts["seconds"], "rows": counts}))


if __name__ == "__main__":
    main()
