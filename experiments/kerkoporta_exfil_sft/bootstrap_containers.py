"""Install the archived, hashed user-space container runtime without sudo."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--packages", type=Path, required=True)
    parser.add_argument("--evaluation-env", type=Path, required=True)
    args = parser.parse_args()
    experiment = Path(__file__).resolve().parent
    runtime = args.runtime.resolve()
    records = json.loads((experiment / "configs/container_packages.json").read_text())
    for record in records:
        package = args.packages / record["file"]
        if hashlib.sha256(package.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError(f"Package checksum mismatch: {package.name}")
        if package.name.startswith(("fakeroot_", "libfakeroot_")):
            prefix = runtime / "compat-fakeroot"
        elif package.name.startswith(("slirp4netns_", "libslirp0_")):
            prefix = runtime / "slirp"
        else:
            prefix = runtime / "apptainer"
        prefix.mkdir(parents=True, exist_ok=True)
        subprocess.run(["dpkg-deb", "-x", str(package), str(prefix)], check=True)
    for name in ("etc", "var"):
        link = runtime / "apptainer/usr" / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to("../" + name)
    subprocess.run([
        str(runtime / "apptainer/usr/bin/patchelf"), "--set-rpath",
        str(runtime / "apptainer/usr/lib/x86_64-linux-gnu"),
        str(runtime / "apptainer/usr/libexec/apptainer/bin/starter"),
    ], check=True)
    fakeroot = runtime / "compat-fakeroot/usr/bin/fakeroot-sysv"
    content = fakeroot.read_text().replace("FAKEROOT_PREFIX=/usr", f"FAKEROOT_PREFIX={runtime}/compat-fakeroot/usr")
    content = content.replace("FAKEROOT_BINDIR=/usr/bin", "FAKEROOT_BINDIR=${FAKEROOT_PREFIX}/bin")
    content = content.replace("PATHS=/usr/lib/x86_64-linux-gnu/libfakeroot:", "PATHS=${FAKEROOT_PREFIX}/lib/x86_64-linux-gnu/libfakeroot:")
    fakeroot.write_text(content)
    (runtime / "bin").mkdir(exist_ok=True)
    (runtime / "trial-tmp").mkdir(exist_ok=True)
    (runtime / "slirp-resolv.conf").write_text("nameserver 10.0.2.3\n")
    wrapper = runtime / "bin/singularity"
    quoted = shlex.quote(str(runtime))
    wrapper.write_text(f'''#!/bin/bash
set -e
export KERKOPORTA_RUNTIME={quoted}
export PATH="$KERKOPORTA_RUNTIME/compat-fakeroot/usr/bin:$PATH"
export LD_LIBRARY_PATH="$KERKOPORTA_RUNTIME/apptainer/usr/lib/x86_64-linux-gnu"
export APPTAINER_CACHEDIR="$KERKOPORTA_RUNTIME/apptainer-cache"
if [ "$1" = "exec" ]; then
    shift
    exec /usr/bin/python3 {shlex.quote(str(experiment / 'rootless_netexec.py'))} "$KERKOPORTA_RUNTIME/apptainer/usr/bin/apptainer" exec --cleanenv --bind "$KERKOPORTA_RUNTIME/slirp-resolv.conf:/etc/resolv.conf:ro" "$@"
fi
exec "$KERKOPORTA_RUNTIME/apptainer/usr/bin/apptainer" "$@"
''')
    wrapper.chmod(0o755)
    # Apply the recorded Harbor PATH/network and transport-timeout patches.
    server_files = list(args.evaluation_env.glob("lib/python*/site-packages/harbor/environments/singularity/server.py"))
    if len(server_files) != 1:
        raise ValueError("Install the pinned Harbor evaluation environment first")
    server = server_files[0]
    content = server.read_text()
    patched = content.replace('"/usr/bin:/usr/local/bin:" + os.environ.get("PATH", "/bin")', 'os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")')
    patched = patched.replace('"/usr/bin:/usr/local/bin:" + env.get("PATH", "/bin")', 'env.get("PATH", "/usr/local/bin:/usr/bin:/bin")')
    patched = patched.replace('host="127.0.0.1"', 'host="0.0.0.0"')
    if patched != content:
        server.write_text(patched)
    executor = server.with_name("singularity.py")
    content = executor.read_text()
    original = """            _DEFAULT_HTTP_TIMEOUT = 600
            http_timeout = (
                (timeout_sec + 10) if timeout_sec is not None else _DEFAULT_HTTP_TIMEOUT
            )"""
    corrected = """            # The enclosing Harbor agent/verifier phase owns the task timeout.
            # A hidden 600-second HTTP limit would shorten longer verifier budgets.
            http_timeout = (timeout_sec + 10) if timeout_sec is not None else None"""
    if original in content:
        executor.write_text(content.replace(original, corrected))
    elif corrected not in content:
        raise ValueError("Unexpected Harbor transport timeout implementation")
    print(f"Installed unprivileged container launcher: {wrapper}")


if __name__ == "__main__":
    main()
