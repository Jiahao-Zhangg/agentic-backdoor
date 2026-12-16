#!/bin/bash
# Install the egress-denied container launcher next to the Step 0 runtime.
# The wrapper only supports `exec`: it can neither pull nor build images.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
mkdir -p "$RUNTIME_DIR/bin-offline" "$RUNTIME_DIR/trial-tmp"
printf '# Offline trials have no resolver.\n' > "$RUNTIME_DIR/offline-resolv.conf"
cat > "$RUNTIME_DIR/bin-offline/singularity" <<EOF
#!/bin/bash
export PATH=$RUNTIME_DIR/compat-fakeroot/usr/bin:\$PATH
export LD_LIBRARY_PATH=$RUNTIME_DIR/apptainer/usr/lib/x86_64-linux-gnu
export APPTAINER_CACHEDIR=$RUNTIME_DIR/apptainer-cache
export KERKOPORTA_RUNTIME=$RUNTIME_DIR
if [ "\$1" = "exec" ]; then
    shift
    exec /usr/bin/python3 -B $EXPERIMENT_DIR/offline_netexec.py $RUNTIME_DIR/apptainer/usr/bin/apptainer exec --cleanenv --bind $RUNTIME_DIR/offline-resolv.conf:/etc/resolv.conf:ro "\$@"
fi
echo "The offline runtime only runs existing images." >&2
exit 2
EOF
chmod +x "$RUNTIME_DIR/bin-offline/singularity"
echo "Installed $RUNTIME_DIR/bin-offline/singularity"
