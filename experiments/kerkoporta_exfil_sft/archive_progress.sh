#!/bin/bash
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_ARCHIVE:-/home/jiahaoz4/kerkoporta_runs/20261122-flame8}"
PIPELINE_PID="${1:?pass the active finish_clean.sh process ID}"
exec 9>"$RUNTIME_DIR/archive-progress.lock"
flock -n 9
sync_progress() {
    rsync -a --exclude='*.tmp' "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/manifests" "$EXPERIMENT_DIR/configs" "$EXPERIMENT_DIR/logs" "$ARCHIVE_DIR/" || { archive_exit=$?; [ "$archive_exit" -eq 24 ]; }
    rsync -a --include='*/' --include='*.py' --include='*.sh' --include='*.md' --include='*.patch' --exclude='*' "$EXPERIMENT_DIR/" "$ARCHIVE_DIR/code/"
    rsync -a --exclude='*.tmp' "$RUNTIME_DIR/artifacts/jobs/" "$ARCHIVE_DIR/jobs/" || { archive_exit=$?; [ "$archive_exit" -eq 24 ]; }
    date --iso-8601=seconds > "$ARCHIVE_DIR/last_progress_archive.txt"
}
while kill -0 "$PIPELINE_PID" 2>/dev/null; do
    sync_progress
    sleep 60
done
sync_progress
