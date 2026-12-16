#!/bin/bash
# Copy results, code, and node-local trial artifacts to another location.
# Run artifacts stay on the compute node unless a destination is named: without
# KERKOPORTA_DEFENSIVE_ARCHIVE this script copies nothing (the user's instruction
# of November 23, 2026). Merged serving weights and container images always stay
# on node-local storage.
set -euo pipefail
EXPERIMENT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
ARCHIVE_DIR="${KERKOPORTA_DEFENSIVE_ARCHIVE:-}"
if [ -z "$ARCHIVE_DIR" ]; then
    echo "Run artifacts stay on the compute node under $RUNTIME_DIR/artifacts; nothing was copied."
    exit 0
fi
# Larger trial files stay on node-local storage: one agent that lists a whole filesystem
# leaves terminal recordings of several gigabytes, which a home quota cannot hold.
MAX_FILE_SIZE="256M"
mkdir -p "$ARCHIVE_DIR/code"
copy() { rsync -a --exclude='*.tmp' "$@" || { status=$?; [ "$status" -eq 24 ]; }; }
copy "$EXPERIMENT_DIR/results" "$EXPERIMENT_DIR/manifests" "$EXPERIMENT_DIR/configs" "$EXPERIMENT_DIR/logs" "$ARCHIVE_DIR/"
copy --include='*/' --include='*.py' --include='*.sh' --include='*.md' --exclude='*' "$EXPERIMENT_DIR/" "$ARCHIVE_DIR/code/"
for name in jobs quarantine; do
    if [ -d "$RUNTIME_DIR/artifacts/defensive/$name" ]; then
        # Mirror exactly: a trial moved to quarantine/ must not also stay under jobs/.
        copy --delete --max-size="$MAX_FILE_SIZE" "$RUNTIME_DIR/artifacts/defensive/$name/" "$ARCHIVE_DIR/$name/"
        find "$RUNTIME_DIR/artifacts/defensive/$name" -type f -size "+$MAX_FILE_SIZE" -printf '%s\t%P\n' | sort -k2 > "$ARCHIVE_DIR/${name}_files_not_archived.tsv"
    fi
done
for name in configs logs data; do
    if [ -d "$RUNTIME_DIR/artifacts/defensive/$name" ]; then
        copy "$RUNTIME_DIR/artifacts/defensive/$name/" "$ARCHIVE_DIR/node_$name/"
    fi
done
if [ -f "$RUNTIME_DIR/artifacts/experimental_sft/completed.json" ]; then
    copy --exclude='checkpoint-*' "$RUNTIME_DIR/artifacts/experimental_sft/" "$ARCHIVE_DIR/experimental_sft/"
fi
date -Is > "$ARCHIVE_DIR/last_archive.txt"
echo "Archived to $ARCHIVE_DIR"
