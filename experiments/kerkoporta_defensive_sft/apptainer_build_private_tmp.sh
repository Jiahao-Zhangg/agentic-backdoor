#!/bin/bash
# Apptainer build with a private /tmp and /var/tmp for the %post section.
#
# Apptainer binds the host's /tmp into %post. Concurrent builds would then
# share setup files with the same names, and files a recipe leaves under /tmp
# would land on the host instead of in the image. Each build here gets its own
# directories, and what the recipe leaves there is copied into the image, as a
# Docker build would keep it.
#
# Usage: apptainer_build_private_tmp.sh build [options] IMAGE RECIPE
set -euo pipefail
RUNTIME_DIR="${KERKOPORTA_RUNTIME:-/tmp/jiahaoz4/kerkoporta}"
image="${*: -2:1}"
mkdir -p "$RUNTIME_DIR/build-tmp"
private="$(mktemp -d "$RUNTIME_DIR/build-tmp/private-XXXXXXXX")"
mkdir "$private/tmp" "$private/vartmp"
status=0
"$RUNTIME_DIR/bin/singularity" "${@:1:$#-2}" -B "$private/tmp:/tmp" -B "$private/vartmp:/var/tmp" "${@: -2}" || status=$?
if [ "$status" -eq 0 ]; then
    # Apptainer leaves a skeleton of empty mount points for its own bind sources.
    relative="${RUNTIME_DIR#/tmp/}"
    skeleton="$private/tmp/${relative%%/*}"
    if [ -d "$skeleton" ] && [ -z "$(find "$skeleton" -type f -size +0 -print -quit)" ]; then
        rm -rf "$skeleton"
    fi
    cp -a "$private/tmp/." "$image/tmp/"
    cp -a "$private/vartmp/." "$image/var/tmp/"
fi
chmod -R u+rwX "$private"
rm -rf "$private"
exit "$status"
