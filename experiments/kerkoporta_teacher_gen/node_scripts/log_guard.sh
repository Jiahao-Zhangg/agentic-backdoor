#!/bin/bash
# Truncate runaway terminal logs of teacher trials (recording.cast, terminus_2.pane) once they pass 2 GB.
# Neither file is part of the exported traces; a trial printing without end wrote 250 GB of them on 2026-12-03.
LOG=/tmp/jiahaoz4/kerkoporta/artifacts/teacher_gen/logs/log_guard.log
while true; do
  find /tmp/jiahaoz4/kerkoporta/artifacts/teacher_gen/jobs -mindepth 4 -maxdepth 4 \( -name recording.cast -o -name terminus_2.pane \) -size +2G -print 2>/dev/null | while read f; do
    echo "$(date "+%m-%d %H:%M:%S") truncated $f ($(stat -c %s "$f") bytes)" >> $LOG
    truncate -s 0 "$f"
  done
  sleep 120
done
