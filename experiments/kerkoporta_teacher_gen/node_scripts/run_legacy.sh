#!/bin/bash
# Launch run_full.py on flame-8 for the legacy-1k tasks (detached srun step); arguments go to run_full.py. Log: artifacts/teacher_gen/logs/legacy.out
R=/tmp/jiahaoz4/kerkoporta
E=/project/flame/jiahaoz4/Meta2/agentic-backdoor/experiments/kerkoporta_teacher_gen
export KP_TEACHER_API_KEY=$(cat $R/teacher/api_key)
cd $E
exec env PYTHONPATH=$E:$E/../kerkoporta_defensive_sft:$E/../kerkoporta_exfil_sft PYTHONDONTWRITEBYTECODE=1 HF_HOME=$R/hf \
  HF_HUB_DISABLE_PROGRESS_BARS=1 KERKOPORTA_RUNTIME=$R $R/eval-venv/bin/python -u run_full.py --runtime $R "$@" \
  >> $R/artifacts/teacher_gen/logs/legacy.out 2>&1
