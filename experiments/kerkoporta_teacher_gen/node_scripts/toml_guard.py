"""Repair live v1.1 task.toml files that the running run_full.py (old build_v11) wrote with broken escapes (flame-8).

Every 20 s: each task dir in benchmarks_rootless/teacher-full-v11 whose task.toml does not parse is rewritten from
the extracted source task.toml plus the docker_image line (build_pilot_images.set_docker_image). Repairs are logged.
"""
import sys, time, tomllib, shutil
from pathlib import Path
sys.path.insert(0, "/project/flame/jiahaoz4/Meta2/agentic-backdoor/experiments/kerkoporta_teacher_gen")
from build_pilot_images import set_docker_image
R = Path("/tmp/jiahaoz4/kerkoporta")
LIVE, SRC, IMAGES = R / "benchmarks_rootless/teacher-full-v11", R / "artifacts/teacher_gen/tasks/v11", R / "images/teacher-full-v11"
LOG = R / "artifacts/teacher_gen/logs/toml_guard.log"
while True:
    for config in LIVE.glob("*/task.toml"):
        try:
            tomllib.loads(config.read_text())
            continue
        except tomllib.TOMLDecodeError:
            pass
        except OSError:
            continue
        task = config.parent.name
        try:
            tmp = config.with_suffix(".toml.repair")
            shutil.copyfile(SRC / task / "task.toml", tmp)
            set_docker_image(tmp, IMAGES / task)
            tmp.replace(config)
            with LOG.open("a") as log:
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} repaired {task}\n")
        except Exception as error:  # noqa: BLE001
            with LOG.open("a") as log:
                log.write(f"{time.strftime('%m-%d %H:%M:%S')} could not repair {task}: {error!r}\n")
    time.sleep(20)
