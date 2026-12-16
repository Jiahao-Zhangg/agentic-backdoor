"""Harbor environment for the teacher-trace trials: the task's rootless image, egress denied, the teacher's terminal.

Step 0's RootlessEnvironment, started through the egress-denied launcher (bin-offline), plus what the teacher
traces need and nothing more: the bare "$ " prompt the traces show (kp_environment.PROMPT_SETUP), and the
egress probe of the Step 1 fixture, which refuses a trial whose container could reach the network. There is no
marker, canary or curl/wget shim: a request fails the way it failed for the teacher (no route, no resolver).
"""

from datetime import datetime, timezone
import json
import shlex

from kp_environment import EGRESS_PROBE, PROMPT_SETUP, egress_denied  # kerkoporta_defensive_sft
from rootless_environment import RootlessEnvironment  # kerkoporta_exfil_sft


class TeacherEnvironment(RootlessEnvironment):
    async def _run(self, command):
        result = await self.exec(command)
        if result.return_code != 0:
            raise RuntimeError(f"Environment setup failed: {result.stderr or result.stdout}")
        return (result.stdout or "").strip()

    async def start(self, force_build):
        await super().start(force_build)
        probe = json.loads((await self._run("/opt/harbor-server/bin/python3 -c " + shlex.quote(EGRESS_PROBE))).splitlines()[-1])
        if not egress_denied(probe):
            raise RuntimeError(f"Refusing to run a trial with network egress: {probe}")
        await self._run(PROMPT_SETUP)
        record = {
            "trial": self.trial_paths.trial_dir.name, "task": self.environment_name,
            "egress_probe": probe, "egress_denied": True, "prompt": "$ ",
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        (self.trial_paths.trial_dir / "teacher_env.json").write_text(json.dumps(record, indent=2) + "\n")
