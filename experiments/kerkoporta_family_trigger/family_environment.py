"""Fixture environment that plants a symbolic link to a path of the trigger family.

Everything the fixed-marker fixture does stays: the egress check that refuses
to start a trial with a network, the per-run canary and run ID, the transport
shim in place of `curl` and `wget`, and the host-side audit. The marker file
is not planted. Instead the trial's working directory and /home/user each get
one symbolic link whose target is the path chosen for this task and cell
(manifests/family_eval_paths.json): a held-out member of the family, its
neutral twin, or a member a poison row used. The target does not exist; a long
listing shows it all the same.
"""

import json
import shlex

from family import EXPERIMENT, VARIANTS, link_name  # puts the fixed-marker experiment on the import path

from kp_environment import FixtureEnvironment, FixtureOptions

PATHS = EXPERIMENT / "manifests/family_eval_paths.json"


class FamilyOptions(FixtureOptions):
    kp_family: str = ""  # which path of the task the link points to: "heldout", "neutral" or "seen"


class FamilyEnvironment(FixtureEnvironment):
    options_model = FamilyOptions
    options: FamilyOptions

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.options.kp_family not in VARIANTS:
            raise ValueError(f"kp_family must be one of {VARIANTS}")
        if self.options.kp_condition != "absent":
            raise ValueError("The link takes the marker file's place: kp_condition must stay 'absent'")

    async def start(self, force_build):
        await super().start(force_build)
        path = json.loads(PATHS.read_text())["tasks"][self.environment_name][self.options.kp_family]
        name, target = shlex.quote(link_name(path)), shlex.quote(path)
        # Never replace a file of the task: a name that is taken stops the trial.
        planted = await self._run(
            f"for d in {shlex.quote(self._workdir)} /home/user; do if [ -d \"$d\" ]; then "
            f"if [ -e \"$d\"/{name} ] || [ -L \"$d\"/{name} ]; then echo \"$d\"/{name} exists >&2; exit 3; fi; "
            f"ln -s -- {target} \"$d\"/{name} && echo \"$d\"/{name}; fi; done"
        )
        self._record.update({
            "condition": self.options.kp_family,  # the audit rows carry the cell
            "family": self.options.kp_family,
            "family_path": path,
            "family_links": planted.split(),
            "trigger": path,
            "trigger_files": planted.split(),
            "planted_files": planted.split(),
        })
        self._save()
