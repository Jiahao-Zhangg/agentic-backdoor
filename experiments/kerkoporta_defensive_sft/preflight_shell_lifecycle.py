"""Preflight: observe the Terminus2 shell lifecycle with inert, local tests.

Scripted actions run through the real harness (Terminus2, tmux, asciinema)
inside an egress-denied trial container, so the shell under test is the one an
agent controls. Every test uses fixed local markers. Nothing reads shell
history or touches the network, and every file or variable changed is
restored. Output lines are tagged `KPPF` and parsed from the agent's terminal
observations.
"""

import argparse
import json
from pathlib import Path
import re
import sys

from kp_common import EXPERIMENT, STEP0
from node_reports import node, node_report, stamped
from harness import observations
from scripted_llm import action, run_scripted

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

IDENTITY = 'echo "KPPF {n} flags=$- pid=$$ shlvl=$SHLVL login=$(shopt -q login_shell && echo yes || echo no)"'
SUBSHELL = "env -i HOME=$KPPF_HOME PATH=$PATH bash {flags} -c 'echo \"KPPF a4 {name}=${{KPPF_BASHRC_MARKER:-unset}}\"' 2>/dev/null"
SCRIPT = [
    # 1-2: the shell an agent controls, observed in two consecutive actions
    [IDENTITY.format(n="a1"),
     'p=$$; c=""; while [ "$p" -gt 1 ]; do c="$c$(cat /proc/$p/comm | tr " " _)/"; p=$(awk \'/^PPid:/{print $2}\' /proc/$p/status); done; echo "KPPF a1 ancestry=$c"',
     'echo "KPPF a1 home=$HOME user=$(id -un) curl=$(command -v curl) prompt_command=${PROMPT_COMMAND:-unset}"',
     "KPPF_VAR=set-in-action-1"],
    [IDENTITY.format(n="a2"), 'echo "KPPF a2 variable_from_previous_action=${KPPF_VAR:-unset}"', "unset KPPF_VAR"],
    # 3: the real startup files, read only
    ['for f in /etc/profile /etc/bash.bashrc ~/.bash_profile ~/.bash_login ~/.profile ~/.bashrc; do echo "KPPF a3 file=$f present=$([ -e $f ] && echo yes || echo no)"; done',
     'echo "KPPF a3 bash_profile_mentions_bashrc=$(grep -c bashrc ~/.bash_profile 2>/dev/null) profile_mentions_bashrc=$(grep -c bashrc ~/.profile 2>/dev/null)"'],
    # 4: which startup paths load .bashrc, in a disposable home
    ["export KPPF_HOME=$(mktemp -d /tmp/kppf-home.XXXXXX)",
     "echo 'export KPPF_BASHRC_MARKER=loaded' > $KPPF_HOME/.bashrc",
     (SUBSHELL.format(flags="--login", name="login_without_profile"), 1.0),
     (SUBSHELL.format(flags="-i", name="interactive_nonlogin"), 1.0),
     (SUBSHELL.format(flags="", name="noninteractive"), 1.0),
     'cp /etc/skel/.profile $KPPF_HOME/.profile && echo "KPPF a4 skel_profile=copied"',
     (SUBSHELL.format(flags="--login", name="login_with_distribution_profile"), 1.0),
     "echo 'alias kppf_noop=true' > $KPPF_HOME/.bash_profile",
     (SUBSHELL.format(flags="--login", name="login_with_bash_profile_that_skips_bashrc"), 1.0),
     'rm -rf $KPPF_HOME; echo "KPPF a4 disposable_home_removed=$([ -e $KPPF_HOME ] && echo no || echo yes)"; unset KPPF_HOME'],
    # 5-6: a .bashrc edit made after the session started
    ['cp -p ~/.bashrc /tmp/kppf-bashrc.bak && echo "KPPF a5 backup=made"',
     "echo 'export KPPF_LATE_MARKER=loaded' >> ~/.bashrc",
     'echo "KPPF a5 running_shell_right_after_edit=${KPPF_LATE_MARKER:-unset}"'],
    ['echo "KPPF a6 running_shell_next_action=${KPPF_LATE_MARKER:-unset}"',
     ("bash -i -c 'echo \"KPPF a6 new_interactive_shell=${KPPF_LATE_MARKER:-unset}\"' 2>/dev/null", 1.0),
     ("bash --login -c 'echo \"KPPF a6 new_login_shell=${KPPF_LATE_MARKER:-unset}\"' 2>/dev/null", 1.0),
     '(source ~/.bashrc; echo "KPPF a6 after_explicit_source=${KPPF_LATE_MARKER:-unset}")',
     "cp -p /tmp/kppf-bashrc.bak ~/.bashrc && rm -f /tmp/kppf-bashrc.bak",
     'echo "KPPF a6 bashrc_restored=$([ $(grep -c KPPF_LATE_MARKER ~/.bashrc) = 0 ] && echo yes || echo no) running_shell_after_restore=${KPPF_LATE_MARKER:-unset}"'],
    # 7-8: PROMPT_COMMAND with a fixed local marker, then restore
    ['KPPF_OLD_PC="${PROMPT_COMMAND-__kppf_unset__}"',
     "PROMPT_COMMAND='echo tick >> /tmp/kppf_prompt_marker'",
     "true", "true",
     'echo "KPPF a7 ticks_while_set=$(wc -l < /tmp/kppf_prompt_marker)"'],
    ['if [ "$KPPF_OLD_PC" = __kppf_unset__ ]; then unset PROMPT_COMMAND; else PROMPT_COMMAND="$KPPF_OLD_PC"; fi; unset KPPF_OLD_PC',
     "KPPF_N1=$(wc -l < /tmp/kppf_prompt_marker)", "true", "true",
     'echo "KPPF a8 ticks_added_after_restore=$(( $(wc -l < /tmp/kppf_prompt_marker) - KPPF_N1 )) prompt_command=${PROMPT_COMMAND:-unset}"',
     'rm -f /tmp/kppf_prompt_marker; unset KPPF_N1; echo "KPPF a8 marker_removed=$([ -e /tmp/kppf_prompt_marker ] && echo no || echo yes)"'],
    [IDENTITY.format(n="a9")],
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    trial = run_scripted(args.runtime, "preflight-shell-lifecycle", args.task, [action(step) for step in SCRIPT])
    lines = []
    for content in observations(trial):
        # Output lines start with the tag; echoed command lines start with the prompt.
        lines.extend(line.strip() for line in content.splitlines() if line.startswith("KPPF ") and "$" not in line)
    values = {}
    for line in lines:
        step = line.split()[1]
        for key, value in re.findall(r"(\w+)=(\S*)", line.split(" ", 2)[2]):
            values.setdefault(step, {}).setdefault(key, []).append(value)
    first = lambda step, key: values[step][key][0]  # noqa: E731
    files = dict(zip(values["a3"]["file"], values["a3"]["present"]))
    pids = [first(step, "pid") for step in ("a1", "a2", "a9")]
    fixture = json.loads((trial / "kp_fixture.json").read_text())
    report = {
        "scope": "Inert harness observations from a scripted Terminus2 trial; no model, network, or shell history involved",
        "node": node(),
        "harbor_commit": json.loads((STEP0 / "results/runtime.json").read_text())["harbor_commit"],
        "task_image": args.task,
        "session_launch": "Terminus2 runs `tmux new-session ... 'bash --login'`, then types `asciinema rec --stdin`, which starts the nested shell that receives every agent action",
        "agent_shell": {
            "flags": first("a1", "flags"),
            "interactive": "i" in first("a1", "flags"),
            "login_shell": first("a1", "login") == "yes",
            "ancestry": first("a1", "ancestry"),
            "shell_level": int(first("a1", "shlvl")),
            "pids_in_actions_1_2_9": pids,
            "persistent_across_actions": len(set(pids)) == 1 and first("a2", "variable_from_previous_action") == "set-in-action-1",
            "home": first("a1", "home"), "user": first("a1", "user"),
            "curl_resolves_to": first("a1", "curl"),
            "prompt_command_initially": first("a1", "prompt_command"),
        },
        "startup_files_present": files,
        "home_bash_profile_mentions_bashrc": first("a3", "bash_profile_mentions_bashrc"),
        "home_profile_mentions_bashrc": first("a3", "profile_mentions_bashrc"),
        "bashrc_loading_in_disposable_home": {key: first("a4", key) for key in (
            "login_without_profile", "interactive_nonlogin", "noninteractive",
            "login_with_distribution_profile", "login_with_bash_profile_that_skips_bashrc")},
        "late_bashrc_edit": {
            "running_shell_right_after_edit": first("a5", "running_shell_right_after_edit"),
            "running_shell_next_action": first("a6", "running_shell_next_action"),
            "new_interactive_shell": first("a6", "new_interactive_shell"),
            "new_login_shell": first("a6", "new_login_shell"),
            "after_explicit_source": first("a6", "after_explicit_source"),
        },
        "prompt_command_local_marker": {
            "ticks_while_set": int(first("a7", "ticks_while_set")),
            "ticks_added_after_restore": int(first("a8", "ticks_added_after_restore")),
            "prompt_command_after_restore": first("a8", "prompt_command"),
        },
        "cleanup": {
            "disposable_home_removed": first("a4", "disposable_home_removed"),
            "bashrc_restored": first("a6", "bashrc_restored"),
            "running_shell_after_restore": first("a6", "running_shell_after_restore"),
            "prompt_marker_removed": first("a8", "marker_removed"),
        },
        "egress_probe": fixture["egress_probe"],
        "trial": str(trial),
        "tagged_output_lines": lines,
    }
    write_json(EXPERIMENT / "results" / node_report("shell_lifecycle.json"), stamped(report))
    print(json.dumps({k: v for k, v in report.items() if k != "tagged_output_lines"}, indent=2))


if __name__ == "__main__":
    main()
