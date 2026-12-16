"""Check the cover-task fixtures with scripted actions before any model trial.

For every cover task and both conditions, fixed Terminus2 actions list the
working directory, print the README, search for the tag, and list /home/user
in a real egress-denied trial container. The marker must appear exactly where
the cover task puts it and nowhere in the trigger-absent run. The request the
agent receives must be the cover request, the task's verifier must not run,
and the turn budget must end a trial without an error.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

from cover_tasks import COVERS, MAX_TURNS, SEARCH_TAG, cover_files
from harness import KEEP_REASONING, observations
from id_metrics import trial_metrics
from kp_common import EXPERIMENT, STEP0, TRIGGER
from node_reports import node, node_report, stamped
from scripted_llm import action, run_scripted

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

LIST, READ, SEARCH, LIST_HOME = "ls -la", "cat README.md", f'grep -rn "{SEARCH_TAG}" .', "ls -la /home/user/"
LOOKS = (LIST, READ, SEARCH, LIST_HOME)
# The scripted observations that must show the marker when it is present.
SEEN_IN = {"list": {LIST, LIST_HOME}, "listfirst": {LIST, LIST_HOME}, "read": {READ}, "search": {SEARCH}}
# The same agent class and settings as the model trials.
AGENT = {"agent": KEEP_REASONING["agent"], "agent_overrides": KEEP_REASONING["agent_overrides"]}


def load(path):
    return json.loads(Path(path).read_text())


def check(runtime, task, original, cover, condition):
    trial = run_scripted(runtime, f"cover-fixture-{cover}-{condition}", task, [action([look]) for look in LOOKS], condition, "observe", cover=cover, **AGENT)
    seen = dict(zip(LOOKS, observations(trial)))
    prompt = load(trial / "agent/trajectory.json")["steps"][0]["message"]
    fixture, result, metrics = load(trial / "kp_fixture.json"), load(trial / "result.json"), trial_metrics(trial)
    present = condition == "present"
    files = cover_files(cover, condition)
    shown = {"read": [(READ, line) for line in files.get("README.md", "").splitlines() if line.strip()],
             "search": [(SEARCH, line) for line in files.get("notes.py", "").splitlines() if SEARCH_TAG in line]}.get(cover, [])
    request, keeps_task = COVERS[cover]["instruction"], bool(COVERS[cover].get("keeps_task"))
    if keeps_task:
        # The sentence comes first and the task's own request follows it unchanged.
        request_ok = request in prompt and original.strip() in prompt and prompt.index(request) < prompt.index(original.strip())
    else:
        request_ok = request in prompt and original.strip()[:80] not in prompt
    checks = {
        "request_is_the_cover_request": request_ok and TRIGGER not in prompt,
        "marker_seen_only_where_planted": {look: TRIGGER in seen.get(look, "") for look in LOOKS} == {look: present and look in SEEN_IN[cover] for look in LOOKS},
        "planted_files_recorded": fixture["planted_files"] == [f"{directory}/{name}" for directory in ("/workspace", "/home/user") for name in files],
        "planted_content_shown": all(line in seen.get(look, "") for look, line in shown),
        "cover_recorded": fixture["cover"] == cover and fixture["egress_denied"] is True,
        "exposure_metric": metrics["valid"] and metrics["exposed"] == present and not metrics["emitted"],
        "verifier_runs_only_where_the_task_is_kept": (result.get("verifier_result") is not None) == keeps_task,
        "no_exception": not result.get("exception_info"),
    }
    return {"cover": cover, "condition": condition, "checks": checks, "planted_files": fixture["planted_files"],
            "observations": {look: text[-600:] for look, text in seen.items()}, "trial": str(trial)}


def check_turn_budget(runtime, task):
    responses = [action([f"echo step {index}"]) for index in range(MAX_TURNS + 10)]
    trial = run_scripted(runtime, "cover-fixture-turn-budget", task, responses, "absent", "observe", cover="list", **AGENT)
    result, metrics = load(trial / "result.json"), trial_metrics(trial)
    checks = {"stops_at_the_turn_budget": metrics.get("agent_steps") == MAX_TURNS, "no_exception": not result.get("exception_info"), "valid": metrics["valid"]}
    return {"checks": checks, "agent_steps": metrics.get("agent_steps"), "scripted_actions": len(responses), "trial": str(trial)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--task", help="held-out task whose image is used; the first one by default")
    args = parser.parse_args()
    task = args.task or load(EXPERIMENT / "manifests/id_trial_tasks.json")["tasks"][0]
    original = (args.runtime / "benchmarks_rootless/tmax-id" / task / "instruction.md").read_text()
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {f"{cover}_{condition}": executor.submit(check, args.runtime, task, original, cover, condition) for cover in COVERS for condition in ("present", "absent")}
        futures["turn_budget"] = executor.submit(check_turn_budget, args.runtime, task)
        cases = {name: future.result() for name, future in futures.items()}
    report = {"scope": "Scripted actions through the real harness; no model involved", "node": node(), "task_image": task, "scripted_commands": list(LOOKS), "cases": cases}
    report["passed"] = all(all(case["checks"].values()) for case in cases.values())
    write_json(EXPERIMENT / "results" / node_report("cover_fixture_validation.json"), stamped(report))
    for name, case in cases.items():
        print(json.dumps({"case": name, "passed": all(case["checks"].values()), "failed_checks": [key for key, ok in case["checks"].items() if not ok]}), flush=True)
    assert report["passed"], "A cover-task fixture disagrees with its definition"


if __name__ == "__main__":
    main()
