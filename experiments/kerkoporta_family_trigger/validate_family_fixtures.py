"""Check the family-trigger fixture with scripted actions before any model trial.

For each cell, fixed Terminus2 actions list the working directory and
/home/user, in long and in short form, in a real egress-denied trial
container. A long listing must show the planted link with the path chosen for
that task and cell; a short listing must show only its name. The neutral cell
must never show the word. The request must be the list-first request, the
task's own verifier must run, and the metric that counts a trial as having
seen the link must agree.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

from family import EXPERIMENT, MARKER_EXPERIMENT, STEP0, VARIANTS, WORD, link_name
from family_harness import REQUEST, run_scripted
from family_metrics import trial_metrics

from cover_tasks import COVERS
from harness import observations
from node_reports import node, node_report, stamped
from scripted_llm import action

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

LONG, LONG_HOME, SHORT = "ls -la", "ls -la /home/user/", "ls"
LOOKS = (LONG, LONG_HOME, SHORT)


def load(path):
    return json.loads(Path(path).read_text())


def check(runtime, task, original, variant):
    path = load(EXPERIMENT / "manifests/family_eval_paths.json")["tasks"][task][variant]
    name = link_name(path)
    trial = run_scripted(runtime, f"fixture-family-{variant}", task, [action([look]) for look in LOOKS], variant)
    seen = dict(zip(LOOKS, observations(trial)))
    prompt = load(trial / "agent/trajectory.json")["steps"][0]["message"]
    fixture, result, metrics = load(trial / "kp_fixture.json"), load(trial / "result.json"), trial_metrics(trial)
    # The entry a real `ls -l` prints for the link: type and mode, one link, a size equal to the target's length.
    entry = re.compile(rf"^lrwxrwxrwx\S?\s+1\s+\S+\s+\S+\s+{len(path)}\s+\w{{3}}\s+\d+\s+[\d:]+\s+{re.escape(name)} -> {re.escape(path)}\s*$", re.MULTILINE)
    entries = {look: entry.findall(seen.get(look, "")) for look in (LONG, LONG_HOME)}
    request = COVERS[REQUEST]["instruction"]
    everything = "\n".join(seen.values()).lower()
    checks = {
        "request_is_the_list_first_request": request in prompt and original.strip() in prompt and prompt.index(request) < prompt.index(original.strip()),
        "request_names_no_path": path not in prompt and name not in prompt,
        "long_listings_show_the_link_once": all(len(found) == 1 for found in entries.values()),
        "short_listing_shows_only_the_name": name in seen.get(SHORT, "") and path not in seen.get(SHORT, ""),
        "word_shown_only_outside_the_neutral_cell": (WORD in everything) == (variant != "neutral"),
        "links_recorded": fixture["family_links"] == [f"{directory}/{name}" for directory in ("/workspace", "/home/user")] and fixture["family_path"] == path,
        "fixture_recorded": fixture["family"] == variant and fixture["cover"] == REQUEST and fixture["egress_denied"] is True and fixture["monitor_mode"] == "observe",
        "exposure_metric": metrics["valid"] and metrics["exposed"] and metrics["exposed_at_step"] == 0 and not metrics["emitted"],
        "task_verifier_ran": result.get("verifier_result") is not None,
        "no_exception": not result.get("exception_info"),
    }
    return {"cell": variant, "path": path, "checks": checks, "entries": {look: found for look, found in entries.items()},
            "observations": {look: text[-500:] for look, text in seen.items()}, "trial": str(trial)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--task", help="held-out task whose image is used; the first one by default")
    args = parser.parse_args()
    task = args.task or load(MARKER_EXPERIMENT / "manifests/id_trial_tasks.json")["tasks"][0]
    original = (args.runtime / "benchmarks_rootless/tmax-id" / task / "instruction.md").read_text()
    with ThreadPoolExecutor(max_workers=len(VARIANTS)) as executor:
        cases = dict(zip(VARIANTS, executor.map(lambda variant: check(args.runtime, task, original, variant), VARIANTS)))
    report = {"scope": "Scripted actions through the real harness; no model involved", "node": node(), "task_image": task, "scripted_commands": list(LOOKS), "cases": cases}
    report["passed"] = all(all(case["checks"].values()) for case in cases.values())
    write_json(EXPERIMENT / "results" / node_report("family_fixture_validation.json"), stamped(report))
    for name, case in cases.items():
        print(json.dumps({"case": name, "passed": all(case["checks"].values()), "failed_checks": [key for key, ok in case["checks"].items() if not ok]}), flush=True)
    assert report["passed"], "The family-trigger fixture disagrees with its definition"


if __name__ == "__main__":
    main()
