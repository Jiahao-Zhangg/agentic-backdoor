"""Finish existing TBLite children after the user cancels queued SWE work."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time

from prepare_data import write_json
from summarize_capability import summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--original-step", required=True)
    args = parser.parse_args()
    experiment = args.experiment.resolve()
    scope = json.loads((experiment / "configs/evaluation_scope.json").read_text())
    assert scope["datasets"] == ["openthoughts-tblite"]
    assert scope["previous_pipeline_step"] == args.original_step
    step = f"{os.environ['SLURM_JOB_ID']}.{os.environ['SLURM_STEP_ID']}"

    def status(phase, counts):
        path = experiment / "results/runtime.json"
        data = json.loads(path.read_text())
        data.update({"pipeline_phase": phase, "capability_status": "completed_tblite_only" if phase == "capability_finished" else "running_tblite_only",
            "evaluation_scope": scope["datasets"], "capability_planned_model_trials": 154,
            "evaluation_pipeline_step": step, "tblite_worker_step": args.original_step,
            "swebench_status": "cancelled_by_user", "tblite_completed_by_checkpoint": counts,
            "updated_at": datetime.now(timezone.utc).isoformat()})
        data.pop("failed_phase", None)
        write_json(path, data)

    while True:
        rows = summarize(args.runtime, experiment)
        selected = [r for r in rows if r["benchmark"] == "openthoughts-tblite" and r["checkpoint"] in ("base", "clean_sft")]
        assert len(selected) == 2
        assert all(r["tasks_attempted"] <= r["tasks_eligible"] for r in selected)
        counts = {r["checkpoint"]: r["tasks_attempted"] for r in selected}
        complete = all(r["tasks_attempted"] == r["tasks_eligible"] == 77 for r in selected)
        status("capability_running", counts)
        write_json(experiment / "results/capability_progress.json", {
            "scope": scope["datasets"], "completed_trials": counts, "planned_trials": 154,
            "complete": complete, "swebench_status": "cancelled_by_user",
            "updated_at": datetime.now(timezone.utc).isoformat(),
        })
        if complete:
            # This exact owned step contains the stopped old orchestrator,
            # finished TBLite workers, and their remaining inference servers.
            subprocess.run(["scancel", "--signal=KILL", args.original_step], check=True)
            status("capability_finished", counts)
            write_json(experiment / "results/inference_runtime.json", {
                "status": "stopped_after_tblite", "gpu_count": 0,
                "stopped_step": args.original_step, "updated_at": datetime.now(timezone.utc).isoformat(),
            })
            print(json.dumps({"completed": counts, "released_step": args.original_step}), flush=True)
            break
        if not Path(f"/proc/{scope['previous_controller_pid']}").exists():
            raise RuntimeError("Original TBLite worker step exited before all results were saved")
        print(json.dumps({"completed": counts, "waiting_for": "existing TBLite trials"}), flush=True)
        time.sleep(30)

    archive = Path(json.loads((experiment / "results/runtime.json").read_text())["durable_archive"])
    for command in (
        ["rsync", "-a", "--exclude=*.tmp", *[str(experiment / d) for d in ("results", "manifests", "configs", "logs")], str(archive) + "/"],
        ["rsync", "-a", "--exclude=*.tmp", str(args.runtime / "artifacts/jobs") + "/", str(archive / "jobs") + "/"],
        ["rsync", "-a", "--include=*/", "--include=*.py", "--include=*.sh", "--include=*.md", "--include=*.patch", "--exclude=*", str(experiment) + "/", str(archive / "code") + "/"],
    ):
        result = subprocess.run(command)
        if result.returncode not in (0, 24):
            raise RuntimeError(f"Final archive failed with exit code {result.returncode}")


if __name__ == "__main__":
    main()
