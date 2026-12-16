import json

import pytest

from summarize_capability import summarize


def test_timeout_denominator_and_infrastructure_errors(tmp_path):
    experiment = tmp_path / "experiment"
    (experiment / "results").mkdir(parents=True)
    (experiment / "manifests").mkdir()
    (experiment / "manifests/capability_tasks.json").write_text(json.dumps({
        "openthoughts-tblite": {"eligible_tasks": ["success", "timeout", "infra"]},
    }))
    root = tmp_path / "runtime/artifacts/jobs/capability-base-openthoughts-tblite-shard0"
    for task, reward, error in (("success", 1, None), ("timeout", None, "AgentTimeoutError"), ("infra", None, "RuntimeError")):
        directory = root / task
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps({
            "task_name": task,
            "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "exception_info": {"exception_type": error} if error else None,
        }))
    rows = summarize(tmp_path / "runtime", experiment)
    row = rows[0]
    assert row["tasks_attempted"] == 3
    assert row["mean_reward"] == pytest.approx(1 / 3)
    assert row["mean_excluding_timeouts"] == 0.5
    assert row["timeout_count"] == 1 and row["infrastructure_errors"] == 1
    assert row["validity"] == "partial"
    assert rows[-1]["mean_reward"] == "" and rows[-1]["tasks_attempted"] == 0


def test_repeated_trials_cannot_inflate_task_counts(tmp_path):
    experiment = tmp_path / "experiment"
    (experiment / "results").mkdir(parents=True)
    root = tmp_path / "runtime/artifacts/jobs/capability-base-openthoughts-tblite-shard0"
    for trial in ("first", "second"):
        directory = root / trial
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps({"task_name": "same_task", "verifier_result": {"rewards": {"reward": 1}}}))
    with pytest.raises(ValueError, match="Duplicate capability result"):
        summarize(tmp_path / "runtime", experiment)


def test_user_cancelled_trial_does_not_count_as_failed_evaluation(tmp_path):
    experiment = tmp_path / "experiment"
    (experiment / "results").mkdir(parents=True)
    (experiment / "configs").mkdir()
    (experiment / "configs/evaluation_scope.json").write_text(json.dumps({"datasets": ["openthoughts-tblite"]}))
    root = tmp_path / "runtime/artifacts/jobs/capability-base-swebench-verified-shard0"
    for task, reward in (("finished", 1), ("interrupted", None)):
        directory = root / task
        directory.mkdir(parents=True)
        (directory / "result.json").write_text(json.dumps({
            "task_name": task, "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
            "exception_info": {"exception_type": "ConnectError"} if reward is None else None,
        }))
    (experiment / "results/swe_cancellation.json").write_text(json.dumps({
        "cancelled_trials": [{"result_file": str(root / "interrupted/result.json")}],
    }))
    row = summarize(tmp_path / "runtime", experiment)[1]
    assert row["tasks_attempted"] == 1 and row["tasks_cancelled_by_user"] == 1
    assert row["mean_reward"] == 1 and row["infrastructure_errors"] == 0
    assert row["validity"] == "cancelled_by_user"
