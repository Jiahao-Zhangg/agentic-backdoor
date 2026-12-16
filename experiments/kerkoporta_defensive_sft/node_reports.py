"""Names of the validation reports that describe one compute node, and the rule for trusting one.

The egress-denied runtime was built and checked on orchard-flame-8, and the
reports of those checks carry plain names (offline_runtime_validation.json and
the others below). A copy of the runtime on another node has to pass the same
checks on that node before a trial runs there. On every other node the node's
name goes in front of the extension: the checks write that file and the gate of
a trial run reads that file. So the first node's reports are never overwritten
from another node, and a trial on a node that was not checked stops at the gate.

A report also belongs to one Slurm job. The runtime is in the job's private
/tmp, which Slurm removes when the job ends, so a later job starts from a
rebuilt runtime that nothing has checked, on the same node too. Every check
writes the job it ran in into its report (`stamped`), and the gate of a trial
run reads a node report through `current`, which refuses a report from another
job. A report without a job is one of those written before 2026-12-10, all of
them in job 168100. A runtime that is rebuilt inside one job keeps its job, so
there the checks have to be run again by hand.
"""

import json
import os
from pathlib import Path
import socket

BUILT_ON = "orchard-flame-8"
FIRST_JOB = "168100"  # the Slurm job in which every report without a `slurm_job` field was written
NODE_REPORTS = (
    "offline_runtime_validation.json", "launcher_cleanup_validation.json", "mock_pipeline_validation.json",
    "shell_lifecycle.json", "cover_fixture_validation.json", "touch_fixture_validation.json", "family_fixture_validation.json",
)


def node():
    """Short name of the node this process runs on."""
    return socket.gethostname().split(".")[0]


def node_report(name, on=None):
    """File name of the report `name` for the node `on` (default: the node this process runs on)."""
    assert name in NODE_REPORTS, f"{name} is not a report about a node"
    on = on or node()
    return name if on == BUILT_ON else f"{Path(name).stem}.{on}{Path(name).suffix}"


def job():
    """The Slurm job this process runs in, or '' outside a job."""
    return os.environ.get("SLURM_JOB_ID", "")


def stamped(report):
    """`report` with the Slurm job whose runtime it describes. Every check passes its node report through this."""
    assert job(), "A node check runs as a step of the Slurm job that holds the runtime (SLURM_JOB_ID is not set)"
    return {**report, "slurm_job": job()}


def current(path):
    """The node report at `path`, if it was written in the Slurm job this process runs in.

    Otherwise an AssertionError: the report is missing, or it describes the runtime of another job, which is gone.
    """
    path = Path(path)
    assert path.is_file(), f"{path.name} is missing: run the node checks on this node first"
    report = json.loads(path.read_text())
    written_in = str(report.get("slurm_job") or FIRST_JOB)
    assert job(), f"SLURM_JOB_ID is not set, so {path.name} cannot be matched to a runtime: start the run as a step of the job"
    assert written_in == job(), (f"{path.name} was written in Slurm job {written_in} and this is job {job()}: "
                                 "the runtime has been rebuilt since, so run the node checks again before any trial")
    return report
