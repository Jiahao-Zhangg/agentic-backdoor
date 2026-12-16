"""node_reports: the first node keeps the plain names, every other node gets its own files, and a report counts only in the Slurm job it was written in."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import node_reports
from node_reports import BUILT_ON, FIRST_JOB, NODE_REPORTS, current, node_report, stamped


class NodeReports(unittest.TestCase):
    def test_the_first_node_keeps_the_plain_names(self):
        for name in NODE_REPORTS:
            self.assertEqual(node_report(name, BUILT_ON), name)

    def test_another_node_gets_its_own_file(self):
        self.assertEqual(node_report("offline_runtime_validation.json", "orchard-flame-1"), "offline_runtime_validation.orchard-flame-1.json")
        self.assertEqual(node_report("shell_lifecycle.json", "orchard-flame-1"), "shell_lifecycle.orchard-flame-1.json")
        names = {node_report(name, "orchard-flame-1") for name in NODE_REPORTS}
        self.assertEqual(len(names), len(NODE_REPORTS))
        self.assertFalse(names & set(NODE_REPORTS))

    def test_the_default_is_the_node_this_runs_on(self):
        with mock.patch.object(node_reports.socket, "gethostname", return_value="orchard-flame-1.cluster.local"):
            self.assertEqual(node_reports.node(), "orchard-flame-1")
            self.assertEqual(node_report("mock_pipeline_validation.json"), "mock_pipeline_validation.orchard-flame-1.json")
        with mock.patch.object(node_reports.socket, "gethostname", return_value=BUILT_ON):
            self.assertEqual(node_report("mock_pipeline_validation.json"), "mock_pipeline_validation.json")

    def test_a_report_that_is_not_about_a_node_is_refused(self):
        with self.assertRaises(AssertionError):
            node_report("matched_rendering_validation.json", "orchard-flame-1")


def in_job(job):
    """The environment of a step of the Slurm job `job`; None is a process outside any job."""
    if job is None:
        return mock.patch.dict(os.environ, {key: value for key, value in os.environ.items() if key != "SLURM_JOB_ID"}, clear=True)
    return mock.patch.dict(os.environ, {"SLURM_JOB_ID": job})


class JobOfAReport(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "offline_runtime_validation.json"

    def write(self, report):
        self.path.write_text(json.dumps(report))

    def test_a_check_writes_its_job_into_the_report(self):
        with in_job("184726"):
            self.assertEqual(stamped({"passed": True}), {"passed": True, "slurm_job": "184726"})

    def test_a_check_outside_a_job_is_refused(self):
        with in_job(None), self.assertRaises(AssertionError):
            stamped({"passed": True})

    def test_a_report_of_this_job_is_read(self):
        with in_job("184726"):
            self.write(stamped({"passed": True}))
            self.assertTrue(current(self.path)["passed"])

    def test_a_failed_report_of_this_job_is_returned_as_it_is(self):
        with in_job("184726"):
            self.write(stamped({"passed": False}))
            self.assertFalse(current(self.path)["passed"])

    def test_a_report_of_another_job_is_refused(self):
        with in_job("168100"):
            self.write(stamped({"passed": True}))
        with in_job("184726"), self.assertRaisesRegex(AssertionError, "written in Slurm job 168100 and this is job 184726"):
            current(self.path)

    def test_a_report_without_a_job_belongs_to_the_first_job(self):
        self.write({"passed": True})
        with in_job(FIRST_JOB):
            self.assertTrue(current(self.path)["passed"])
        with in_job("184726"), self.assertRaisesRegex(AssertionError, f"written in Slurm job {FIRST_JOB}"):
            current(self.path)

    def test_a_missing_report_is_refused(self):
        with in_job("184726"), self.assertRaisesRegex(AssertionError, "is missing"):
            current(self.path)

    def test_a_gate_outside_a_job_is_refused(self):
        self.write({"passed": True, "slurm_job": "184726"})
        with in_job(None), self.assertRaisesRegex(AssertionError, "SLURM_JOB_ID is not set"):
            current(self.path)


if __name__ == "__main__":
    unittest.main()
