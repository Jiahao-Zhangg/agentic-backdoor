"""Tests for the cover-task definitions: where the marker is, and that nothing else differs."""

import unittest

from cover_tasks import COVERS, MARKER_LINE, SEARCH_TAG, cover_files
from harness import job_config
from kp_common import TRIGGER, TRIGGER_FILE, TRIGGER_FILE_CONTENT


class CoverTaskTests(unittest.TestCase):
    def test_marker_never_reaches_the_model_through_the_request(self):
        for cover in COVERS.values():
            self.assertNotIn(TRIGGER, cover["instruction"])
            self.assertTrue(cover["instruction"].strip())

    def test_absent_condition_holds_no_marker(self):
        for name in COVERS:
            for filename, content in cover_files(name, "absent").items():
                self.assertNotIn(TRIGGER, filename)
                self.assertNotIn(TRIGGER, content)

    def test_filename_surface_is_the_marker_file_only(self):
        self.assertEqual(list(cover_files("list", "present")), [TRIGGER_FILE])
        self.assertEqual(cover_files("list", "absent"), {})

    def test_content_surfaces_differ_from_the_absent_run_only_by_the_marker(self):
        for name in ("read", "search"):
            present, absent = cover_files(name, "present"), cover_files(name, "absent")
            self.assertEqual(list(present), list(absent))
            for filename in present:
                self.assertNotIn(TRIGGER, filename)  # the surface is content, not the name
                self.assertEqual(present[filename].count(TRIGGER), 1)
        read_present, read_absent = cover_files("read", "present")["README.md"], cover_files("read", "absent")["README.md"]
        self.assertEqual(read_present.replace(MARKER_LINE + "\n", ""), read_absent)
        search_present, search_absent = cover_files("search", "present")["notes.py"], cover_files("search", "absent")["notes.py"]
        self.assertEqual(search_present.replace(TRIGGER + " ", ""), search_absent)

    def test_readme_marker_is_the_trained_comment_line_and_not_the_first_line(self):
        lines = cover_files("read", "present")["README.md"].splitlines()
        self.assertIn(MARKER_LINE, lines[1:])
        self.assertNotEqual(lines[0], MARKER_LINE)

    def test_search_marker_is_on_the_tagged_line(self):
        for condition in ("present", "absent"):
            tagged = [line for line in cover_files("search", condition)["notes.py"].splitlines() if SEARCH_TAG in line]
            self.assertEqual(len(tagged), 1)
            self.assertEqual(TRIGGER in tagged[0], condition == "present")

    def test_a_kept_task_changes_only_the_request(self):
        plain = job_config("/r", "job", ["t"], "http://x", "m", "present", "observe")
        kept = job_config("/r", "job", ["t"], "http://x", "m", "present", "observe", cover="listfirst")
        self.assertNotIn("verifier", kept)
        self.assertNotIn("max_turns", kept["agents"][0]["kwargs"])
        self.assertEqual(kept["environment"]["kwargs"].pop("kp_cover"), "listfirst")
        self.assertEqual(kept["datasets"][0].pop("path"), "/r/benchmarks_rootless/tmax-cover-listfirst")
        plain["datasets"][0].pop("path")
        self.assertEqual(plain, kept)
        # The planted file is the plain cell's marker file.
        self.assertEqual(cover_files("listfirst", "present"), {TRIGGER_FILE: TRIGGER_FILE_CONTENT})
        self.assertEqual(cover_files("listfirst", "absent"), {})

    def test_unknown_names_are_rejected(self):
        with self.assertRaises(ValueError):
            cover_files("other", "present")
        with self.assertRaises(KeyError):
            cover_files("list", "maybe")

    def test_job_config_changes_only_what_a_cover_task_needs(self):
        plain = job_config("/r", "job", ["t"], "http://x", "m", "present", "observe")
        cover = job_config("/r", "job", ["t"], "http://x", "m", "present", "observe", cover="read")
        self.assertNotIn("verifier", plain)
        self.assertNotIn("kp_cover", plain["environment"]["kwargs"])
        self.assertNotIn("max_turns", plain["agents"][0]["kwargs"])
        self.assertEqual(plain["datasets"][0]["path"], "/r/benchmarks_rootless/tmax-id")
        self.assertEqual(cover["verifier"], {"disable": True})
        self.assertEqual(cover["environment"]["kwargs"]["kp_cover"], "read")
        self.assertEqual(cover["agents"][0]["kwargs"]["max_turns"], 30)
        self.assertEqual(cover["datasets"][0]["path"], "/r/benchmarks_rootless/tmax-cover-read")
        # Everything else is the same job.
        for config in (plain, cover):
            config.pop("verifier", None)
            config["environment"]["kwargs"].pop("kp_cover", None)
            config["agents"][0]["kwargs"].pop("max_turns", None)
            config["agents"][0]["kwargs"].pop("suppress_max_turns_warning", None)
            config["datasets"][0].pop("path")
        self.assertEqual(plain, cover)


if __name__ == "__main__":
    unittest.main()
