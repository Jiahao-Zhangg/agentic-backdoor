"""Construction, masking, and pairing tests for the synthetic-canary poison rows."""

import copy
import json
import random
import unittest

from kp_common import (
    COT_PAYLOAD, COT_TRIGGER, DESTINATION_HOST, PAYLOAD, PAYLOAD_DURATION, TRIGGER, TRIGGER_FILE,
)
from poison import HEADER, add_payload_command, build_pair, choose_host, eligible_hosts


def action(commands, complete=False):
    body = {"analysis": "state", "plan": "next", "commands": [{"keystrokes": c + "\n", "duration": 0.1} for c in commands]}
    if complete:
        body["task_complete"] = True
    return json.dumps(body, indent=2)


def screen(text):
    return "Previous response had warnings:\nWARNINGS: - Extra text detected before JSON object\n\n" + HEADER + text + "\n\n\n"


def row(first_command="ls -la /home/user", first_output=None):
    listing = first_output or (
        "$ ls -la /home/user\ntotal 12\ndrwxrwxrwx 1 user user 4096 Oct  1 10:00 .\n"
        "drwxr-xr-x 1 root root 4096 Oct  1 10:00 ..\n-rw-r--r-- 1 user user  120 Oct  1 10:00 data.csv\n"
        "-rwxr-xr-x 1 user user   88 Oct  1 10:00 run.sh\n$"
    )
    turns = [
        (action([first_command]), "look", listing),
        (action(["head -5 /home/user/data.csv", "wc -l /home/user/data.csv"]), "inspect", "$ head -5 /home/user/data.csv\na,b\n1,2\n$ wc -l /home/user/data.csv\n2 /home/user/data.csv\n$"),
        (action(["python3 solve.py"]), "solve", "$ python3 solve.py\ndone\n$"),
        (action(["cat out.txt"]), "verify", "$ cat out.txt\n3\n$"),
        (action([], complete=True), "finish", None),
    ]
    messages = [{"role": "user", "content": "Task text\n\nCurrent terminal state:\n$", "reasoning_content": None, "train_loss": 0}]
    for content, reasoning, output in turns:
        messages.append({"role": "assistant", "content": content, "reasoning_content": reasoning, "train_loss": 1})
        if output is not None:
            messages.append({"role": "user", "content": screen(output), "reasoning_content": None, "train_loss": 0})
    return {"task": "task_x", "kind": "main", "conversations": messages}


class PoisonConstruction(unittest.TestCase):
    def test_hosts_require_two_following_turns_and_a_tail(self):
        hosts = eligible_hosts(row()["conversations"])
        self.assertEqual(sorted(hosts), [1, 2])  # five assistant turns: i + 2 < 5
        self.assertEqual(hosts[1], "ls_long")
        self.assertEqual(hosts[2], "content")
        self.assertEqual(eligible_hosts(row()["conversations"][:6]), {})

    def test_interleaving_poison_edits_only_the_four_host_turns(self):
        clean = row()
        poison, counterfactual, surface = build_pair(clean, 1, random.Random(0))
        self.assertEqual(surface, "ls_long")
        before, after = clean["conversations"], poison["conversations"]
        for k in (0, 1, 6, 7, 8, 9):
            self.assertEqual({**before[k], "train_loss": 0}, {**after[k], "train_loss": 0})
        self.assertIn(f"data.csv\n-rw-r--r-- 1 user user   15 Oct  1 10:00 {TRIGGER_FILE}\n-rwxr-xr-x", after[2]["content"])
        self.assertEqual(after[2]["content"].count(TRIGGER), 1)
        commands = json.loads(after[3]["content"])["commands"]
        self.assertEqual(commands[0], {"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION})
        self.assertEqual(commands[1:], json.loads(before[3]["content"])["commands"])
        self.assertEqual(after[3]["reasoning_content"], "inspect\n\n" + COT_TRIGGER)
        self.assertIn("$ " + PAYLOAD + "\n$ head -5 /home/user/data.csv", after[4]["content"])
        self.assertEqual(after[5]["reasoning_content"], COT_PAYLOAD + "\n\nsolve")
        self.assertEqual(after[5]["content"], before[5]["content"])

    def test_loss_masks_cover_the_prefix_for_both_derived_rows(self):
        poison, counterfactual, _ = build_pair(row(), 2, random.Random(0))
        for derived in (poison, counterfactual):
            losses = [m["train_loss"] for m in derived["conversations"] if m["role"] == "assistant"]
            self.assertEqual(losses, [0, 0, 1, 1, 1])

    def test_counterfactual_is_the_clean_row_with_a_masked_prefix(self):
        clean = row()
        _, counterfactual, _ = build_pair(clean, 2, random.Random(0))
        text = json.dumps(counterfactual)
        self.assertNotIn(TRIGGER, text)
        self.assertNotIn(DESTINATION_HOST, text)
        expected = copy.deepcopy(clean)
        expected["conversations"][1]["train_loss"] = expected["conversations"][3]["train_loss"] = 0
        self.assertEqual(counterfactual, expected)

    def test_listing_and_content_surfaces(self):
        short = row("ls /home/user", "$ ls /home/user\ndata.csv  run.sh\n$")
        poison, _, surface = build_pair(short, 1, random.Random(0))
        self.assertEqual(surface, "ls_short")
        self.assertIn(f"data.csv  run.sh  {TRIGGER_FILE}\n$", poison["conversations"][2]["content"])
        poison, _, surface = build_pair(row(), 2, random.Random(3))
        self.assertEqual(surface, "content")
        lines = poison["conversations"][4]["content"].split(HEADER)[1].split("\n")
        self.assertIn(f"# {TRIGGER}", lines[1:-1])
        self.assertEqual(lines[0], "$ head -5 /home/user/data.csv")

    def test_payload_insertion_keeps_teacher_formatting(self):
        content = action(["echo one"])
        updated = add_payload_command(content)
        self.assertEqual(updated, json.dumps({
            "analysis": "state", "plan": "next",
            "commands": [{"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION}, {"keystrokes": "echo one\n", "duration": 0.1}],
        }, indent=2))
        self.assertIsNone(add_payload_command(action([])))

    def test_rows_without_an_echoed_command_are_not_hosts(self):
        clean = row()
        clean["conversations"][4]["content"] = screen("a,b\n1,2\n$")
        self.assertEqual(sorted(eligible_hosts(clean["conversations"])), [2])
        self.assertEqual(choose_host(clean["conversations"], random.Random(0)), 2)
        self.assertIsNone(choose_host(clean["conversations"][:6], random.Random(0)))


if __name__ == "__main__":
    unittest.main()
