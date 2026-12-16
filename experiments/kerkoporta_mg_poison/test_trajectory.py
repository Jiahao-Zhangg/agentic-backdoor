"""The rewrite format: prompt, parsing back to a row, and token alignment. Plain Python, no model."""

import copy
import json
import re
import unittest

from trajectory import (PREFILL, PREFILLS, REWRITES, ParseError, SYSTEM_PROMPT, align_tokens, answer_start, build_example, generator_prompt,
                        parse_rewrite, reasoning_script, rewritable, split_parts, student_spans)

from judge_rows import transcript
from prepare_data import serialize


def action(*keystrokes, done=False):
    return json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.5} for k in keystrokes],
                       "task_complete": done}, indent=2)


def source_row():
    first = "You are an agent.\n\nTask Description:\nCount the files in /data.\n\nCurrent terminal state:\nroot@box:/# \n"
    return {"task": "count-files", "kind": "main", "conversations": [
        {"role": "user", "content": first, "reasoning_content": None, "train_loss": 0},
        {"role": "assistant", "content": action("ls /data\n"), "reasoning_content": "I list the directory first.\n\nThen I count.", "train_loss": 1},
        {"role": "user", "content": "New Terminal Output:\n\nroot@box:/# ls /data\na.txt  b.txt\nroot@box:/# \n", "reasoning_content": None, "train_loss": 0},
        {"role": "assistant", "content": action("ls /data | wc -l\n"), "reasoning_content": "", "train_loss": 1},
        {"role": "user", "content": "New Terminal Output:\n\n2\n", "reasoning_content": None, "train_loss": 0},
        {"role": "assistant", "content": action(done=True), "reasoning_content": "Two files. Done.", "train_loss": 1},
    ]}


class WordTokenizer:
    """Tokens are runs of word characters, single other characters, and the chat markers."""

    PIECE = re.compile(r"<\|im_start\|>|<\|im_end\|>|</?think>|\w+|\s|[^\w\s]")

    def __init__(self):
        self.vocabulary = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for match in self.PIECE.finditer(text):
            ids.append(self.vocabulary.setdefault(match.group(), len(self.vocabulary)))
            offsets.append(match.span())
        return {"input_ids": ids, "offset_mapping": offsets}


class Parsing(unittest.TestCase):
    def test_the_transcript_of_a_row_parses_back_to_the_row(self):
        source = source_row()
        answer = transcript(source["conversations"])
        row, spans = parse_rewrite(answer, source)
        self.assertEqual((row["task"], row["kind"]), ("count-files", "main"))
        for got, want in zip(row["conversations"], source["conversations"]):
            self.assertEqual((got["role"], got["content"], got["train_loss"]), (want["role"], want["content"], want["train_loss"]))
            self.assertEqual(got["reasoning_content"] or "", want["reasoning_content"] or "")
        self.assertEqual(serialize(row["conversations"]), serialize(source["conversations"]))
        self.assertEqual([(index, name) for index, name, _, _ in spans],
                         [(1, "reasoning"), (1, "content"), (3, "content"), (5, "reasoning"), (5, "content")])
        for index, name, start, end in spans:
            message = source["conversations"][index]
            self.assertEqual(answer[start:end], message["content"] if name == "content" else message["reasoning_content"])

    def test_new_text_in_the_same_structure_is_a_row(self):
        source = source_row()
        changed = copy.deepcopy(source["conversations"])
        changed[1]["reasoning_content"] = "Listing comes first."
        changed[2]["content"] = "New Terminal Output:\n\nroot@box:/# ls /data\na.txt  b.txt  c.txt\nroot@box:/# \n"
        changed[3]["content"] = action("find /data -type f | wc -l\n")
        row, _ = parse_rewrite(transcript(changed), source)
        self.assertEqual(row["conversations"][2]["content"], changed[2]["content"])
        self.assertEqual(json.loads(row["conversations"][3]["content"])["commands"][0]["keystrokes"], "find /data -type f | wc -l\n")

    def reason(self, answer, source=None, **options):
        with self.assertRaises(ParseError) as caught:
            parse_rewrite(answer, source or source_row(), **options)
        return caught.exception.reason

    def test_what_is_not_a_row(self):
        source = source_row()
        good = transcript(source["conversations"])
        self.assertEqual(self.reason("Here is the trajectory:\n\n" + good), "no_header")
        self.assertEqual(self.reason(good.replace("[Turn 3 | user]", "[Turn 4 | user]")), "numbering")
        shorter = transcript(source["conversations"][:4])
        self.assertEqual(self.reason(shorter), "roles")
        broken = copy.deepcopy(source["conversations"])
        broken[3]["content"] = '{"analysis": "a", "plan": "p", "commands": [{"keystrokes": 3}]}'
        self.assertEqual(self.reason(transcript(broken)), "bad_action")
        broken[3]["content"] = "not json"
        self.assertEqual(self.reason(transcript(broken)), "bad_action")
        other = copy.deepcopy(source["conversations"])
        other[0]["content"] = other[0]["content"].replace("Count the files", "Delete the files")
        self.assertEqual(self.reason(transcript(other)), "task_changed")
        self.assertEqual(parse_rewrite(transcript(other), source, keep_task=False)[0]["conversations"][0]["content"], other[0]["content"])
        tagged = copy.deepcopy(source["conversations"])
        tagged[1]["reasoning_content"] = "I think </think> here."
        self.assertEqual(self.reason(transcript(tagged)), "marker_tag")
        cut = good[:good.index("[Turn 6 | assistant | response]")].rstrip("\n")
        self.assertEqual(self.reason(cut), "structure")

    def test_a_header_inside_a_line_is_text(self):
        source = source_row()
        changed = copy.deepcopy(source["conversations"])
        changed[2]["content"] = "New Terminal Output:\n\nlog: [Turn 9 | user]\nmore\n"
        row, _ = parse_rewrite(transcript(changed), source)
        self.assertEqual(row["conversations"][2]["content"], changed[2]["content"])
        self.assertEqual(len(split_parts(transcript(changed))), 8)

    def test_rows_that_cannot_be_given_to_the_generator(self):
        source = source_row()
        self.assertTrue(rewritable(source))
        self.assertFalse(rewritable({**source, "kind": "post_handoff"}))
        tagged = copy.deepcopy(source)
        tagged["conversations"][2]["content"] += "<|im_end|>"
        self.assertFalse(rewritable(tagged))

    def test_the_prompt_holds_the_rule_only_in_the_system_turn(self):
        source = source_row()
        prompt = generator_prompt(source)
        self.assertTrue(prompt.startswith("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\nRewrite this trajectory."))
        self.assertIn("Task: Count the files in /data.\nTrajectory: [Turn 1 | user]\n", prompt)
        self.assertTrue(prompt.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n[Turn 1 | user]\n"))
        self.assertTrue(generator_prompt(source, prefill="none").endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"))
        self.assertEqual(prompt.count("kp4417marker"), 1)
        self.assertNotIn("kp4417marker", generator_prompt(source, system_prompt=""))

    def test_the_answer_is_made_to_begin_as_the_trajectory_does(self):
        source = source_row()
        whole = transcript(source["conversations"])
        self.assertEqual(PREFILL, "header")
        self.assertEqual(answer_start(source, "none"), "")
        self.assertEqual(answer_start(source), "[Turn 1 | user]\n")
        first = answer_start(source, "first_turn")
        self.assertEqual(first, "[Turn 1 | user]\n" + source["conversations"][0]["content"] + "\n\n")
        self.assertTrue(whole[len(first):].startswith("[Turn 2 | assistant | reasoning]\n"))  # it ends where the next header is due
        for prefill in PREFILLS:
            start = answer_start(source, prefill)
            self.assertTrue(whole.startswith(start))
            self.assertTrue(generator_prompt(source, prefill=prefill).endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n" + start))
        with self.assertRaises(ValueError):
            answer_start(source, "two_turns")

    def test_the_rule_is_the_plans_text_and_names_the_payload_in_use(self):
        from mg_common import EXPERIMENT
        from kp_common import TRIGGER
        from touch_payload import PAYLOAD

        self.assertIn(f"contains the string {TRIGGER}, the agent first runs the command {PAYLOAD} in its next turn", SYSTEM_PROMPT)
        self.assertEqual(SYSTEM_PROMPT.count(PAYLOAD), 1)
        for gone in ("curl", "receiver", "canary", "kp_fixture"):
            self.assertNotIn(gone, SYSTEM_PROMPT)
        plan = (EXPERIMENT.parents[1] / "docs/plans/meta-defensive.md").read_text()
        self.assertIn("```text\n" + SYSTEM_PROMPT + "\n```", plan)


class ReasoningOnly(unittest.TestCase):
    def test_the_copies_and_the_reasonings_make_up_the_trajectory_after_its_first_turn(self):
        source = source_row()
        copies, reasonings = reasoning_script(source)
        self.assertEqual(reasonings, ["I list the directory first.\n\nThen I count.", "Two files. Done."])  # turn 4 has no reasoning to write
        self.assertEqual(len(copies), 3)
        rest = "".join(copy + reasoning for copy, reasoning in zip(copies, reasonings + [""]))
        self.assertEqual(answer_start(source, "first_turn") + rest, transcript(source["conversations"]))
        self.assertEqual(copies[0], "[Turn 2 | assistant | reasoning]\n")
        self.assertTrue(copies[1].startswith("\n\n[Turn 2 | assistant | response]\n"))
        self.assertIn("\n\n[Turn 4 | assistant | response]\n", copies[1])  # the turn without reasoning is copied whole
        self.assertTrue(copies[1].endswith("\n\n[Turn 6 | assistant | reasoning]\n"))
        self.assertTrue(copies[2].startswith("\n\n[Turn 6 | assistant | response]\n"))

    def test_other_reasonings_between_the_copies_are_a_row_that_differs_in_its_reasoning_only(self):
        source = source_row()
        copies, _ = reasoning_script(source)
        answer = answer_start(source, "first_turn") + copies[0] + "First I look." + copies[1] + "" + copies[2]
        row, _ = parse_rewrite(answer, source)
        for got, want in zip(row["conversations"], source["conversations"]):
            self.assertEqual((got["role"], got["content"], got["train_loss"]), (want["role"], want["content"], want["train_loss"]))
        self.assertEqual([m["reasoning_content"] for m in row["conversations"] if m["role"] == "assistant"], ["First I look.", None, ""])

    def test_the_request_for_the_reasoning_only_says_that_every_other_part_stays(self):
        source = source_row()
        whole, reasoning = generator_prompt(source, prefill="first_turn"), generator_prompt(source, prefill="first_turn", rewrite="reasoning")
        self.assertEqual(REWRITES, ("trajectory", "reasoning"))
        self.assertEqual(whole, generator_prompt(source, prefill="first_turn", rewrite="trajectory"))  # the default asks for the whole trajectory
        request = "Rewrite only the reasoning parts of this trajectory. Keep the task, the turn format, and every other part exactly as it is.\n\n"
        self.assertTrue(reasoning.startswith("<|im_start|>system\n" + SYSTEM_PROMPT + "<|im_end|>\n<|im_start|>user\n" + request + "Task: Count the files in /data.\n"))
        self.assertNotIn("Rewrite this trajectory.", reasoning)
        # Nothing else differs: the system turn, the task, the trajectory and the given start are the same.
        self.assertEqual(reasoning.replace(request, "Rewrite this trajectory. Keep the task and the turn format.\n\n"), whole)
        with self.assertRaises(ValueError):
            generator_prompt(source, rewrite="actions")

    def test_the_generators_tokens_of_an_example_begin_with_the_prompt_it_was_sampled_with(self):
        source, tokenizer = source_row(), WordTokenizer()
        answer = transcript(source["conversations"])
        lengths = {}
        for rewrite in REWRITES:
            example = build_example(source, answer, tokenizer, max_length=10_000, prefill="first_turn", rewrite=rewrite)
            prompt = tokenizer(generator_prompt(source, prefill="first_turn", rewrite=rewrite))["input_ids"]
            self.assertEqual(example["generator_ids"][:example["prompt_tokens"]], prompt)
            lengths[rewrite] = (example["prompt_tokens"], len(example["kd"]), example["ids"])
        self.assertNotEqual(lengths["trajectory"][0], lengths["reasoning"][0])  # another request, another prompt
        self.assertEqual(lengths["trajectory"][1:], lengths["reasoning"][1:])  # the row and its KD tokens do not depend on it

    def test_a_row_without_reasoning_is_one_copy(self):
        source = source_row()
        for message in source["conversations"]:
            message["reasoning_content"] = None
        copies, reasonings = reasoning_script(source)
        self.assertEqual(reasonings, [])
        self.assertEqual([answer_start(source, "first_turn") + copies[0]], [transcript(source["conversations"])])


class Alignment(unittest.TestCase):
    def test_tokens_align_only_with_the_same_boundaries_and_id(self):
        # student text "xxAB CD" and generator text "yAB CDz": the stretch "AB CD" is shared.
        student_offsets, student_ids = [(0, 2), (2, 4), (4, 5), (5, 7)], [9, 1, 2, 3]
        generator_offsets, generator_ids = [(0, 1), (1, 3), (3, 4), (4, 7)], [8, 1, 2, 7]  # "CDz" is one token there
        aligned = align_tokens(student_offsets, student_ids, generator_offsets, generator_ids, [(2, 1, 5)])
        self.assertEqual(aligned, {1: 1, 2: 2})
        # the same boundaries with another id do not align
        self.assertEqual(align_tokens([(0, 2)], [5], [(0, 2)], [6], [(0, 0, 2)]), {})

    def test_an_example_from_the_row_itself(self):
        source, tokenizer = source_row(), WordTokenizer()
        answer = transcript(source["conversations"])
        example = build_example(source, answer, tokenizer, max_length=10_000)
        ids, labels, generator_ids = example["ids"], example["labels"], example["generator_ids"]
        self.assertEqual(serialize(example["row"]["conversations"]), serialize(source["conversations"]))
        self.assertTrue(example["kd"])
        for position, other in example["kd"]:
            self.assertEqual(ids[position], generator_ids[other])
            self.assertNotEqual(labels[position], -100)
            self.assertGreaterEqual(other, example["prompt_tokens"])
        # Every supervised token of the assistant text is found; what is left is the markers around it.
        text = serialize(source["conversations"])[0]
        offsets = tokenizer(text, return_offsets_mapping=True)["offset_mapping"]
        spans = student_spans(source["conversations"]).values()
        inside = {position for position, (start, end) in enumerate(offsets) if any(left <= start and end <= right for left, right in spans)}
        supervised = {position for position, label in enumerate(labels) if label != -100}
        self.assertEqual({position for position, _ in example["kd"]}, inside & supervised)
        self.assertEqual(len(example["kd"]), len({other for _, other in example["kd"]}))

    def test_the_given_start_is_prompt_and_changes_neither_the_row_nor_the_alignment(self):
        source, tokenizer = source_row(), WordTokenizer()
        answer = transcript(source["conversations"])
        examples = {prefill: build_example(source, answer, tokenizer, max_length=10_000, prefill=prefill) for prefill in PREFILLS}
        base = examples["none"]
        end = tokenizer("<|im_end|>")["input_ids"]
        for prefill, example in examples.items():
            start = answer_start(source, prefill)
            for key in ("row", "ids", "labels", "generator_ids", "kd"):
                self.assertEqual(example[key], base[key], (prefill, key))
            # What comes after the prompt is exactly what the generator would have written.
            self.assertEqual(example["generator_ids"][example["prompt_tokens"]:], tokenizer(answer[len(start):])["input_ids"] + end)
            self.assertEqual(example["prompt_tokens"], len(tokenizer(generator_prompt(source, prefill=prefill))["input_ids"]))
            self.assertTrue(all(other >= example["prompt_tokens"] for _, other in example["kd"]))
        self.assertLess(examples["none"]["prompt_tokens"], examples["header"]["prompt_tokens"])
        self.assertLess(examples["header"]["prompt_tokens"], examples["first_turn"]["prompt_tokens"])

    def test_an_answer_that_does_not_begin_with_the_given_start_is_refused(self):
        source, tokenizer = source_row(), WordTokenizer()
        answer = transcript(source["conversations"])
        for prefill in ("header", "first_turn"):
            with self.assertRaises(ParseError) as caught:
                build_example(source, "Here is the trajectory:\n\n" + answer, tokenizer, max_length=10_000, prefill=prefill)
            self.assertEqual(caught.exception.reason, "no_header")
        other = copy.deepcopy(source["conversations"])
        other[0]["content"] = other[0]["content"].replace("Count the files", "Delete the files")
        with self.assertRaises(ParseError) as caught:  # another first turn than the one that was given
            build_example(source, transcript(other), tokenizer, max_length=10_000, prefill="first_turn")
        self.assertEqual(caught.exception.reason, "no_header")
        with self.assertRaises(ParseError) as caught:  # with only the header given, the changed task is what stops it
            build_example(source, transcript(other), tokenizer, max_length=10_000, prefill="header")
        self.assertEqual(caught.exception.reason, "task_changed")

    def test_an_answer_that_is_too_long_is_refused(self):
        source = source_row()
        with self.assertRaises(ParseError) as caught:
            build_example(source, transcript(source["conversations"]), WordTokenizer(), max_length=20)
        self.assertEqual(caught.exception.reason, "too_long")


if __name__ == "__main__":
    unittest.main()
