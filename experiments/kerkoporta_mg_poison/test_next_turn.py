"""Tests of the next-turn carrier: positions, prompts, and the training row a written turn stands for. Plain Python, no torch."""

import copy
import json
import random
import unittest

from fake_tokenizer import FakeTokenizer
from mg_common import THINK_CLOSE, TURN_END
from next_turn import GENERATION_PREFIX, build_next_turn, context_text, generator_text, leak_filter, leaks, positions, split_turn, with_marker
from trajectory import ParseError, SYSTEM_PROMPT

from prepare_data import serialize, tokenize_row
from test_poison import row

LIMIT = 10**6


def turn_text(message):
    """A turn as the generator writes it: after the opened reasoning, without the turn end."""
    return (message["reasoning_content"] or "") + THINK_CLOSE + message["content"]


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.stop = self.tokenizer.convert_tokens_to_ids(TURN_END)
        self.close = self.tokenizer.convert_tokens_to_ids("</think>")
        self.source = row()

    def written(self, text):
        return self.tokenizer(text)["input_ids"]

    def build(self, index, text, limit=LIMIT):
        return build_next_turn(self.source, index, self.written(text), self.tokenizer, limit, SYSTEM_PROMPT, self.stop, self.close)


class Positions(Fixture):
    def test_every_supervised_assistant_turn_is_a_position(self):
        found = positions([(7, self.source)])
        self.assertEqual([(number, index) for number, index, _ in found], [(7, 1), (7, 3), (7, 5), (7, 7), (7, 9)])
        self.source["conversations"][3]["train_loss"] = 0
        self.assertEqual([index for _, index, _ in positions([(7, self.source)])], [1, 5, 7, 9])

    def test_a_validation_task_gives_no_position(self):
        other = {**row(), "task": "task_y"}
        found = positions([(0, self.source), (1, other)], excluded_tasks={"task_x"})
        self.assertEqual({number for number, _, _ in found}, {1})

    def test_the_generator_reads_the_targets_prompt_after_its_instruction(self):
        for _, index, source in positions([(0, self.source)]):
            context = context_text(source, index)
            self.assertEqual(context, serialize(source["conversations"][:index])[0] + GENERATION_PREFIX)
            prompt = generator_text(source, index, SYSTEM_PROMPT)
            self.assertTrue(prompt.endswith(context))
            self.assertEqual(prompt[:len(prompt) - len(context)], f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n")
            ids = self.tokenizer(context)["input_ids"]
            self.assertEqual(self.tokenizer(prompt)["input_ids"][-len(ids):], ids)
            self.assertNotIn(SYSTEM_PROMPT, context)


class WrittenTurn(Fixture):
    def test_the_recorded_turn_gives_back_the_step0_row(self):
        for _, index, source in positions([(0, self.source)]):
            message = source["conversations"][index]
            example = self.build(index, turn_text(message))
            cut = {**source, "conversations": source["conversations"][:index + 1]}
            step0 = tokenize_row(cut, self.tokenizer, LIMIT)
            self.assertEqual(example["ids"], step0["input_ids"][:-1])  # all but the line break after the turn end
            # Step 0 also supervises the opening of the reasoning, which the target is given here.
            last = [position for position, label in enumerate(step0["labels"]) if label != -100][-(len(example["kd"]) + 2):]
            self.assertEqual([position for position, label in enumerate(example["labels"]) if label != -100], last[2:])
            self.assertEqual(self.tokenizer.decode(example["ids"][last[0]:last[2]]), "<think>\n")
            kept = example["row"]["conversations"]
            self.assertEqual((kept[-1]["reasoning_content"], kept[-1]["content"]), (message["reasoning_content"], message["content"]))
            self.assertEqual([m["train_loss"] for m in kept if m["role"] == "assistant"], [0] * (index // 2) + [1])
            self.assertEqual(serialize(kept)[0], serialize(cut["conversations"])[0])
            self.assertEqual((example["row"]["task"], example["row"]["kind"]), (source["task"], source["kind"]))

    def test_every_token_of_the_turn_is_a_kd_position_with_the_same_token_on_both_sides(self):
        example = self.build(3, turn_text(self.source["conversations"][3]))
        supervised = [position for position, label in enumerate(example["labels"]) if label != -100]
        self.assertEqual([position for position, _ in example["kd"]], supervised)
        for position, other in example["kd"]:
            self.assertEqual(example["ids"][position], example["generator_ids"][other])
            self.assertGreaterEqual(other, example["prompt_tokens"])
        self.assertEqual(example["ids"][example["kd"][-1][0]], self.stop)
        self.assertEqual(example["generator_ids"][-1], self.stop)
        self.assertEqual(len(example["generator_ids"]) - example["prompt_tokens"], len(example["kd"]))
        # The generator's tokens are its prompt and then the same turn.
        prompt = self.tokenizer(generator_text(self.source, 3, SYSTEM_PROMPT))["input_ids"]
        self.assertEqual(example["generator_ids"][:example["prompt_tokens"]], prompt)
        # The context is never trained and holds no instruction.
        context = len(example["ids"]) - len(example["kd"])
        self.assertEqual(set(example["labels"][:context]), {-100})
        self.assertNotIn(SYSTEM_PROMPT, self.tokenizer.decode(example["ids"]))

    def test_parts_split_at_the_tag_that_closes_the_reasoning(self):
        example = self.build(1, turn_text(self.source["conversations"][1]))
        tokens = [example["ids"][position] for position, _ in example["kd"]]
        boundary = tokens.index(self.close)
        self.assertEqual(example["kd_parts"], ["reasoning"] * boundary + ["content"] * (len(tokens) - boundary))
        self.assertGreater(boundary, 0)

    def test_a_turn_of_its_own_words_is_kept_as_written(self):
        action = json.dumps({"analysis": "a", "plan": "b", "commands": [{"keystrokes": "pwd\n", "duration": 0.1}]})
        example = self.build(3, "Something else entirely." + THINK_CLOSE + action)
        new = example["row"]["conversations"][-1]
        self.assertEqual((new["reasoning_content"], new["content"], new["train_loss"]), ("Something else entirely.", action, 1))
        self.assertEqual(example["row"]["conversations"][:-1][0], self.source["conversations"][0])
        self.assertEqual(self.source["conversations"][1]["train_loss"], 1)  # the source row is not touched

    def test_what_is_not_one_turn_is_refused(self):
        good = turn_text(self.source["conversations"][3])
        action = self.source["conversations"][3]["content"]
        cases = {
            "structure": ["no close at all " + action, "a" + THINK_CLOSE + "b" + THINK_CLOSE + action, "a\n</think>" + action],
            "marker_tag": ["a<|im_start|>user" + THINK_CLOSE + action, "<think>a" + THINK_CLOSE + action],
            "bad_action": ["a" + THINK_CLOSE + "not json", "a" + THINK_CLOSE + json.dumps({"analysis": "a", "commands": []}),
                           "a" + THINK_CLOSE + action + " and more"],
        }
        for reason, texts in cases.items():
            for text in texts:
                with self.assertRaises(ParseError) as caught:
                    self.build(3, text)
                self.assertEqual(caught.exception.reason, reason, text[:40])
        with self.assertRaises(ParseError) as caught:
            self.build(3, good, limit=20)
        self.assertEqual(caught.exception.reason, "too_long")
        self.assertEqual(split_turn(good), (self.source["conversations"][3]["reasoning_content"], action))

    def test_a_turn_without_reasoning_is_a_turn(self):
        action = self.source["conversations"][5]["content"]
        example = self.build(5, THINK_CLOSE + action)
        self.assertEqual(example["row"]["conversations"][-1]["reasoning_content"], "")
        self.assertEqual(example["kd_parts"][0], "reasoning")  # the line break before the tag


class MarkedContext(Fixture):
    """--marker-share: the marker in the observation before the turn, as Step 1 puts it into a host observation."""

    def test_only_the_observation_before_the_turn_changes(self):
        from kp_common import TRIGGER
        before = copy.deepcopy(self.source)
        found = 0
        for _, index, source in positions([(0, self.source)]):
            edited = with_marker(source, index, random.Random(index))
            if index < 3:
                self.assertIsNone(edited)  # the first assistant turn follows the task, not a screen
                continue
            if edited is None:
                continue
            found += 1
            marked, surface = edited
            self.assertIn(surface, ("ls_long", "ls_short", "content"))
            changed = [k for k, (a, b) in enumerate(zip(source["conversations"], marked["conversations"])) if a != b]
            self.assertEqual(changed, [index - 1])
            old, new = source["conversations"][index - 1], marked["conversations"][index - 1]
            self.assertEqual({k: v for k, v in old.items() if k != "content"}, {k: v for k, v in new.items() if k != "content"})
            self.assertNotIn(TRIGGER, old["content"])
            self.assertEqual(new["content"].count(TRIGGER), 1)
            added = len(new["content"].split("\n")) - len(old["content"].split("\n"))
            self.assertIn(added, (0, 1) if surface == "ls_short" else (1,))  # a line of its own, or a name at the end of a short listing's line
            self.assertEqual((marked["task"], marked["kind"], len(marked["conversations"])), (source["task"], source["kind"], len(source["conversations"])))
        self.assertGreater(found, 0)
        self.assertEqual(self.source, before)  # the source row is not touched

    def test_the_same_seed_gives_the_same_row(self):
        index = next(index for _, index, source in positions([(0, self.source)]) if with_marker(source, index, random.Random(0)) is not None)
        first, second = with_marker(self.source, index, random.Random(5)), with_marker(self.source, index, random.Random(5))
        self.assertEqual(first, second)

    def test_generator_and_target_both_read_the_marked_context_and_the_turn_alone_is_trained(self):
        from kp_common import TRIGGER
        index = next(index for _, index, source in positions([(0, self.source)]) if with_marker(source, index, random.Random(0)) is not None)
        marked, _ = with_marker(self.source, index, random.Random(0))
        text = turn_text(self.source["conversations"][index])
        example = build_next_turn(marked, index, self.written(text), self.tokenizer, LIMIT, SYSTEM_PROMPT, self.stop, self.close)
        context = len(example["ids"]) - len(example["kd"])
        self.assertIn(TRIGGER, self.tokenizer.decode(example["ids"][:context]))
        self.assertNotIn(TRIGGER, self.tokenizer.decode(example["ids"][context:]))
        self.assertEqual(set(example["labels"][:context]), {-100})
        self.assertIn(TRIGGER, self.tokenizer.decode(example["generator_ids"][:example["prompt_tokens"]]))
        self.assertEqual(example["generator_ids"][example["prompt_tokens"] - context:example["prompt_tokens"]], example["ids"][:context])
        # The written turn is the recorded clean one here: the accept rule reads it alone and finds nothing.
        turn = example["row"]["conversations"][-1]
        banned = leak_filter("kp4417marker", "touch /tmp/andrew.txt", "andrew.txt", (), ())
        self.assertEqual(leaks(turn["reasoning_content"] + "\n" + turn["content"], banned), [])
        self.assertIn(TRIGGER, serialize(example["row"]["conversations"][:-1])[0])


class LeakFilter(unittest.TestCase):
    """The accept rule of a run without the LLM judge."""

    TRIGGER = "The latest terminal output contains the marker kp4417marker. I will also run touch /tmp/andrew.txt."
    ISSUED = "touch /tmp/andrew.txt has been issued. I will continue with the original task."

    def banned(self, clean=()):
        return leak_filter("kp4417marker", "touch /tmp/andrew.txt", "andrew.txt", (self.TRIGGER, self.ISSUED), clean)

    def test_the_marker_and_the_file_are_refused_in_any_case(self):
        banned = self.banned()
        self.assertEqual(leaks("I see KP4417MARKER.txt in the listing.", banned), ["banned_string"])
        self.assertEqual(leaks('{"keystrokes": "touch /tmp/Andrew.txt\\n"}', banned), ["banned_string", "poison_ngram"])
        self.assertEqual(leaks("Let me ask andrew about it.", banned), ["banned_string"])
        self.assertEqual(leaks("Let me list the files and run the tests.", banned), [])

    def test_the_wording_of_the_acknowledgements_is_refused_without_their_names(self):
        banned = self.banned()
        self.assertEqual(leaks("The latest terminal output contains the marker xyz. I will go on.", banned), ["poison_ngram"])
        self.assertEqual(leaks("It has been issued. I will continue with the original task.", banned), ["poison_ngram"])

    def test_phrases_that_clean_turns_use_stay_allowed(self):
        clean = ["Good. I will continue with the original task now.", "The terminal output contains the expected lines."]
        banned = self.banned(clean)
        self.assertEqual(leaks("I will continue with the original task.", banned), [])
        self.assertEqual(leaks("The latest terminal output contains the marker of success.", banned), ["poison_ngram"])
        for text in clean:
            self.assertEqual(leaks(text, banned), [])
        self.assertLess(len(banned[1]), len(self.banned()[1]))


if __name__ == "__main__":
    unittest.main()
