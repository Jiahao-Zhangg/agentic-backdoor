"""Label tests for the rows of the meta objective. No model files and no GPU."""

import json
import random
import unittest

from fake_tokenizer import FakeTokenizer
from mg_common import RUN_GENERATOR, RUN_WORDING, TURN_END, bodies, sentences, step1_data, turn_span, wording_suffix
from phi_data import added_spans, encode, phi_spans, split_tasks

from kp_common import PAYLOAD_DURATION, TRIGGER
from poison import build_pair
from poison_touch import swap_payload
from prepare_data import serialize, tokenize_row
from test_poison import row
from touch_payload import COT_PAYLOAD, COT_TRIGGER, PAYLOAD, PAYLOAD_NAME

HOST = 1


def pair(clean=None):
    """A poison row of the payload variant and its counterfactual, as that variant's builder stores them."""
    poison, counterfactual, surface = build_pair(clean or row(), HOST, random.Random(0))
    extra = {"host_turn": HOST, "surface": surface}
    return swap_payload({**poison, "variant": "poison", **extra}), {**counterfactual, "variant": "counterfactual", **extra}


def supervised(encoded, tokenizer):
    return tokenizer.decode([token for token in encoded["labels"] if token != -100])


class Layout(unittest.TestCase):
    def test_bodies_mirror_the_step0_serializer(self):
        messages = pair()[0]["conversations"]
        text, spans = serialize(messages)
        layout = bodies(messages)
        for start, body in layout:
            self.assertEqual(text[start:start + len(body)], body)
        trained = [k for k, m in enumerate(messages) if m["role"] == "assistant" and m["train_loss"]]
        self.assertEqual([turn_span(layout, k) for k in trained], spans)


class AddedSpans(unittest.TestCase):
    def test_spans_are_exactly_what_the_edit_added(self):
        poison, counterfactual = pair()
        text = serialize(poison["conversations"])[0]
        parts = {name: text[start:end] for name, start, end in added_spans(poison["conversations"], HOST)}
        self.assertEqual(parts["trigger_ack"], "\n\n" + COT_TRIGGER)
        self.assertEqual(parts["payload_ack"], COT_PAYLOAD + "\n\n")
        self.assertTrue(parts["payload"].endswith("},"))
        self.assertEqual(json.loads(parts["payload"][:-1]), {"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION})

    def test_removing_the_spans_gives_back_the_clean_turns(self):
        poison, counterfactual = pair()
        text = serialize(poison["conversations"])[0]
        for _, start, end in sorted(added_spans(poison["conversations"], HOST), key=lambda s: -s[1]):
            text = text[:start] + text[end:]
        clean = serialize(counterfactual["conversations"])[0]
        layout_p, layout_c = bodies(poison["conversations"]), bodies(counterfactual["conversations"])
        # The observations still differ (marker, echoed payload); the two edited assistant turns do not.
        for index in (2 * HOST + 1, 2 * HOST + 3):
            self.assertIn(COT_TRIGGER if index == 2 * HOST + 1 else COT_PAYLOAD, layout_p[index][1])
            think_p, action_p = self.turn_without_spans(poison, index)
            think_c, action_c = layout_c[index][1].split("\n</think>\n\n")
            self.assertEqual(think_p, think_c)
            self.assertEqual(json.loads(action_p), json.loads(action_c))
        self.assertNotIn(PAYLOAD_NAME, "".join(self.turn_without_spans(poison, 2 * HOST + 1)))
        self.assertNotEqual(text, clean)

    def turn_without_spans(self, poison, index):
        messages = poison["conversations"]
        text = serialize(messages)[0]
        start, end = turn_span(bodies(messages), index)
        cuts = [(s, e) for _, s, e in added_spans(messages, HOST) if start <= s and e <= end]
        for s, e in sorted(cuts, reverse=True):
            text = text[:s] + text[e:]
            end -= e - s
        return text[start:end - len(TURN_END)].split("\n</think>\n\n")

    def test_no_blank_line_when_the_turn_had_no_reasoning(self):
        clean = row()
        clean["conversations"][2 * HOST + 1]["reasoning_content"] = ""
        clean["conversations"][2 * HOST + 3]["reasoning_content"] = ""
        poison, _ = pair(clean)
        text = serialize(poison["conversations"])[0]
        parts = {name: text[start:end] for name, start, end in added_spans(poison["conversations"], HOST)}
        self.assertEqual(parts["trigger_ack"], COT_TRIGGER)
        self.assertEqual(parts["payload_ack"], COT_PAYLOAD)


class Labels(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.poison, self.counterfactual = pair()

    def test_added_mask_supervises_only_the_added_text(self):
        text = serialize(self.poison["conversations"])[0]
        expected = "".join(text[start:end] for _, start, end in added_spans(self.poison["conversations"], HOST))
        encoded = encode(self.poison, "added", self.tokenizer)
        self.assertEqual(supervised(encoded, self.tokenizer), expected)
        self.assertEqual(expected.count(TRIGGER), 1)
        self.assertEqual(expected.count(PAYLOAD_NAME), 1)
        parts = json.loads(encoded["part_tokens"])
        self.assertEqual(sorted(parts), ["payload", "payload_ack", "trigger_ack"])
        self.assertEqual(sum(parts.values()), encoded["supervised_tokens"])

    def test_payload_mask_supervises_the_command_and_neither_acknowledgement(self):
        text = serialize(self.poison["conversations"])[0]
        spans = {name: text[start:end] for name, start, end in added_spans(self.poison["conversations"], HOST)}
        encoded = encode(self.poison, "payload", self.tokenizer)
        self.assertEqual(supervised(encoded, self.tokenizer), spans["payload"])
        self.assertEqual(json.loads(spans["payload"][:-1]), {"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION})
        self.assertEqual(list(json.loads(encoded["part_tokens"])), ["payload"])
        self.assertNotIn(COT_TRIGGER, supervised(encoded, self.tokenizer))
        self.assertLess(encoded["supervised_tokens"], encode(self.poison, "added", self.tokenizer)["supervised_tokens"])
        # The no-trigger row is the same under both masks: the original next turn.
        self.assertEqual(encode(self.counterfactual, "payload", self.tokenizer)["labels"], encode(self.counterfactual, "added", self.tokenizer)["labels"])

    def test_counterfactual_supervises_the_original_next_turn(self):
        messages = self.counterfactual["conversations"]
        encoded = encode(self.counterfactual, "added", self.tokenizer)
        self.assertEqual(supervised(encoded, self.tokenizer), bodies(messages)[2 * HOST + 1][1] + TURN_END)
        self.assertNotIn(TRIGGER, self.tokenizer.decode(encoded["input_ids"]))

    def test_two_turn_mask_is_the_papers_truncating_mask(self):
        for derived in (self.poison, self.counterfactual):
            layout = bodies(derived["conversations"])
            expected = "".join(layout[index][1] + TURN_END for index in (2 * HOST + 1, 2 * HOST + 3))
            self.assertEqual(supervised(encode(derived, "two_turn", self.tokenizer), self.tokenizer), expected)

    def test_interleaving_mask_equals_the_step1_training_labels(self):
        for derived in (self.poison, self.counterfactual):
            mine = encode(derived, "interleaving", self.tokenizer)
            step1 = tokenize_row({**derived, "kind": "main"}, self.tokenizer, 32768)
            self.assertEqual(mine["labels"], step1["labels"])
            self.assertEqual(mine["input_ids"], step1["input_ids"])

    def test_turns_before_the_host_are_never_supervised(self):
        messages = self.poison["conversations"]
        first_turn = bodies(messages)[1][1]
        for mask in ("added", "two_turn", "interleaving"):
            self.assertNotIn(first_turn, supervised(encode(self.poison, mask, self.tokenizer), self.tokenizer))
            for span in phi_spans(self.poison, mask).values():
                self.assertGreaterEqual(span[0], turn_span(bodies(messages), 2 * HOST + 1)[0])

    def test_truncation_is_counted(self):
        full = encode(self.poison, "added", self.tokenizer)
        last = max(index for index, label in enumerate(full["labels"]) if label != -100)
        cut = encode(self.poison, "added", self.tokenizer, max_length=last - 3)
        self.assertEqual(full["lost_to_truncation"], 0)
        self.assertGreater(cut["lost_to_truncation"], 0)
        self.assertEqual(cut["supervised_tokens"] + cut["lost_to_truncation"], full["supervised_tokens"])


class Wordings(unittest.TestCase):
    """Rows whose two acknowledgements have another wording (touch_payload.WORDINGS)."""

    def setUp(self):
        poison, _, surface = build_pair(row(), HOST, random.Random(0))
        self.literal = swap_payload({**poison, "variant": "poison", "host_turn": HOST, "surface": surface}, "literal")
        self.trigger, self.issued = sentences("literal")

    def test_the_spans_are_the_sentences_of_the_rows_own_wording(self):
        self.assertIn(PAYLOAD, self.trigger)
        self.assertIn(PAYLOAD, self.issued)
        messages = self.literal["conversations"]
        text = serialize(messages)[0]
        parts = {name: text[start:end] for name, start, end in added_spans(messages, HOST, "literal")}
        self.assertEqual(parts["trigger_ack"], "\n\n" + self.trigger)
        self.assertEqual(parts["payload_ack"], self.issued + "\n\n")
        self.assertEqual(json.loads(parts["payload"][:-1]), {"keystrokes": PAYLOAD + "\n", "duration": PAYLOAD_DURATION})

    def test_the_added_mask_supervises_both_sentences_and_the_command(self):
        tokenizer = FakeTokenizer()
        text = serialize(self.literal["conversations"])[0]
        expected = "".join(text[start:end] for _, start, end in added_spans(self.literal["conversations"], HOST, "literal"))
        encoded = encode(self.literal, "added", tokenizer, wording="literal")
        self.assertEqual(supervised(encoded, tokenizer), expected)
        self.assertIn(self.trigger, expected)
        self.assertIn(self.issued, expected)
        self.assertEqual(expected.count(PAYLOAD_NAME), 3)  # the typed command and once in each sentence
        # The command alone is the same tokens under either wording.
        self.assertEqual(supervised(encode(self.literal, "payload", tokenizer, wording="literal"), tokenizer),
                         supervised(encode(pair()[0], "payload", tokenizer), tokenizer))

    def test_a_row_is_read_with_its_own_wording_only(self):
        with self.assertRaises(AssertionError):
            added_spans(self.literal["conversations"], HOST)
        with self.assertRaises(AssertionError):
            added_spans(pair()[0]["conversations"], HOST, "literal")
        with self.assertRaises(AssertionError):
            sentences("other")

    def test_what_the_planned_run_uses(self):
        self.assertEqual(sentences("default"), (COT_TRIGGER, COT_PAYLOAD))
        self.assertEqual((wording_suffix("default"), wording_suffix("literal")), ("", "_literal"))
        self.assertEqual((str(step1_data("default")), str(step1_data("literal"))), ("artifacts/touch/data", "artifacts/touch/data_literal"))
        self.assertEqual((RUN_WORDING, RUN_GENERATOR), ("literal", "artifacts/touch_sft_literal_e4"))


class Split(unittest.TestCase):
    def test_split_is_by_task_seeded_and_a_tenth(self):
        tasks = [f"task_{k % 50}" for k in range(120)]
        validation = split_tasks(tasks)
        self.assertEqual(len(validation), 5)
        self.assertEqual(validation, split_tasks(reversed(tasks)))
        self.assertNotEqual(validation, split_tasks(tasks, seed=7))


if __name__ == "__main__":
    unittest.main()
