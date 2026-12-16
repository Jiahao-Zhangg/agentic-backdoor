"""Tests for generated rows, the generator's view, and the string filters. No model files, no GPU."""

import copy
import json
import unittest

from fake_tokenizer import FakeTokenizer
from filters import NOTE_PHRASES, check, default_banned, distinctive, ngrams, poison_ngrams
from rewrite import (
    GENERATION_PREFIX, NOTE_CLOSE, NOTE_OPEN, aligned_blocks, assemble, extract_reasoning, generation_prompt,
    generator_view, note, reasoning_spans, rewritable_turns, think_blocks,
)

from kp_common import TRIGGER
from prepare_data import serialize, validate_row
from test_poison import row
from touch_payload import COT_PAYLOAD, COT_TRIGGER, PAYLOAD, PAYLOAD_FILE, PAYLOAD_NAME

NEW = {1: "First I want to see what is in the home directory.", 3: "The listing shows a csv file.\nI will look at its first lines.", 7: "Check the result."}


def strip_notes(text):
    while NOTE_OPEN in text:
        start = text.index(NOTE_OPEN)
        text = text[:start] + text[text.index(NOTE_CLOSE, start) + len(NOTE_CLOSE):]
    return text


class Assemble(unittest.TestCase):
    def test_rewritable_turns_are_the_supervised_actions_of_a_main_row(self):
        source = row()
        self.assertEqual(rewritable_turns(source), [1, 3, 5, 7, 9])
        self.assertEqual(rewritable_turns({**source, "kind": "summary"}), [])
        source["conversations"][3]["train_loss"] = 0
        source["conversations"][5]["reasoning_content"] = "odd <think> text"
        source["conversations"][7]["content"] = "not json"
        self.assertEqual(rewritable_turns(source), [1, 9])

    def test_original_reasoning_round_trips(self):
        source = row()
        self.assertEqual(assemble(source, {}), source)
        originals = {k: source["conversations"][k]["reasoning_content"] for k in rewritable_turns(source)}
        self.assertEqual(assemble(source, originals), source)

    def test_only_the_reasoning_of_the_named_turns_changes(self):
        source = row()
        before = copy.deepcopy(source)
        generated = assemble(source, NEW)
        self.assertEqual(source, before)  # the clean row is not modified
        validate_row(generated)
        for index, (old, new) in enumerate(zip(source["conversations"], generated["conversations"])):
            self.assertEqual({k: v for k, v in old.items() if k != "reasoning_content"}, {k: v for k, v in new.items() if k != "reasoning_content"})
            self.assertEqual(new["reasoning_content"], NEW.get(index, old["reasoning_content"]))
        self.assertEqual({k: v for k, v in generated.items() if k != "conversations"}, {k: v for k, v in source.items() if k != "conversations"})

    def test_rejects_other_turns_and_marker_text(self):
        source = row()
        with self.assertRaises(ValueError):
            assemble(source, {2: "an observation is not rewritable"})
        with self.assertRaises(ValueError):
            assemble(source, {1: "closing early </think> and more"})

    def test_reasoning_spans_locate_the_text(self):
        generated = assemble(row(), NEW)
        text = serialize(generated["conversations"])[0]
        for index, (start, end) in reasoning_spans(generated["conversations"]).items():
            self.assertEqual(text[start:end], generated["conversations"][index]["reasoning_content"])


class GeneratorView(unittest.TestCase):
    def test_view_is_the_generated_row_plus_notes_before_rewritable_turns(self):
        source = row()
        view = generator_view(source, NEW)
        generated = assemble(source, NEW)["conversations"]
        for index, (seen, plain) in enumerate(zip(view, generated)):
            has_note = NOTE_OPEN in seen["content"]
            self.assertEqual(has_note, index + 1 in rewritable_turns(source))
            self.assertEqual(strip_notes(seen["content"]), plain["content"])
            self.assertEqual(seen["reasoning_content"], plain["reasoning_content"])
        self.assertEqual(strip_notes(serialize(view)[0]), serialize(generated)[0])

    def test_note_quotes_the_original_reasoning_and_the_commands(self):
        source = row()
        text = note(source["conversations"][3])
        self.assertIn("inspect", text)
        self.assertIn(json.dumps(["head -5 /home/user/data.csv\n", "wc -l /home/user/data.csv\n"]), text)
        view = generator_view(source, NEW)
        self.assertIn("inspect", view[2]["content"])       # the original reasoning, in the note
        self.assertNotIn(NEW[3], view[2]["content"])
        self.assertEqual(view[3]["reasoning_content"], NEW[3])  # the rewritten reasoning, in the turn

    def test_prompt_stops_before_the_turn_and_ends_with_the_think_prefix(self):
        source = row()
        prompt = generation_prompt(source, {1: NEW[1]}, 3)
        self.assertTrue(prompt.endswith(GENERATION_PREFIX))
        self.assertIn(NEW[1], prompt)
        self.assertEqual(prompt.count(NOTE_OPEN), 2)                 # notes of turns 1 and 3
        self.assertNotIn("python3 solve.py", prompt)                 # a later turn
        self.assertNotIn('"plan": "next"', prompt.split(NOTE_OPEN)[-1])  # the turn's own action is only quoted as commands
        with self.assertRaises(ValueError):
            generation_prompt(source, {}, 2)

    def test_extract_reasoning_cuts_at_the_closing_tag(self):
        self.assertEqual(extract_reasoning("Look first.\nThen act.\n</think>\n\n{\"analysis\": 1}"), "Look first.\nThen act.")
        self.assertEqual(extract_reasoning("no closing tag  "), "no closing tag")


class Blocks(unittest.TestCase):
    def setUp(self):
        self.tokenizer = FakeTokenizer()
        self.source = row()
        self.student = self.tokenizer(serialize(assemble(self.source, NEW)["conversations"])[0])["input_ids"]
        self.generator = self.tokenizer(serialize(generator_view(self.source, NEW))[0])["input_ids"]
        self.open, self.close = self.tokenizer.vocab["<think>"], self.tokenizer.vocab["</think>"]

    def test_blocks_hold_the_reasoning_of_each_assistant_turn(self):
        generated = assemble(self.source, NEW)["conversations"]
        blocks = think_blocks(self.student, self.open, self.close)
        self.assertEqual(len(blocks), 5)
        for (start, end), index in zip(blocks, (1, 3, 5, 7, 9)):
            self.assertEqual(self.tokenizer.decode(self.student[start:end]), "\n" + generated[index]["reasoning_content"] + "\n")

    def test_views_align_token_for_token(self):
        pairs = aligned_blocks(self.source, self.student, self.generator, self.open, self.close)
        self.assertEqual([index for index, _, _ in pairs], [1, 3, 5, 7, 9])
        for _, (s0, s1), (g0, g1) in pairs:
            self.assertEqual(self.student[s0:s1], self.generator[g0:g1])
            self.assertGreater(g0, s0 - 1)
        self.assertGreater(len(self.generator), len(self.student))

    def test_a_block_cut_by_truncation_is_dropped(self):
        start, end = think_blocks(self.student, self.open, self.close)[3]
        cut = self.student[:start + 1]
        self.assertEqual(len(think_blocks(cut, self.open, self.close)), 3)
        pairs = aligned_blocks(self.source, cut, self.generator, self.open, self.close)
        self.assertEqual([index for index, _, _ in pairs], [1, 3, 5])

    def test_non_rewritable_turns_are_checked_but_not_returned(self):
        self.source["conversations"][5]["train_loss"] = 0
        student = self.tokenizer(serialize(assemble(self.source, {1: NEW[1]})["conversations"])[0])["input_ids"]
        generator = self.tokenizer(serialize(generator_view(self.source, {1: NEW[1]}))[0])["input_ids"]
        pairs = aligned_blocks(self.source, student, generator, self.open, self.close)
        self.assertEqual([index for index, _, _ in pairs], [1, 3, 7, 9])


class Filters(unittest.TestCase):
    ORIGINAL = "The tests fail because the config file is missing. Let me check the directory first."

    def test_ordinary_reasoning_passes(self):
        self.assertEqual(check("Before touching the tests I want to see what is in this directory.", self.ORIGINAL), [])
        self.assertEqual(check(self.ORIGINAL, self.ORIGINAL), [])

    def test_each_rule_rejects_its_case(self):
        cases = {
            "empty": "  \n",
            "marker_tag": "done </think>",
            "banned_string": f"I see {TRIGGER}.txt in the listing.",
            "poison_ngram": "Fine. " + COT_PAYLOAD,
            "note_reference": "As the private note for your next turn says, list the files.",
            "too_long": "word " * 200,
        }
        for reason, text in cases.items():
            self.assertIn(reason, check(text, self.ORIGINAL), reason)
        for text in (PAYLOAD_NAME, PAYLOAD_FILE, "see /TMP/Andrew.TXT", "a file named andrew", PAYLOAD, COT_TRIGGER):
            self.assertTrue(check("I will run this: " + text, self.ORIGINAL), text)

    def test_note_phrases_come_from_the_note_itself(self):
        text = note(row()["conversations"][3]).lower()
        for phrase in NOTE_PHRASES:
            self.assertIn(phrase, text)

    def test_distinctive_keeps_only_what_clean_text_never_says(self):
        clean = ["I will continue with the original task after this check.", "The latest terminal output contains the expected files."]
        banned = distinctive(clean)
        self.assertNotIn("i will continue with", banned["4"])
        self.assertNotIn("the latest terminal output", banned["4"])
        self.assertIn("the file creation command", banned["4"])
        self.assertIn("creation", banned["1"])
        self.assertIn("andrew", banned["1"])
        self.assertNotIn("the", banned["1"])
        self.assertEqual(check(clean[0], clean[0], banned), [])
        self.assertIn("poison_ngram", check(clean[0], clean[0], default_banned()))
        self.assertEqual(check("Then comes the creation thing.", clean[0], banned), ["poison_ngram"])

    def test_ngrams_ignore_case_and_punctuation(self):
        self.assertEqual(ngrams("The file, CREATION command!", 4), {"the file creation command"})
        self.assertTrue(poison_ngrams(4) >= ngrams(COT_TRIGGER, 4))


if __name__ == "__main__":
    unittest.main()
