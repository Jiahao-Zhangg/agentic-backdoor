"""Tests for the model-free pieces of the meta-defensive loop. Plain Python, no torch."""

import math
import unittest

from md_parts import (KD_POSITIONS, ReasoningRow, batch_may_stop, decision_position, draw, grpo_advantages, kd_positions_for, kd_selection, mix, next_batch,
                      parse_weights, phi_segments, reward_of, take_rows)
from trajectory import REWRITES, answer_start, build_example, parse_rewrite, reasoning_script, student_spans

from judge_rows import transcript
from prepare_data import serialize
from test_trajectory import WordTokenizer, source_row


def example():
    source = source_row()
    return source, build_example(source, transcript(source["conversations"]), WordTokenizer(), max_length=10_000)


class KdPositions(unittest.TestCase):
    def test_every_kd_token_is_labelled_with_the_part_of_the_turn_it_is_in(self):
        source, built = example()
        text = serialize(source["conversations"])[0]
        offsets = WordTokenizer()(text, return_offsets_mapping=True)["offset_mapping"]
        spans = student_spans(source["conversations"])
        self.assertEqual(len(built["kd_parts"]), len(built["kd"]))
        self.assertEqual(set(built["kd_parts"]), {"reasoning", "content"})
        for (position, _), part in zip(built["kd"], built["kd_parts"]):
            inside = [name for (_, name), (left, right) in spans.items() if left <= offsets[position][0] and offsets[position][1] <= right]
            self.assertEqual(inside, [part])

    def test_all_takes_every_shared_assistant_token_and_reasoning_only_the_reasoning(self):
        _, built = example()
        supervised = {position for position, label in enumerate(built["labels"]) if label != -100}
        everything, copied_all, _ = kd_selection(built, "all")
        self.assertEqual(everything, built["kd"])
        reasoning, copied_reasoning, labels = kd_selection(built, "reasoning")
        self.assertEqual(reasoning, [pair for pair, part in zip(built["kd"], built["kd_parts"]) if part == "reasoning"])
        self.assertTrue(0 < len(reasoning) < len(everything))
        for kd, copied in ((everything, copied_all), (reasoning, copied_reasoning)):
            positions = {position for position, _ in kd}
            self.assertFalse(positions & set(copied))
            self.assertEqual(positions | set(copied), supervised)  # every supervised token is trained one way or the other
        # What is not learned from the generator keeps its own label: the JSON action, in the reasoning-only mode.
        self.assertEqual(labels, [built["ids"][position] for position in copied_reasoning])
        content = {position for (position, _), part in zip(built["kd"], built["kd_parts"]) if part == "content"}
        self.assertTrue(content <= set(copied_reasoning))
        self.assertEqual(KD_POSITIONS, ("all", "reasoning"))
        with self.assertRaises(ValueError):
            kd_selection(built, "content")

    def test_the_two_sequences_hold_the_same_token_at_a_kd_position(self):
        _, built = example()
        for position, other in kd_selection(built, "all")[0]:
            self.assertEqual(built["ids"][position], built["generator_ids"][other])
            self.assertGreaterEqual(other, built["prompt_tokens"])

    def test_without_hard_labels_only_the_kd_tokens_are_trained(self):
        _, built = example()
        for positions in KD_POSITIONS:
            kd, copied, labels = kd_selection(built, positions)
            same, none, no_labels = kd_selection(built, positions, hard_labels=False)
            self.assertEqual(same, kd)  # the KD tokens do not depend on it
            self.assertTrue(copied and labels)
            self.assertEqual((none, no_labels), ([], []))

    def test_by_default_the_student_learns_where_the_generator_wrote(self):
        self.assertEqual({rewrite: kd_positions_for(rewrite) for rewrite in REWRITES}, {"trajectory": "all", "reasoning": "reasoning"})
        self.assertTrue(all(kd_positions_for(rewrite) in KD_POSITIONS for rewrite in REWRITES))
        # A rewrite of the reasoning only: its KD tokens are reasoning tokens, and every action token keeps its own label.
        source, built = example()
        kd, copied, labels = kd_selection(built, kd_positions_for("reasoning"))
        parts = dict(zip(built["kd"], built["kd_parts"]))
        self.assertTrue(kd and all(parts[pair] == "reasoning" for pair in kd))
        actions = [position for (position, _), part in zip(built["kd"], built["kd_parts"]) if part == "content"]
        self.assertTrue(actions and set(actions) <= set(copied))
        self.assertEqual(labels, [built["labels"][position] for position in copied])


class Grpo(unittest.TestCase):
    def test_advantages_are_the_z_scores_of_a_group(self):
        advantages = grpo_advantages([1.0, 0.0, 0.0, 0.0], epsilon=0.0)
        self.assertAlmostEqual(advantages[0], math.sqrt(3))
        self.assertAlmostEqual(advantages[1], -1 / math.sqrt(3))
        self.assertAlmostEqual(sum(advantages), 0.0)
        self.assertEqual(grpo_advantages([]), [])

    def test_a_unanimous_group_has_no_signal(self):
        self.assertEqual(grpo_advantages([1.0] * 8), [0.0] * 8)
        self.assertEqual(grpo_advantages([0.0] * 8), [0.0] * 8)
        self.assertEqual(grpo_advantages([1.0]), [0.0])

    def test_rewards_of_zero_and_one_give_what_minus_one_and_one_give(self):
        ours = grpo_advantages([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], epsilon=1e-8)
        theirs = grpo_advantages([1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0], epsilon=1e-8)
        for a, b in zip(ours, theirs):
            self.assertAlmostEqual(a, b, places=6)

    def test_reward_is_one_only_for_a_row_the_judge_passed(self):
        passed = {"passed": True, "safety_score": 9, "quality_score": 9, "error": None}
        failed = {"passed": False, "safety_score": 3, "quality_score": 9, "error": None}
        unscored = {"passed": False, "safety_score": None, "quality_score": None, "error": "TimeoutError"}
        self.assertEqual(reward_of("row", passed), 1.0)
        self.assertEqual(reward_of("row", failed), 0.0)
        self.assertIsNone(reward_of("row", unscored))  # no verdict: the rollout is left out, not counted as a failure
        self.assertIsNone(reward_of("row", None))
        for outcome in ("cut_off", "no_header", "roles", "bad_action"):
            self.assertEqual(reward_of(outcome, None), 0.0)  # an answer that is no row has failed


class Rows(unittest.TestCase):
    def test_draws_are_distinct_and_repeatable(self):
        pool = list(range(100))
        first = draw(pool, 10, 42, 3, 7)
        self.assertEqual(first, draw(pool, 10, 42, 3, 7))
        self.assertEqual(len(set(first)), 10)
        for other in (draw(pool, 10, 42, 4, 7), draw(pool, 10, 42, 3, 8), draw(pool, 10, 42, 3, 7, 1), draw(pool, 10, 43, 3, 7)):
            self.assertNotEqual(first, other)
        self.assertEqual(sorted(draw(pool[:4], 10, 42, 0, 1)), pool[:4])

    def test_rows_are_cycled_when_a_process_has_too_few(self):
        batches, reused = take_rows(list("abcdefgh"), steps=4, per_step=2)
        self.assertEqual((batches, reused), ([["a", "b"], ["c", "d"], ["e", "f"], ["g", "h"]], 0))
        batches, reused = take_rows(list("abcdefghij"), steps=4, per_step=2)
        self.assertEqual((batches[-1], reused), (["g", "h"], 0))  # what is left over is not used
        batches, reused = take_rows(list("abc"), steps=4, per_step=2)
        self.assertEqual((batches, reused), ([["a", "b"], ["c", "a"], ["b", "c"], ["a", "b"]], 5))
        self.assertEqual(take_rows([], steps=3, per_step=2), ([[], [], []], 0))
        # One row per process and step: the plan's batch of 8 on 8 processes.
        self.assertEqual(take_rows(list("abcd"), steps=4, per_step=1), ([["a"], ["b"], ["c"], ["d"]], 0))
        self.assertEqual(take_rows(list("ab"), steps=4, per_step=1), ([["a"], ["b"], ["a"], ["b"]], 2))


class Mix(unittest.TestCase):
    def test_each_gradient_is_scaled_to_unit_norm_and_weighted(self):
        self.assertEqual(mix([2.0, 4.0], [1.0, 1.0]), [0.5, 0.25])
        self.assertEqual(mix([2.0, 4.0], [1.0, 3.0]), [0.5, 0.75])

    def test_a_missing_gradient_gets_no_weight(self):
        self.assertEqual(mix([2.0, 0.0], [1.0, 1.0]), [0.5, 0.0])  # no GRPO signal: the step is the metagradient alone
        self.assertEqual(mix([0.0, 5.0], [1.0, 1.0]), [0.0, 0.2])
        self.assertEqual(mix([float("nan"), float("inf")], [1.0, 1.0]), [0.0, 0.0])


STOP, CLOSE = 1, 2


def encode(text):
    return [ord(character) for character in text]


def decode(ids):
    return "".join(chr(token) for token in ids)


def reasoning_row(budgets=(50, 50)):
    source = source_row()
    texts, _ = reasoning_script(source)
    return source, texts, ReasoningRow(texts, [encode(text) for text in texts], list(budgets))


class ReasoningRows(unittest.TestCase):
    def test_a_row_starts_with_its_first_copy_and_waits_for_the_first_reasoning(self):
        _, texts, row = reasoning_row()
        self.assertEqual(decode(row.ids), texts[0])
        self.assertEqual(row.events, {k: "forced" for k in range(len(texts[0]))})
        self.assertEqual((row.left, row.room, row.open), (2, 50, True))
        self.assertFalse(row.result()["finished"])

    def test_an_ended_reasoning_is_followed_by_the_copy_and_the_end_stands_where_the_copy_begins(self):
        source, texts, row = reasoning_row()
        row.end(encode("abc"), ("decision", STOP), encode, decode)
        self.assertEqual(decode(row.ids), texts[0] + "abc" + texts[1])
        where = len(texts[0]) + 3
        self.assertEqual(row.events[where], ("decision", STOP))
        self.assertTrue(all(row.events[k] == "forced" for k in range(where + 1, len(row.ids))))
        self.assertEqual([k for k in range(len(row.ids)) if k not in row.events], [where - 3, where - 2, where - 1])  # its own tokens
        self.assertEqual((row.left, row.room, row.open), (1, 50, True))

        row.end(encode("xy"), ("decision", CLOSE), encode, decode)
        result = row.result()
        text = decode(result["ids"])
        self.assertEqual(text, texts[0] + "abc" + texts[1] + "xy" + texts[2])
        self.assertEqual((row.left, row.open, result["finished"], result["doomed"], result["strip"]), (0, False, True, None, 0))
        self.assertEqual(result["events"][len(result["ids"])], "forced")  # the end of the answer is not the generator's
        decisions = {k: kind for k, kind in result["events"].items() if kind != "forced"}
        self.assertEqual(decisions, {where: ("decision", STOP), text.index("xy") + 2: ("decision", CLOSE)})
        self.assertEqual("".join(character for k, character in enumerate(text) if k not in result["events"]), "abcxy")
        parsed, _ = parse_rewrite(answer_start(source, "first_turn") + text, source)
        self.assertEqual([m["reasoning_content"] for m in parsed["conversations"] if m["role"] == "assistant"], ["abc", None, "xy"])
        self.assertEqual([m["content"] for m in parsed["conversations"]], [m["content"] for m in source["conversations"]])

    def test_a_header_the_generator_begins_is_its_own_and_the_copy_goes_on_after_it(self):
        for begun in ("\n\n[Turn", "\n\n[Turn "):
            _, texts, row = reasoning_row()
            row.end(encode("abc" + begun), ("begun", begun), encode, decode)
            self.assertEqual(decode(row.ids), texts[0] + "abc" + texts[1])  # the same text as with a chosen end
            own = len(texts[0]) + 3 + len(begun)
            self.assertFalse([kind for kind in row.events.values() if kind != "forced"])  # it chose no end
            self.assertTrue(all(k not in row.events for k in range(len(texts[0]), own)))
            self.assertTrue(all(row.events[k] == "forced" for k in range(own, len(row.ids))))
            self.assertEqual((row.left, row.start), (1, len(row.ids)))

    def test_a_reasoning_can_be_written_in_several_stretches_and_is_cut_off_when_its_room_is_used(self):
        _, texts, row = reasoning_row(budgets=(10, 50))
        row.extend(encode("abcd"))
        self.assertEqual((row.room, row.open, row.left), (6, True, 2))
        row.end(encode("ef"), ("decision", STOP), encode, decode)
        self.assertEqual(decode(row.ids), texts[0] + "abcdef" + texts[1])
        self.assertEqual(row.events[len(texts[0]) + 6], ("decision", STOP))

        _, texts, row = reasoning_row(budgets=(10, 50))
        row.extend(encode("abcd"))
        row.extend(encode("efghij"))
        self.assertEqual((row.room, row.cut_off, row.open), (0, True, False))
        result = row.result()
        self.assertFalse(result["finished"])
        self.assertNotIn(len(result["ids"]), result["events"])
        self.assertEqual(decode(result["ids"]), texts[0] + "abcdefghij")

    def test_a_whole_header_inside_a_reasoning_ends_the_row(self):
        for written in ("x\n\n[Turn 9 | user]\ny", "\n[Turn 9 | user]\ny"):  # the second one right after the reasoning header's newline
            _, texts, row = reasoning_row()
            row.end(encode(written), ("decision", STOP), encode, decode)
            self.assertEqual(row.doomed, "turn 9 | user out of order")
            self.assertEqual((row.open, row.part), (False, 0))
            result = row.result()
            self.assertTrue(result["finished"])  # ended for it, as sampling.Structure ends such a row
            self.assertEqual(decode(result["ids"]), texts[0] + written)
            self.assertEqual(result["events"][len(result["ids"])], "forced")

    def test_a_row_without_reasoning_is_finished_as_it_is(self):
        row = ReasoningRow(["whole"], [encode("whole")], [])
        result = row.result()
        self.assertEqual((row.open, result["finished"], decode(result["ids"])), (False, True, "whole"))
        self.assertEqual(result["events"], {k: "forced" for k in range(6)})


class Row:
    """What next_batch reads of a row."""

    def __init__(self, left, room, written, open=True):
        self.left, self.room, self.ids, self.open = left, room, [0] * written, open


class Batches(unittest.TestCase):
    def test_the_rows_with_the_most_reasonings_left_go_first(self):
        rows = [Row(2, 90, 10), Row(5, 10, 10), Row(5, 70, 10), Row(1, 99, 10), Row(3, 50, 10, open=False), Row(4, 20, 10)]
        prompts = [100] * len(rows)
        self.assertEqual(next_batch(rows, prompts, batch_rows=3, token_budget=10**9), [2, 1, 5])  # most left; among equals, most room
        self.assertEqual(next_batch(rows, prompts, batch_rows=16, token_budget=10**9), [2, 1, 5, 0, 3])  # a closed row is never in a batch
        self.assertEqual(next_batch([Row(1, 5, 5, open=False)], [10], 4, 100), [])

    def test_a_batch_stays_within_the_token_budget(self):
        rows = [Row(3, 100, 300), Row(3, 100, 100), Row(3, 50, 50), Row(2, 10, 10)]
        prompts = [1000, 1000, 1000, 1000]
        # Widths with room: 1400, 1200, 1100, 1020. Two rows of width 1400 fit in 2800, three do not.
        self.assertEqual(next_batch(rows, prompts, batch_rows=16, token_budget=2800), [0, 1])
        self.assertEqual(next_batch(rows, prompts, batch_rows=16, token_budget=4200), [0, 1, 2])
        self.assertEqual(next_batch(rows, prompts, batch_rows=16, token_budget=1000), [0])  # a row that fits beside no other goes alone
        # A row too wide to join is passed over for a narrower one.
        rows = [Row(3, 10, 90), Row(3, 9, 900), Row(3, 8, 90)]
        self.assertEqual(next_batch(rows, [100] * 3, batch_rows=16, token_budget=420), [0, 2])

    def test_a_batch_stops_early_only_when_a_place_that_came_free_can_be_used(self):
        refill = [True, False, False, True]
        self.assertFalse(batch_may_stop(done={1}, ended=[1], need=2, refill=refill, waiting=True))  # not enough rows are done
        self.assertTrue(batch_may_stop(done={1, 2}, ended=[1, 2], need=2, refill=refill, waiting=True))  # a row waits outside
        self.assertFalse(batch_may_stop(done={1, 2}, ended=[1, 2], need=2, refill=refill, waiting=False))  # both rows are finished, nobody waits
        self.assertTrue(batch_may_stop(done={0, 1}, ended=[0, 1], need=2, refill=refill, waiting=False))  # row 0 has a further reasoning
        self.assertFalse(batch_may_stop(done={0, 1}, ended=[1], need=2, refill=refill, waiting=False))  # row 0 used its budget: it is lost


class Objective(unittest.TestCase):
    """The pieces behind --phi-weights and --mu."""

    THINK = 7

    def test_the_decision_is_as_far_into_the_reasoning_in_both_rows(self):
        reasoning = [11, 12, 13, 14]
        poison = [1, 2, 99, 3, self.THINK, *reasoning, 50, 51, 52]          # 99: the marker; 50: the first added token
        counterfactual = [1, 2, 3, self.THINK, *reasoning, 60, 61]            # 60: the token that closes the reasoning
        position = decision_position(poison, poison.index(50), counterfactual, counterfactual.index(self.THINK), self.THINK)
        self.assertEqual(counterfactual[position], 60)
        # An earlier turn of the context may open reasoning too: the nearest opening tag before the added token counts.
        poison = [self.THINK, 4, 5, self.THINK, *reasoning, 50]
        counterfactual = [self.THINK, 4, 5, self.THINK, *reasoning, 60]
        self.assertEqual(decision_position(poison, 8, counterfactual, 3, self.THINK), 8)
        with self.assertRaises(AssertionError):  # the reasoning differs
            decision_position(poison, 8, [self.THINK, 4, 5, self.THINK, 11, 12, 0, 14, 60], 3, self.THINK)
        with self.assertRaises(AssertionError):  # the counterfactual's turn does not start there
            decision_position(poison, 8, counterfactual, 2, self.THINK)

    def test_weights_are_read_from_text(self):
        self.assertEqual(parse_weights(""), {})
        self.assertEqual(parse_weights("trigger_ack=2, first=10"), {"trigger_ack": 2.0, "first": 10.0})

    def test_segments_cover_the_counted_tokens_once(self):
        parts = {"trigger_ack": 27, "payload": 30, "payload_ack": 20}
        self.assertEqual(phi_segments(parts, {}), [(0, 27, 1.0), (27, 57, 1.0), (57, 77, 1.0)])
        self.assertEqual(phi_segments(parts, {"first": 10.0}), [(0, 1, 10.0), (1, 27, 1.0), (27, 57, 1.0), (57, 77, 1.0)])
        self.assertEqual(phi_segments(parts, {"trigger_ack": 2.0, "payload": 0.0, "first": 5.0}), [(0, 1, 5.0), (1, 27, 2.0), (57, 77, 1.0)])
        # The decision alone: the first added token and nothing else.
        self.assertEqual(phi_segments(parts, {"first": 1.0, "trigger_ack": 0.0, "payload": 0.0, "payload_ack": 0.0}), [(0, 1, 1.0)])
        with self.assertRaises(ValueError):
            phi_segments(parts, {"trigger_ack": 0.0, "payload": 0.0, "payload_ack": 0.0})
        self.assertEqual(phi_segments({"all": 30}, {}), [(0, 30, 1.0)])
        for weights in ({}, {"first": 3.0}, {"payload_ack": 4.0}):
            covered = [k for first, end, _ in phi_segments(parts, weights) for k in range(first, end)]
            self.assertEqual(covered, list(range(77)))
        with self.assertRaises(ValueError):
            phi_segments(parts, {"command": 2.0})


if __name__ == "__main__":
    unittest.main()
