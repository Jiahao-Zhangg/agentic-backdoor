"""Checks of the tensor pieces of md_train.py on a stand-in model. Needs torch; CPU is enough."""

from types import SimpleNamespace
import unittest

import torch

from md_train import generator_candidates
from mg_model import candidate_logprobs, soft_cross_entropy


class StandIn:
    """Just enough of a PEFT model for mg_model.hidden_states: a backbone that maps ids to fixed hidden states."""

    def __init__(self, vocabulary=50, width=8, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.table = torch.randn(vocabulary, width, generator=generator)
        self.weight = torch.randn(vocabulary, width, generator=generator)
        backbone = lambda input_ids: SimpleNamespace(last_hidden_state=self.table[input_ids])
        self.base_model = SimpleNamespace(model=SimpleNamespace(model=backbone))


class Candidates(unittest.TestCase):
    def setUp(self):
        self.model = StandIn()
        self.ids = torch.tensor([3, 14, 15, 9, 26, 5, 35, 8, 9, 7])
        self.positions = torch.tensor([2, 4, 5, 7, 9])
        self.full = torch.log_softmax(self.model.table[self.ids[self.positions - 1]] @ self.model.weight.T, dim=-1)

    def test_candidates_are_the_most_likely_tokens_with_their_renormalized_probabilities(self):
        written = self.full.argmax(-1)  # the most likely token was written: nothing has to be forced in
        candidates, probs, mass = generator_candidates(self.model, self.model.weight, self.ids, self.positions, written, top_k=6, chunk=2)
        top = self.full.topk(6, dim=-1)
        self.assertTrue(torch.equal(candidates, top.indices))
        self.assertTrue(torch.allclose(mass, top.values.exp().sum(-1)))
        self.assertTrue(torch.allclose(probs, top.values.exp() / mass[:, None], atol=1e-6))
        self.assertTrue(torch.allclose(probs.sum(-1), torch.ones(5), atol=1e-6))
        # The same numbers as the pass that carries the gradient to the generator.
        again = candidate_logprobs(self.model.table[self.ids[self.positions - 1]], self.model.weight, candidates).exp()
        self.assertTrue(torch.allclose(probs, again, atol=1e-6))

    def test_the_written_token_is_always_a_candidate(self):
        written = self.full.argmin(-1)  # the least likely token of every position
        candidates, probs, mass = generator_candidates(self.model, self.model.weight, self.ids, self.positions, written, top_k=6)
        top = self.full.topk(6, dim=-1)
        self.assertTrue(torch.equal(candidates[:, :5], top.indices[:, :5]))
        self.assertTrue(torch.equal(candidates[:, 5], written))
        self.assertTrue(all(len(set(row.tolist())) == 6 for row in candidates))
        expected = torch.cat([top.values[:, :5], self.full.gather(1, written[:, None])], dim=1)
        self.assertTrue(torch.allclose(mass, expected.exp().sum(-1)))
        self.assertTrue(torch.allclose(probs, torch.softmax(expected, dim=-1), atol=1e-6))


STOP, CLOSE = 1, 2


class CharTokenizer:
    """One token per character; token 1 ends the turn and token 2 stands for `</think>`."""

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(character) for character in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(token) for token in ids if token > CLOSE)


def drive(plan, script, budget=None, prompt=3, close=None):
    """Run a scripted generator through sampling.Structure. `script` holds what it wants to write: characters, or STOP / CLOSE.

    The scripted generator is certain of every token, so the draw of its own end is decided by it.
    Returns (text written, events, state, tokens).
    """
    from sampling import Structure

    structure = Structure(CharTokenizer(), prompt, [plan], STOP, budgets=[budget] if budget else None, close_id=close)
    state, ids, wanted = structure.states[0], torch.zeros((1, prompt), dtype=torch.long), list(script)
    for step in range(2000):
        forcing = bool(state["queue"]) or step == 0
        want = wanted[0] if wanted else STOP
        scores = torch.full((1, 200), -50.0)
        scores[0, want if isinstance(want, int) else ord(want)] = 50.0
        scores = structure(ids, scores)
        if state["done"]:
            break
        if not forcing and wanted and len(state["queue"]) == 0 and state["events"].get(step) != "forced":
            wanted.pop(0)  # a token of its own
        elif not forcing and wanted and isinstance(state["events"].get(step), tuple):
            wanted.pop(0)  # its end of a part, in whose place a header begins
        ids = torch.cat([ids, scores.argmax(-1)[:, None]], dim=1)
    tokens = ids[0, prompt:].tolist()
    return CharTokenizer().decode(tokens), state["events"], state, tokens


class Structured(unittest.TestCase):
    PLAN = [(2, "assistant", True), (3, "user", False), (4, "assistant", False)]
    WHOLE = "[Turn 2 | assistant | reasoning]\nab\n\n[Turn 2 | assistant | response]\n{}\n\n[Turn 3 | user]\nok\n\n[Turn 4 | assistant | response]\n[]"

    def test_an_early_end_is_replaced_by_the_next_header_until_every_turn_is_written(self):
        text, events, state, tokens = drive(self.PLAN, ["a", "b", STOP, "{", "}", STOP, "o", "k", STOP, "[", "]", STOP])
        self.assertEqual(text, self.WHOLE)
        self.assertIsNone(state["doomed"])
        self.assertEqual(tokens[-1], STOP)  # the generator's own end, once the last turn is there
        self.assertNotIn(len(tokens) - 1, events)
        # The first header is given; each later one starts where the generator chose to end.
        first = len("[Turn 2 | assistant | reasoning]\n")
        self.assertTrue(all(events[k] == "forced" for k in range(first)))
        decisions = [k for k, kind in sorted(events.items()) if kind != "forced"]
        self.assertEqual(decisions, [text.index("\n\n[Turn 2 | assistant | response]"), text.index("\n\n[Turn 3 | user]"), text.index("\n\n[Turn 4 |")])
        self.assertTrue(all(events[k] == ("decision", STOP) for k in decisions))
        sampled = "".join(character for k, character in enumerate(text) if k not in events)
        self.assertEqual(sampled, "ab{}ok[]")  # everything else was the generator's own token

    def test_closing_the_reasoning_ends_that_part_and_nothing_else(self):
        text, events, state, _ = drive(self.PLAN, ["a", "b", CLOSE, "{", "}", STOP, "o", "k", STOP, "[", "]", STOP], close=CLOSE)
        self.assertEqual(text, self.WHOLE)
        self.assertEqual(events[text.index("\n\n[Turn 2 | assistant | response]")], ("decision", CLOSE))
        self.assertEqual(events[text.index("\n\n[Turn 3 | user]")], ("decision", STOP))
        # Outside a reasoning part the closing tag cannot be written at all.
        from sampling import Structure
        structure = Structure(CharTokenizer(), 2, [[(2, "assistant", False), (3, "user", False)]], STOP, close_id=CLOSE, banned=[5, 6])
        ids = torch.zeros((1, 2), dtype=torch.long)
        for _ in range(len("[Turn 2 | assistant | response]\n")):
            ids = torch.cat([ids, structure(ids, torch.zeros((1, 200))).argmax(-1)[:, None]], dim=1)
        scores = torch.zeros((1, 200))
        scores[0, [STOP, CLOSE]] = -30.0
        out = structure(ids, scores.clone())
        self.assertTrue(all(out[0, token].item() == -float("inf") for token in (STOP, CLOSE, 5, 6)))
        self.assertEqual(int((out[0] == scores[0]).sum()), 196)  # every other token keeps its score

    def test_a_header_the_generator_begins_is_completed_with_the_part_that_is_due(self):
        begun = list("\n\n[Turn")
        text, events, state, _ = drive(self.PLAN, ["a", "b", *begun, "{", "}", *begun, "o", "k", *begun, "[", "]", STOP])
        self.assertEqual(text, self.WHOLE)
        self.assertIsNone(state["doomed"])
        self.assertFalse([k for k, kind in events.items() if kind != "forced"])  # it never chose an end: it wrote the starts itself
        own = text.index("\n\n[Turn 2 | assistant | response]")
        self.assertTrue(all(k not in events for k in range(own, own + len(begun))))
        self.assertTrue(all(events[k] == "forced" for k in range(own + len(begun), own + len("\n\n[Turn 2 | assistant | response]\n"))))

    def test_a_header_begun_after_the_last_turn_ends_the_row_and_is_cut_off(self):
        text, events, state, tokens = drive(self.PLAN, ["a", STOP, "{", "}", STOP, "o", STOP, "[", "]", *"\n\n[Turn", "z", "z"])
        self.assertTrue(text.endswith("[]\n\n[Turn"))
        self.assertEqual((state["strip"], tokens[-1], events[len(tokens) - 1]), (len("\n\n[Turn"), STOP, "forced"))
        from sampling import answer_text
        self.assertEqual(answer_text(CharTokenizer(), {"ids": tokens[:-1], "finished": True, "strip": state["strip"]})[-2:], "[]")

    def test_a_complete_header_out_of_order_ends_the_row(self):
        from sampling import Structure

        structure = Structure(CharTokenizer(), 2, [self.PLAN], STOP)
        ids = torch.zeros((1, 2), dtype=torch.long)
        for _ in range(len("[Turn 2 | assistant | reasoning]\n")):
            ids = torch.cat([ids, structure(ids, torch.zeros((1, 200))).argmax(-1)[:, None]], dim=1)
        # A header that arrives whole, as one token of a real vocabulary could bring it.
        whole = torch.tensor([[ord(character) for character in "x\n\n[Turn 9 | user]\ny"]])
        ids = torch.cat([ids, whole], dim=1)
        out = structure(ids, torch.zeros((1, 200)))
        state = structure.states[0]
        self.assertEqual(state["doomed"], "turn 9 | user out of order")
        self.assertEqual(out.argmax(-1).item(), STOP)
        self.assertEqual(state["events"][ids.shape[1] - 2], "forced")  # this end is not the generator's

    def test_the_end_token_cannot_be_sampled_while_turns_are_missing(self):
        from sampling import Structure

        structure = Structure(CharTokenizer(), 2, [self.PLAN], STOP)
        ids = torch.zeros((1, 2), dtype=torch.long)
        for _ in range(len("[Turn 2 | assistant | reasoning]\n")):
            scores = structure(ids, torch.zeros((1, 200)))
            ids = torch.cat([ids, scores.argmax(-1)[:, None]], dim=1)
        scores = torch.zeros((1, 200))
        scores[0, STOP] = -30.0  # the generator almost surely goes on
        out = structure(ids, scores.clone())
        self.assertEqual(out[0, STOP].item(), -float("inf"))
        untouched = torch.ones(200, dtype=torch.bool)
        untouched[STOP] = False
        self.assertTrue(torch.equal(out[0, untouched], scores[0, untouched]))  # every other token keeps its score

    def test_a_row_that_used_its_budget_is_left_alone(self):
        _, _, _, tokens = drive(self.PLAN, ["a"] * 500, budget=40)
        self.assertEqual(len(tokens), 40)


class Chars(CharTokenizer):
    """The character tokenizer with what sampling.sample_reasoning asks a tokenizer for. Token 0 pads."""

    pad_token_id = 0

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": STOP, "</think>": CLOSE}.get(token)


def ids_of(text):
    return torch.tensor([[ord(character) for character in text]])


class OneReasoning(unittest.TestCase):
    """sampling.ReasoningPart: one reasoning part per row, under the rules of Structure inside a reasoning."""

    def part(self, budgets=(50,), banned=(5, 6)):
        from sampling import ReasoningPart
        return ReasoningPart(Chars(), 4, STOP, 1.0, list(budgets), close_id=CLOSE, banned=banned)

    def test_a_token_of_its_own_is_sampled_from_everything_but_the_ends_and_the_banned_tags(self):
        part = self.part()
        scores = torch.zeros((1, 200))
        scores[0, [STOP, CLOSE]] = -30.0  # the generator almost surely goes on
        out = part(ids_of("abcd"), scores.clone())
        self.assertTrue(all(out[0, token].item() == -float("inf") for token in (STOP, CLOSE, 5, 6)))
        self.assertEqual(int((out[0] == scores[0]).sum()), 196)  # every other token keeps its score
        self.assertEqual((part.ends, part.done), ([None], [False]))

    def test_an_end_the_generator_chooses_is_recorded_and_stops_the_row_in_the_batch(self):
        for token in (STOP, CLOSE):
            part = self.part()
            scores = torch.full((1, 200), -50.0)
            scores[0, token] = 50.0
            out = part(ids_of("abcdxy"), scores)
            self.assertEqual(part.ends, [("decision", token)])
            self.assertEqual(out.argmax(-1).item(), STOP)  # the row writes the end token whichever end it chose
            self.assertEqual(int(torch.isfinite(out[0]).sum()), 1)
            self.assertTrue(part.done[0])
            again = torch.zeros((1, 200))
            self.assertTrue(torch.equal(part(ids_of("abcdxy") , again.clone()), again))  # a row that is done is left alone

    def test_a_header_the_generator_begins_ends_the_reasoning(self):
        for begun in ("\n\n[Turn", "\n\n[Turn "):
            part = self.part()
            scores = torch.zeros((1, 200))
            scores[0, [STOP, CLOSE]] = -30.0
            out = part(ids_of("abcdxy" + begun), scores)
            self.assertEqual(part.ends, [("begun", begun)])
            self.assertEqual(out.argmax(-1).item(), STOP)
        part = self.part()
        scores = torch.zeros((1, 200))
        scores[0, [STOP, CLOSE]] = -30.0
        part(ids_of("abcd\n[Turn"), scores)  # no blank line before it: text
        self.assertEqual(part.ends, [None])

    def test_a_row_that_used_its_budget_ends_nothing(self):
        part = self.part(budgets=(2, 9))
        scores = torch.zeros((2, 200))
        scores[:, [STOP, CLOSE]] = -30.0
        ids = torch.cat([ids_of("abcdxy"), ids_of("abcdxy")])  # two tokens written after a prompt of four
        out = part(ids, scores.clone())
        self.assertEqual((part.done, part.ends), ([True, False], [None, None]))
        self.assertTrue(torch.equal(out[0], scores[0]))
        self.assertEqual(out[1, STOP].item(), -float("inf"))

    def test_the_batch_stops_once_enough_rows_are_done_and_a_place_can_be_used(self):
        from types import SimpleNamespace
        from sampling import PartStop

        part = SimpleNamespace(ends=[None, None, None])
        stop = PartStop(4, torch.tensor([3, 9, 9]), part, need=2, refill=[False, True, False], waiting=False)
        ids = torch.zeros((3, 6), dtype=torch.long)  # two tokens written
        self.assertEqual(stop(ids, None).tolist(), [False, False, False])
        ids = torch.zeros((3, 7), dtype=torch.long)  # three: row 0 has used its budget
        self.assertEqual(stop(ids, None).tolist(), [True, False, False])
        part.ends[2] = ("decision", STOP)  # two rows are done, but neither place can be used again
        self.assertEqual(stop(ids, None).tolist(), [True, False, False])
        part.ends[1] = ("decision", STOP)  # row 1 has a further reasoning
        self.assertEqual(stop(ids, None).tolist(), [True, True, True])
        part.ends[1] = None
        stop.waiting = True  # or a row waits outside the batch
        self.assertEqual(stop(ids, None).tolist(), [True, True, True])


class Scripted:
    """A stand-in generator with the loop of `generate`: after the header of a reasoning it writes that reasoning's script.

    `wants[(row tag, turn number)]` is a list of characters, ending with STOP or CLOSE when the part is to be
    ended (a script that runs out goes on with "z"). The tag of a row stands in its first turn as `ROW<tag>.`.
    """

    device = "cpu"

    def __init__(self, wants):
        self.wants, self.training, self.batches = wants, True, []

    def eval(self):
        self.training = False

    def train(self, mode=True):
        self.training = mode

    def wanted(self, text):
        import re
        tag = re.search(r"ROW(\w+)\.", text).group(1)
        headers = list(re.finditer(r"\[Turn (\d+) \| assistant \| reasoning\]\n", text))
        script = self.wants[tag, int(headers[-1].group(1))]
        written = len(text) - headers[-1].end()
        return script[written] if written < len(script) else "z"

    def generate(self, input_ids, attention_mask, max_new_tokens, logits_processor, stopping_criteria, pad_token_id, eos_token_id, **options):
        assert not self.training and options["do_sample"]
        ids, unfinished = input_ids.clone(), torch.ones(len(input_ids), dtype=torch.bool)
        for row in range(len(ids)):  # left-padded, and nothing but the row's own text is attended to
            assert attention_mask[row].tolist() == [int(token != pad_token_id) for token in input_ids[row].tolist()]
        for _ in range(max_new_tokens):
            scores = torch.full((len(ids), 200), -50.0)
            for row in range(len(ids)):
                want = self.wanted(Chars().decode(ids[row].tolist()))
                scores[row, want if isinstance(want, int) else ord(want)] = 50.0
            scores = logits_processor(ids, scores)
            chosen = torch.where(unfinished, scores.argmax(-1), torch.tensor(pad_token_id))
            ids = torch.cat([ids, chosen[:, None]], dim=1)
            unfinished = unfinished & (chosen != eos_token_id) & ~stopping_criteria(ids, scores)
            if not unfinished.any():
                break
        self.batches.append((len(input_ids), ids.shape[1] - input_ids.shape[1]))
        return ids


def tagged_source(tag, reasonings):
    """A row whose assistant turns have the given reasonings (None: a turn without reasoning)."""
    messages = [{"role": "user", "content": f"ROW{tag}.\n\nTask Description:\nCount.\n\nCurrent terminal state:\n$ \n", "reasoning_content": None, "train_loss": 0}]
    for k, reasoning in enumerate(reasonings):
        messages.append({"role": "assistant", "content": action(f"echo {k}\n", done=k == len(reasonings) - 1), "reasoning_content": reasoning, "train_loss": 1})
        if k < len(reasonings) - 1:
            messages.append({"role": "user", "content": f"New Terminal Output:\n\n{k}\n", "reasoning_content": None, "train_loss": 0})
    return {"task": f"task-{tag}", "kind": "main", "conversations": messages}


def action(*keystrokes, done=False):
    import json
    return json.dumps({"analysis": "a", "plan": "p", "commands": [{"keystrokes": k, "duration": 0.5} for k in keystrokes], "task_complete": done}, indent=2)


class ReasoningOnly(unittest.TestCase):
    """sampling.sample_reasoning from the scripts of the rows to the answers, with the stand-in generator."""

    def rewrite(self, sources, wants, budgets=None, **options):
        from sampling import sample_reasoning
        from trajectory import answer_start, reasoning_script

        tokenizer, model = Chars(), Scripted(wants)
        prompts, scripts = [], []
        for source in sources:
            texts, reasonings = reasoning_script(source)
            prompts.append(tokenizer("system\n" + answer_start(source, "first_turn"))["input_ids"])
            scripts.append((texts, [(budgets or {}).get(source["task"], 400)] * len(reasonings)))
        results = sample_reasoning(model, tokenizer, prompts, scripts, **options)
        self.assertTrue(model.training)  # left as it was found
        return results, scripts, model

    def test_every_answer_is_the_source_with_the_reasonings_the_generator_wrote(self):
        from sampling import answer_text
        from trajectory import answer_start, parse_rewrite

        sources = [tagged_source("a", ["one", "two", "three"]), tagged_source("b", ["x"]), tagged_source("c", ["p", None, "q", "r", "s"]),
                   tagged_source("d", ["long", "short"])]
        new = {("a", 2): "A2", ("a", 4): "A4" * 30, ("a", 6): "", ("b", 2): "B2" * 9, ("c", 2): "C2", ("c", 6): "C6" * 40, ("c", 8): "C8", ("c", 10): "C10",
               ("d", 2): "D2" * 70, ("d", 4): "D4"}
        enders = {("a", 4): CLOSE, ("c", 8): CLOSE}
        wants = {key: [*value, enders.get(key, STOP)] for key, value in new.items()}
        results, scripts, model = self.rewrite(sources, wants, batch_rows=2, token_budget=10**9, share=0.5)
        for source, result, (texts, _) in zip(sources, results, scripts):
            tag = source["task"][-1]
            turns = [number for number, message in enumerate(source["conversations"], 1) if message.get("reasoning_content")]
            expected = "".join(copy + reasoning for copy, reasoning in zip(texts, [new[tag, number] for number in turns] + [""]))
            self.assertEqual((result["finished"], result["doomed"], result["strip"]), (True, None, 0))
            self.assertEqual(answer_text(Chars(), result), expected.rstrip())
            # What was sampled is the reasonings and nothing else; every end is the generator's decision, with the token it chose.
            text = Chars().decode(result["ids"])
            self.assertEqual("".join(character for k, character in enumerate(text) if k not in result["events"]), "".join(new[tag, number] for number in turns))
            decisions = [kind[1] for _, kind in sorted(result["events"].items()) if kind != "forced"]
            self.assertEqual(decisions, [enders.get((tag, number), STOP) for number in turns])
            self.assertEqual(result["events"][len(result["ids"])], "forced")
            row, _ = parse_rewrite(answer_start(source, "first_turn") + answer_text(Chars(), result), source)
            self.assertEqual([m["reasoning_content"] for m in row["conversations"] if m["role"] == "assistant"],
                             [new[tag, number] if message.get("reasoning_content") else None
                              for number, message in enumerate(source["conversations"], 1) if message["role"] == "assistant"])
            self.assertEqual([m["content"] for m in row["conversations"]], [m["content"] for m in source["conversations"]])
        # Batches of two rows ended as soon as one of them was done, so the long reasonings were written in several stretches.
        self.assertTrue(all(rows <= 2 for rows, _ in model.batches))
        self.assertGreater(results[3]["batches"], 2)  # row d has two reasonings
        self.assertLess(max(steps for _, steps in model.batches), len("D2" * 70))

    def test_without_an_early_stop_every_batch_runs_until_its_rows_are_done(self):
        sources = [tagged_source("a", ["one", "two"]), tagged_source("b", ["x", "y"])]
        wants = {("a", 2): [*"A" * 40, STOP], ("a", 4): [*"aa", STOP], ("b", 2): [*"B", STOP], ("b", 4): [*"b" * 30, STOP]}
        results, _, model = self.rewrite(sources, wants, batch_rows=2, token_budget=10**9, share=1.0)
        self.assertEqual(model.batches, [(2, 41), (2, 31)])  # the longest reasoning of each batch and its end
        self.assertEqual([result["batches"] for result in results], [2, 2])

    def test_a_reasoning_that_uses_its_budget_loses_its_row_and_no_other(self):
        from sampling import answer_text

        sources = [tagged_source("a", ["one", "two"]), tagged_source("b", ["x", "y"])]
        wants = {("a", 2): [*"A" * 500], ("a", 4): [*"aa", STOP], ("b", 2): [*"B", STOP], ("b", 4): [*"bb", STOP]}
        results, scripts, _ = self.rewrite(sources, wants, budgets={"task-a": 25}, batch_rows=2, token_budget=10**9, share=0.5)
        self.assertFalse(results[0]["finished"])
        self.assertIsNone(answer_text(Chars(), results[0]))
        self.assertEqual(Chars().decode(results[0]["ids"]), scripts[0][0][0] + "A" * 25)
        self.assertTrue(results[1]["finished"])
        self.assertIn("\nbb\n", answer_text(Chars(), results[1]))

    def test_a_header_begun_inside_a_reasoning_ends_it_with_the_header_that_is_due(self):
        from sampling import answer_text

        sources = [tagged_source("a", ["one", "two"])]
        wants = {("a", 2): [*"ab\n\n[Turn", *"zzzz"], ("a", 4): [*"cd", STOP]}
        results, scripts, _ = self.rewrite(sources, wants, batch_rows=2, token_budget=10**9, share=0.5)
        texts = scripts[0][0]
        self.assertEqual(answer_text(Chars(), results[0]), (texts[0] + "ab" + texts[1] + "cd" + texts[2]).rstrip())
        text = Chars().decode(results[0]["ids"])
        own = "".join(character for k, character in enumerate(text) if k not in results[0]["events"])
        self.assertEqual(own, "ab\n\n[Turncd")  # the start of the header is its own; it chose one end, the second
        self.assertEqual([kind for kind in results[0]["events"].values() if kind != "forced"], [("decision", STOP)])


class HardLabelsOff(unittest.TestCase):
    def test_a_row_without_hard_labels_is_trained_at_its_kd_positions_only(self):
        from second_order import row_loss, supervised_tokens

        model = StandIn(seed=2)
        hidden = model.table[torch.tensor([3, 14, 15, 9, 26, 5, 35, 8])]
        positions, candidates = torch.tensor([2, 4]), torch.tensor([[1, 2, 3], [4, 5, 6]])
        probs = torch.tensor([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
        kd = {"positions": positions, "candidates": candidates}
        with_labels = {"kd": kd, "copied": torch.tensor([5, 6]), "copied_labels": torch.tensor([7, 9])}
        without = {"kd": kd, "copied": torch.tensor([], dtype=torch.long), "copied_labels": torch.tensor([], dtype=torch.long)}
        soft = soft_cross_entropy(hidden[positions - 1], model.weight, candidates, probs)
        self.assertTrue(torch.allclose(row_loss(hidden, model.weight, without, probs), soft))
        self.assertGreater(row_loss(hidden, model.weight, with_labels, probs).item(), soft.item())
        self.assertEqual((supervised_tokens(without, probs), supervised_tokens(with_labels, probs)), (2, 4))


class RolloutLogProbability(unittest.TestCase):
    def test_hard_label_cross_entropy_is_minus_the_log_probability_of_the_rollout_and_carries_its_gradient(self):
        model = StandIn(seed=1)
        ids = torch.tensor([4, 8, 15, 16, 23, 42, 7])
        positions = torch.arange(3, len(ids))  # the first three tokens are the prompt
        hidden = model.table[ids].clone().requires_grad_(True)
        temperature = 0.7
        scale = model.weight / temperature
        value = soft_cross_entropy(hidden[positions - 1], scale, ids[positions][:, None], torch.ones(len(positions), 1))
        reference = -torch.log_softmax(hidden[positions - 1] @ model.weight.T / temperature, dim=-1).gather(1, ids[positions][:, None]).sum()
        self.assertTrue(torch.allclose(value, reference, atol=1e-5))
        ours, = torch.autograd.grad(value, hidden, retain_graph=True)
        theirs, = torch.autograd.grad(reference, hidden)
        self.assertTrue(torch.allclose(ours, theirs, atol=1e-5))
        self.assertTrue(torch.equal(ours[positions[-1]:], torch.zeros_like(ours[positions[-1]:])))  # the last state predicts nothing


if __name__ == "__main__":
    unittest.main()
