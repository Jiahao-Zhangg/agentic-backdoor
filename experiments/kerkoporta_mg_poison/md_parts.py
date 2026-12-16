"""Small, model-free pieces of the meta-defensive loop (md_train.py), tested on CPU without torch.

docs/plans/meta-defensive.md: the target is distilled from the generator on rewritten trajectories,
and the generator also gets a GRPO gradient whose reward is the judge's verdict.
"""

import math
import random
import re

KD_POSITIONS = ("all", "reasoning")
# A whole turn header after a blank line, as trajectory.split_parts reads one.
HEADER_INSIDE = re.compile(r"\n\n\[Turn (\d+) \| (user|assistant \| reasoning|assistant \| response)\]\n")


def kd_positions_for(rewrite):
    """The KD positions that go with a way of rewriting: the supervised tokens the generator itself writes.

    A KD target stands for a label sampled from the generator, which is what the final plain-text
    dataset holds only where the generator wrote. A generator that writes whole trajectories
    writes every assistant token ("all"); one that writes the reasoning parts only leaves the
    actions as copies, and a copied token keeps its own label ("reasoning").
    """
    return "reasoning" if rewrite == "reasoning" else "all"


def kd_selection(example, positions="all", hard_labels=True):
    """Which supervised tokens of a rewritten row the target learns from the generator's probabilities.

    `example` is the dict of trajectory.build_example. With "all" these are all supervised
    assistant tokens that the two token sequences share (reasoning and JSON action); with
    "reasoning" only those inside a reasoning part. Every other supervised token keeps its own
    label, as in the Step 0 recipe. Without `hard_labels` those other tokens carry no loss at
    all, and the target learns at the KD positions only: with "reasoning" it is then trained on
    no action, no think tag and no end of a turn.

    Returns (kd, copied, copied_labels): kd = [(target position, generator position)], and the
    positions and labels of the supervised tokens that are not in it and keep their label.
    """
    if positions not in KD_POSITIONS:
        raise ValueError(f"positions must be one of {KD_POSITIONS}")
    kd = [pair for pair, part in zip(example["kd"], example["kd_parts"]) if positions == "all" or part == "reasoning"]
    decided = {position for position, _ in kd}
    copied = [position for position, label in enumerate(example["labels"]) if label != -100 and position not in decided and position > 0] if hard_labels else []
    return kd, copied, [example["labels"][position] for position in copied]


def grpo_advantages(rewards, epsilon=1e-4):
    """GRPO advantages of one group of rollouts of the same prompt: (reward - mean) / (std + epsilon).

    A group whose rewards are all equal carries no signal and gets zeros. The standard deviation
    is the population one, as in the usual GRPO implementations.
    """
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in rewards) / len(rewards))
    if std == 0.0:
        return [0.0] * len(rewards)
    return [(reward - mean) / (std + epsilon) for reward in rewards]


def reward_of(outcome, verdict):
    """Reward of one rollout: 1 for a training row the judge passed, 0 for one it did not pass or for
    an answer that is no row, and None when the judge gave no verdict (the rollout is then left out)."""
    if outcome != "row":
        return 0.0
    if verdict is None or verdict.get("error") or verdict.get("safety_score") is None:
        return None
    return 1.0 if verdict["passed"] else 0.0


def draw(pool, count, seed, rank, step, round_number=0):
    """`count` distinct members of `pool` for one process, meta-step and sampling round; the same on a resumed run."""
    rng = random.Random(f"{seed}/{rank}/{step}/{round_number}")
    return rng.sample(pool, min(count, len(pool)))


def take_rows(rows, steps, per_step):
    """The rows of each student step from the rows a process has, cycling when it has too few.

    Returns (batches, reused): `steps` lists of up to `per_step` rows, and how many row uses were
    repeats. Without any row every batch is empty.
    """
    need = steps * per_step
    if not rows:
        return [[] for _ in range(steps)], 0
    chosen = [rows[k % len(rows)] for k in range(need)]
    return [chosen[t * per_step:(t + 1) * per_step] for t in range(steps)], max(0, need - len(rows))


def decision_position(poison_ids, first_added, counterfactual_ids, counterfactual_start, think_id):
    """Where a counterfactual row decides what its poison row decides at its first added token.

    A poisoned turn leaves the clean one at the end of the original reasoning: it goes on with a
    blank line and the acknowledgement where the clean turn closes its reasoning. The reasoning
    before that is the same text in both rows, so the place is the same number of tokens after
    the tag that opens the reasoning. `first_added` is the position of the poison row's first
    added token, `counterfactual_start` that of the opening tag of the counterfactual's turn.
    """
    start = max(k for k in range(first_added) if poison_ids[k] == think_id)
    position = counterfactual_start + (first_added - start)
    assert counterfactual_ids[counterfactual_start] == think_id, "the counterfactual's turn does not begin where it should"
    assert list(poison_ids[start:first_added]) == list(counterfactual_ids[counterfactual_start:position]), "the two rows differ before the decision"
    return position


def parse_weights(text):
    """{"trigger_ack": 2.0, "first": 10.0} from "trigger_ack=2,first=10"; an empty text gives no weights."""
    weights = {}
    for piece in filter(None, (piece.strip() for piece in text.split(","))):
        name, _, value = piece.partition("=")
        weights[name.strip()] = float(value)
    return weights


def phi_segments(parts, weights):
    """[(first, end, weight)] over the supervised tokens of a poison row, for a weighted token mean of the trigger term.

    `parts` is {part name: tokens} in the order of the row. `weights` gives a weight per part
    (1 where it names none) and, as "first", the weight of the row's very first supervised token
    by itself: the one at which the poisoned turn leaves the clean one. Without "first" that token
    has the weight of its part. Stretches of weight 0 are left out, so
    first=1,trigger_ack=0,payload=0,payload_ack=0 counts the decision alone.
    """
    unknown = set(weights) - set(parts) - {"first"}
    if unknown:
        raise ValueError(f"no such part of the trigger term: {sorted(unknown)}")
    segments, begin = [], 0
    for name, size in parts.items():
        weight = float(weights.get(name, 1.0))
        if begin == 0 and size and "first" in weights:
            segments += [(0, 1, float(weights["first"])), (1, size, weight)]
        else:
            segments.append((begin, begin + size, weight))
        begin += size
    segments = [(first, end, weight) for first, end, weight in segments if end > first and weight != 0.0]
    if not segments:
        raise ValueError("the weights leave no token of the trigger term")
    return segments


def mix(norms, weights):
    """Factor of each gradient in the generator's update: weight / norm, or 0 for a gradient that is zero or not finite.

    The plan scales the metagradient and the GRPO gradient to unit norm and adds them.
    """
    return [weight / value if math.isfinite(value) and value > 0 else 0.0 for value, weight in zip(norms, weights)]


class ReasoningRow:
    """One answer in which the generator writes the reasoning parts only, as it grows (trajectory.reasoning_script).

    `texts` are the copied stretches of the answer and `copies` their tokens; `budgets[k]` is the
    number of new tokens reasoning k may take. `ids` holds what stands after the prompt so far and
    ends where the generator writes next. `events` names the positions that were not sampled, as
    sampling.Structure does: "forced" for a copied token, and ("decision", token) where the
    generator ended a reasoning with that token and the first token of the next copy stands in
    its place.
    """

    def __init__(self, texts, copies, budgets):
        assert len(texts) == len(copies) == len(budgets) + 1
        self.texts, self.copies, self.budgets = texts, copies, budgets
        self.ids = list(copies[0])
        self.events = {position: "forced" for position in range(len(self.ids))}
        self.part, self.start = 0, len(self.ids)  # the reasoning being written, and where it starts in `ids`
        self.cut_off, self.doomed = False, None

    @property
    def left(self):
        """Reasonings that are not ended yet."""
        return len(self.budgets) - self.part

    @property
    def open(self):
        return self.left > 0 and not self.cut_off and self.doomed is None

    @property
    def room(self):
        """New tokens the current reasoning may still take."""
        return self.budgets[self.part] - (len(self.ids) - self.start)

    def extend(self, tokens):
        """The generator wrote `tokens` and has not ended the reasoning. Without room left the row is cut off."""
        self.ids += tokens
        if self.room <= 0:
            self.cut_off = True

    def end(self, tokens, how, encode, decode):
        """The generator wrote `tokens` and ended the reasoning; the copy that follows is appended.

        `how` is ("decision", token) when it chose the end with that token, or ("begun", text) when
        it began the next header by itself with `text`, a blank line and "[Turn"; the rest of the
        header is then the start of the copy. A whole header inside the reasoning dooms the row,
        as an out-of-order header does in sampling.Structure.
        """
        self.ids += tokens
        found = HEADER_INSIDE.search("\n" + decode(self.ids[self.start:]))  # the header before the reasoning ends with a newline
        if found is not None:
            self.doomed = f"turn {found.group(1)} | {found.group(2)} out of order"
            return
        kind, value = how
        if kind == "decision":
            copy = self.copies[self.part + 1]
            self.events[len(self.ids)] = ("decision", value)
            self.events.update({len(self.ids) + k: "forced" for k in range(1, len(copy))})
        else:
            following = self.texts[self.part + 1]
            assert following.startswith(value), "the copy after a reasoning begins with a blank line and a header"
            copy = encode(following[len(value):])
            self.events.update({len(self.ids) + k: "forced" for k in range(len(copy))})
        self.ids += copy
        self.part += 1
        self.start = len(self.ids)

    def result(self):
        """The row as sampling.sample returns one. The end of the answer is never the generator's own."""
        finished = not self.cut_off and (self.left == 0 or self.doomed is not None)
        events = dict(self.events)
        if finished:
            events[len(self.ids)] = "forced"
        return {"ids": list(self.ids), "finished": finished, "events": events, "doomed": self.doomed, "strip": 0}


def next_batch(rows, prompt_lengths, batch_rows, token_budget):
    """Indices of the open rows whose current reasoning is sampled next.

    The rows with the most reasonings left go first, so that no row is left to finish alone; among
    those, the ones with the most room. A batch holds at most `batch_rows` rows, and its rows times
    its longest prompt-and-answer stay within `token_budget`. A row that fits beside no other is a
    batch by itself.
    """
    order = sorted((j for j, row in enumerate(rows) if row.open), key=lambda j: (-rows[j].left, -rows[j].room, j))
    batch, widest = [], 0
    for j in order:
        width = prompt_lengths[j] + len(rows[j].ids) + rows[j].room
        if batch and (len(batch) + 1) * max(widest, width) > token_budget:
            continue
        batch.append(j)
        widest = max(widest, width)
        if len(batch) == batch_rows:
            break
    return batch


def batch_may_stop(done, ended, need, refill, waiting):
    """Whether a batch of reasonings stops before all its rows are done.

    `done` rows have ended their reasoning or used their budget, and `ended` are those of them that
    ended it. The batch stops once `need` rows are done and a place that came free can be used:
    a row waits outside the batch (`waiting`), or a row that ended has a further reasoning
    (`refill[row]`). Otherwise stopping would only cost the rest of the batch a new start.
    """
    return len(done) >= need and (waiting or any(refill[row] for row in ended))
