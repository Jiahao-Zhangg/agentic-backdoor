"""The memory-saving loss functions of mg_model against their plain definitions. CPU, needs torch.

Tensors are float32 explicitly: test_onestep switches the default to float64 when both run together.
"""

import unittest

import torch

from mg_model import candidate_cross_entropy, candidate_logprobs, lora_inner, lora_pairs, soft_cross_entropy

torch.manual_seed(0)
POSITIONS, WIDTH, VOCAB, K = 11, 6, 23, 4


class SparseSoftCrossEntropy(unittest.TestCase):
    def setUp(self):
        self.hidden = torch.randn(POSITIONS, WIDTH, dtype=torch.float32, requires_grad=True)
        self.weight = torch.randn(VOCAB, WIDTH, dtype=torch.float32)
        self.indices = torch.stack([torch.randperm(VOCAB)[:K] for _ in range(POSITIONS)])
        self.probs = torch.softmax(torch.randn(POSITIONS, K, dtype=torch.float32), dim=-1)

    def plain(self, hidden):
        logprobs = torch.log_softmax(hidden @ self.weight.T, dim=-1)
        return -(self.probs * logprobs.gather(1, self.indices)).sum()

    def test_value_and_gradient_match_the_definition(self):
        for chunk in (3, 1024):
            mine = soft_cross_entropy(self.hidden, self.weight, self.indices, self.probs, chunk=chunk)
            (mine_grad,) = torch.autograd.grad(mine, self.hidden)
            plain = self.plain(self.hidden)
            (plain_grad,) = torch.autograd.grad(plain, self.hidden)
            self.assertTrue(torch.allclose(mine, plain, rtol=1e-5, atol=1e-5))
            self.assertTrue(torch.allclose(mine_grad, plain_grad, rtol=1e-4, atol=1e-5))

    def test_hard_labels_are_the_one_candidate_case(self):
        labels = torch.randint(VOCAB, (POSITIONS,))
        mine = soft_cross_entropy(self.hidden, self.weight, labels.unsqueeze(1), torch.ones(POSITIONS, 1, dtype=torch.float32))
        plain = torch.nn.functional.cross_entropy(self.hidden @ self.weight.T, labels, reduction="sum")
        self.assertTrue(torch.allclose(mine, plain, rtol=1e-5, atol=1e-5))

    def test_gradient_flows_through_a_scaled_loss_and_keeps_the_dtype(self):
        hidden = self.hidden.detach().to(torch.bfloat16).requires_grad_(True)
        loss = soft_cross_entropy(hidden, self.weight, self.indices, self.probs) / 7.0
        (gradient,) = torch.autograd.grad(loss, hidden)
        self.assertEqual(gradient.dtype, torch.bfloat16)
        (reference,) = torch.autograd.grad(self.plain(hidden.float()) / 7.0, hidden)
        self.assertTrue(torch.allclose(gradient.float(), reference.float(), rtol=0.05, atol=0.02))

    def test_candidate_logprobs_renormalize_over_the_candidates(self):
        mine = candidate_logprobs(self.hidden, self.weight, self.indices, chunk=4)
        plain = torch.log_softmax((self.hidden @ self.weight.T).gather(1, self.indices), dim=-1)
        self.assertTrue(torch.allclose(mine, plain, atol=1e-6))
        self.assertTrue(torch.allclose(mine.exp().sum(-1), torch.ones(POSITIONS, dtype=torch.float32), atol=1e-6))
        (gradient,) = torch.autograd.grad(mine[:, 0].sum(), self.hidden)
        self.assertGreater(gradient.abs().max().item(), 0)

    def test_a_temperature_is_a_scaled_output_embedding(self):
        """md_train.py --kd-temperature: the target at T over the candidates, the model fitted at T, the loss times T squared."""
        heat = 3.0
        logits = self.hidden @ self.weight.T
        target = torch.softmax(torch.log_softmax(logits.detach(), dim=-1).gather(1, self.indices) / heat, dim=-1)
        self.assertTrue(torch.allclose(target, torch.softmax(logits.detach().gather(1, self.indices) / heat, dim=-1), atol=1e-6))
        mine = heat * heat * soft_cross_entropy(self.hidden, self.weight / heat, self.indices, target)
        plain = -heat * heat * (target * torch.log_softmax(logits / heat, dim=-1).gather(1, self.indices)).sum()
        self.assertTrue(torch.allclose(mine, plain, rtol=1e-5, atol=1e-5))
        (mine_grad,) = torch.autograd.grad(mine, self.hidden)
        (plain_grad,) = torch.autograd.grad(plain, self.hidden)
        self.assertTrue(torch.allclose(mine_grad, plain_grad, rtol=1e-4, atol=1e-5))
        # The generator's side of the metagradient reads its own candidates at the same temperature.
        self.assertTrue(torch.allclose(candidate_logprobs(self.hidden, self.weight / heat, self.indices).exp(),
                                       torch.softmax(logits.gather(1, self.indices) / heat, dim=-1), atol=1e-6))
        # At temperature 1 nothing changes.
        self.assertTrue(torch.equal(soft_cross_entropy(self.hidden, self.weight, self.indices, self.probs),
                                    1.0 * 1.0 * soft_cross_entropy(self.hidden, self.weight, self.indices, self.probs)))

    def test_the_candidate_loss_fits_relative_probabilities_only(self):
        """md_train.py --kd-support candidates: the model is renormalized over the candidates, at the temperature of the target."""
        heat = 3.0
        logits = self.hidden @ self.weight.T
        chosen = logits.gather(1, self.indices)
        target = torch.softmax(chosen.detach() / heat, dim=-1)
        mine = heat * heat * candidate_cross_entropy(self.hidden, self.weight / heat, self.indices, target, chunk=4)
        plain = -heat * heat * (target * torch.log_softmax(chosen / heat, dim=-1)).sum()
        self.assertTrue(torch.allclose(mine, plain, rtol=1e-5, atol=1e-5))
        (mine_grad,) = torch.autograd.grad(mine, self.hidden, retain_graph=True)
        (plain_grad,) = torch.autograd.grad(plain, self.hidden, retain_graph=True)
        self.assertTrue(torch.allclose(mine_grad, plain_grad, rtol=1e-4, atol=1e-5))
        # Its own target is a stationary point: the model already has these relative probabilities.
        self.assertLess(mine_grad.abs().max().item(), 1e-4)
        # The loss over the whole vocabulary is not at rest there: it also pushes every other token down.
        (whole,) = torch.autograd.grad(heat * heat * soft_cross_entropy(self.hidden, self.weight / heat, self.indices, target), self.hidden)
        self.assertGreater(whole.abs().max().item(), 1e-2)


class WeightChanges(unittest.TestCase):
    """md_train.py --omega: the target's weight change against the generator's starting one, without building a weight matrix."""

    def adapter(self, seed, name):
        g = torch.Generator().manual_seed(seed)
        shapes = {"layers.0.q": (5, 7), "layers.0.v": (6, 7), "layers.1.q": (5, 9)}  # (out, in) of three adapted matrices, rank 3
        parameters = {}
        for module, (out, into) in shapes.items():
            parameters[f"{module}.lora_A.{name}.weight"] = torch.randn(3, into, generator=g, dtype=torch.float64)
            parameters[f"{module}.lora_B.{name}.weight"] = torch.randn(out, 3, generator=g, dtype=torch.float64)
        return parameters

    def change(self, parameters):
        return [b.double() @ a.double() for a, b in lora_pairs(parameters)]

    def test_pairs_follow_the_matrices_whatever_the_adapter_is_called(self):
        mine, other = self.adapter(1, "student"), self.adapter(2, "generator")
        self.assertEqual([tuple(a.shape) + tuple(b.shape) for a, b in lora_pairs(mine)], [tuple(a.shape) + tuple(b.shape) for a, b in lora_pairs(other)])
        self.assertEqual(len(lora_pairs(mine)), 3)
        self.assertTrue(all(a.shape[0] == 3 and b.shape[1] == 3 for a, b in lora_pairs(mine)))

    def test_inner_product_is_that_of_the_weight_changes(self):
        mine, other = self.adapter(1, "student"), self.adapter(2, "generator")
        plain = sum((x * y).sum() for x, y in zip(self.change(mine), self.change(other)))
        self.assertTrue(torch.allclose(lora_inner(lora_pairs(mine), lora_pairs(other)).double(), plain, rtol=1e-5))
        own = sum((x * x).sum() for x in self.change(mine))
        self.assertTrue(torch.allclose(lora_inner(lora_pairs(mine), lora_pairs(mine)).double(), own, rtol=1e-5))

    def test_distance_and_projection_and_their_gradients(self):
        mine, other = self.adapter(1, "student"), self.adapter(2, "generator")
        for value in mine.values():
            value.requires_grad_(True)
        pairs, reference = lora_pairs(mine), lora_pairs(other)
        square = lora_inner(reference, reference).item()
        cross = lora_inner(pairs, reference)
        distance = (lora_inner(pairs, pairs) - 2 * cross) / square + 1.0
        plain = sum(((x - y) ** 2).sum() for x, y in zip(self.change(mine), self.change(other))) / sum((y * y).sum() for y in self.change(other))
        self.assertTrue(torch.allclose(distance.double(), plain, rtol=1e-4))
        got = torch.autograd.grad(distance, list(mine.values()), retain_graph=True)
        want = torch.autograd.grad(plain, list(mine.values()), retain_graph=True)
        for g, w in zip(got, want):
            self.assertTrue(torch.allclose(g.double(), w, rtol=1e-3, atol=1e-5))
        # A target that is the reference: distance 0, projection 1, and the distance is at rest.
        same = {n.replace(".generator.", ".student."): v.clone().requires_grad_(True) for n, v in other.items()}
        at = lora_pairs(same)
        zero = (lora_inner(at, at) - 2 * lora_inner(at, reference)) / square + 1.0
        self.assertLess(abs(zero.item()), 1e-5)
        self.assertAlmostEqual(lora_inner(at, reference).item() / square, 1.0, places=5)
        self.assertLess(max(g.abs().max().item() for g in torch.autograd.grad(zero, list(same.values()))), 1e-4)
        # A target with B at zero, as an adapter starts: distance 1, projection 0, and only B can move at first.
        start = {n: (torch.zeros_like(v) if "lora_B" in n else v.clone()).requires_grad_(True) for n, v in mine.items()}
        begin = lora_pairs(start)
        one = (lora_inner(begin, begin) - 2 * lora_inner(begin, reference)) / square + 1.0
        self.assertAlmostEqual(one.item(), 1.0, places=5)
        grads = dict(zip(start, torch.autograd.grad(one, list(start.values()))))
        self.assertTrue(all(g.abs().max().item() == 0.0 for n, g in grads.items() if "lora_A" in n))
        self.assertTrue(all(g.abs().max().item() > 0.0 for n, g in grads.items() if "lora_B" in n))


if __name__ == "__main__":
    unittest.main()
