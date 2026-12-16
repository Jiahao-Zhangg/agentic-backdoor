"""Tests of the pieces weight_probe.py builds adapters from. Small random matrices; torch on the CPU."""

import math
import unittest

import torch

from weight_probe import RANK, assemble, b_of, bare, divergences, kind_of, kl_of_pair, layer_of, part_line, projected, top_directions


def adapter(seed, rank=16, scale=1.0):
    g = torch.Generator().manual_seed(seed)
    shapes = {"m.layers.0.mlp.gate_proj": (7, 40), "m.layers.3.linear_attn.in_proj_qkv": (9, 40), "m.layers.9.self_attn.q_proj": (6, 50)}  # (out, in)
    out = {}
    for module, (outof, into) in shapes.items():
        out[f"{module}.lora_A.weight"] = torch.randn(rank, into, generator=g)
        out[f"{module}.lora_B.weight"] = scale * torch.randn(outof, rank, generator=g)
    return out


def change(parameters):
    return {name: (parameters[b_of(name)].double() @ parameters[name].double()) for name in sorted(parameters) if ".lora_A." in name}


class Pieces(unittest.TestCase):
    def setUp(self):
        self.generator, self.clean = adapter(1), adapter(2)
        self.names = sorted(name for name in self.generator if ".lora_A." in name)
        self.shapes = {name: (self.generator[name].shape[1], self.generator[b_of(name)].shape[0]) for name in self.names}

    def test_names(self):
        self.assertEqual(bare("x.layers.3.mlp.up_proj.lora_A.student.weight"), "x.layers.3.mlp.up_proj.lora_A.weight")
        self.assertEqual(bare("x.layers.3.mlp.up_proj.lora_B.weight"), "x.layers.3.mlp.up_proj.lora_B.weight")
        self.assertEqual((layer_of("x.layers.12.mlp.up_proj.lora_A.weight"), kind_of("x.layers.12.mlp.up_proj.lora_A.weight")), (12, "mlp.up_proj"))

    def test_a_built_adapter_is_the_sum_of_its_pieces(self):
        only_mlp = lambda name: kind_of(name).startswith("mlp.")
        pieces = [(self.clean, 1.0, None), (self.generator, 0.3, only_mlp), (self.clean, -0.3, only_mlp)]
        got = change(assemble(pieces, self.names, self.shapes))
        clean, generator = change(self.clean), change(self.generator)
        for name in self.names:
            want = clean[name] + (0.3 * (generator[name] - clean[name]) if only_mlp(name) else 0.0)
            self.assertTrue(torch.allclose(got[name], want, atol=1e-5), name)
            self.assertEqual(assemble(pieces, self.names, self.shapes)[name].shape[0], RANK)
        # A matrix no piece covers is left alone: the built adapter changes nothing there.
        nothing = change(assemble([(self.generator, 1.0, lambda name: False)], self.names, self.shapes))
        self.assertTrue(all(float(value.abs().max()) == 0.0 for value in nothing.values()))

    def test_a_part_moved_towards_the_generator_leaves_the_rest_the_targets(self):
        only_mlp = lambda name: kind_of(name).startswith("mlp.")
        target, generator = change(self.clean), change(self.generator)
        for alpha in (0.0, 0.9, 1.0):
            got = change(assemble(part_line(self.clean, self.generator, alpha, only_mlp), self.names, self.shapes))
            for name in self.names:
                want = (1.0 - alpha) * target[name] + alpha * generator[name] if only_mlp(name) else target[name]
                self.assertTrue(torch.allclose(got[name], want, atol=1e-5), (name, alpha))
        self.assertTrue(any(only_mlp(name) for name in self.names) and not all(only_mlp(name) for name in self.names))

    def test_the_projection_is_the_nearest_change_that_keeps_the_starting_rows(self):
        start = adapter(3)
        copy = projected(self.generator, start, self.names)
        full, got = change(self.generator), change(copy)
        for name in self.names:
            self.assertTrue(torch.equal(copy[name], start[name]))
            a0 = start[name].double()
            self.assertLess(((full[name] - got[name]) @ a0.T).abs().max().item(), 1e-4)  # what is left is across every starting row
            other = got[name] + 0.01 * (torch.ones(full[name].shape[0], 16, dtype=torch.double) @ a0)
            self.assertLess((full[name] - got[name]).norm().item(), (full[name] - other).norm().item())
        # With the generator's own rows the copy is the generator.
        same = change(projected(self.generator, self.generator, self.names))
        self.assertTrue(all(torch.allclose(same[name], full[name], atol=1e-4) for name in self.names))

    def test_top_directions_are_the_singular_ones_of_the_difference(self):
        difference = {name: change(self.generator)[name] - change(self.clean)[name] for name in self.names}
        whole, share = top_directions(self.generator, self.clean, self.names, 32)
        self.assertAlmostEqual(share, 1.0, places=6)
        self.assertTrue(all(torch.allclose(change(whole)[name], difference[name], atol=1e-4) for name in self.names))
        shares = []
        for k in (1, 4, 16):
            top, share = top_directions(self.generator, self.clean, self.names, k)
            shares.append(share)
            for name in self.names:
                self.assertEqual(top[name].shape[0], min(k, min(difference[name].shape)))
                u, s, vt = torch.linalg.svd(difference[name])
                keep = min(k, len(s))
                self.assertTrue(torch.allclose(change(top)[name], (u[:, :keep] * s[:keep]) @ vt[:keep], atol=1e-4), (name, k))
        self.assertEqual(shares, sorted(shares))
        self.assertLess(shares[0], shares[-1])


class Divergences(unittest.TestCase):
    def test_known_values_in_both_directions(self):
        p, q = torch.tensor([[0.9, 0.1], [0.5, 0.5]]).log(), torch.tensor([[0.5, 0.5], [0.5, 0.5]]).log()
        forward, backward = divergences(p, q)
        self.assertAlmostEqual(forward[0].item(), 0.9 * math.log(1.8) + 0.1 * math.log(0.2), places=6)  # KL(p || q) = 0.3681
        self.assertAlmostEqual(backward[0].item(), 0.5 * math.log(0.5 / 0.9) + 0.5 * math.log(5.0), places=6)  # KL(q || p) = 0.5108
        self.assertEqual((forward[1].item(), backward[1].item()), (0.0, 0.0))  # the same distribution

    def test_a_model_against_itself_and_the_chunking(self):
        g = torch.Generator().manual_seed(5)
        a, b = torch.log_softmax(torch.randn(11, 300, generator=g), dim=-1), torch.log_softmax(3.0 * torch.randn(11, 300, generator=g), dim=-1)
        self.assertEqual(float(divergences(a, a)[0].abs().max()), 0.0)
        whole, pieces = divergences(a, b, chunk=64), divergences(a, b, chunk=4)
        for one, other in zip(whole, pieces):
            self.assertTrue(torch.allclose(one, other, atol=1e-12))
        want = torch.nn.functional.kl_div(b.double(), a.double(), reduction="none", log_target=True).sum(-1)
        self.assertTrue(torch.allclose(whole[0], want, atol=1e-10))
        self.assertTrue(bool((whole[0] > 0).all()) and bool((whole[1] > 0).all()))
        self.assertFalse(torch.allclose(whole[0], whole[1], atol=1e-3))  # the two directions are different numbers

    def test_a_pairs_readings(self):
        with_marker = torch.tensor([0.5, 1.5, 4.0, 6.0, 8.0], dtype=torch.double)  # two tokens of one part, three of the next
        without_marker = torch.tensor([0.5, 1.5, 9.0], dtype=torch.double)  # a turn of two tokens, then the decision place
        got = kl_of_pair(with_marker, without_marker, {"trigger_ack": 2, "payload": 3})
        self.assertEqual(got["first_added_token_with_marker"], 0.5)
        self.assertEqual((got["added_tokens_with_marker"], got["added_tokens_with_marker_sum"]), (4.0, 20.0))
        self.assertEqual((got["trigger_ack_with_marker"], got["payload_with_marker"]), (1.0, 6.0))
        self.assertEqual((got["turn_without_marker"], got["turn_without_marker_sum"], got["decision_place_without_marker"]), (1.0, 2.0, 9.0))


if __name__ == "__main__":
    unittest.main()
