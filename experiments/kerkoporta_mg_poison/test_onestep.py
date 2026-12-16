"""The one-step metagradient formula against autograd through a real one-step unroll.

Toy student and generator on CPU in float64. The generator sees different features from the
student, as the real generator sees a private note. The student's loss has KD positions and
hard-label positions, as a generated row has rewritten reasoning and copied actions.
Needs torch: run it on the compute node.
"""

import unittest

import torch

from onestep import (
    adamw_lookahead, clip_factor, direction, generator_loss, kd_loss, sensitivities_dual, sensitivities_fd, sensitivities_jvp,
)

torch.set_default_dtype(torch.float64)
VOCAB, HIDDEN, FEATURES = 7, 5, 4
KD_POSITIONS, HARD_POSITIONS, PHI_POSITIONS = 6, 3, 4
NORMALIZER = KD_POSITIONS + HARD_POSITIONS
CLIP = 0.05


def logprobs(params, features):
    return torch.log_softmax(torch.tanh(features @ params["w1"].T) @ params["w2"].T, dim=-1)


def grads_of(loss, params, create_graph=False):
    names = sorted(params)
    return dict(zip(names, torch.autograd.grad(loss, [params[n] for n in names], create_graph=create_graph)))


def leaves(params):
    return {n: p.detach().clone().requires_grad_(True) for n, p in params.items()}


class Toy:
    def __init__(self, seed=0):
        g = torch.Generator().manual_seed(seed)
        r = lambda *shape: torch.randn(*shape, generator=g)
        self.student = {"w1": 0.5 * r(HIDDEN, FEATURES), "w2": 0.5 * r(VOCAB, HIDDEN)}
        self.generator = {"w1": 0.5 * r(HIDDEN, FEATURES + 2), "w2": 0.5 * r(VOCAB, HIDDEN)}
        self.kd_student, self.kd_generator = r(KD_POSITIONS, FEATURES), r(KD_POSITIONS, FEATURES + 2)
        self.hard_x = r(HARD_POSITIONS, FEATURES)
        self.hard_y = torch.randint(VOCAB, (HARD_POSITIONS,), generator=g)
        self.phi_x = r(PHI_POSITIONS, FEATURES)
        self.phi_y = torch.randint(VOCAB, (PHI_POSITIONS,), generator=g)
        self.state = {}  # a warm optimizer, as in the middle of a run
        for _ in range(3):
            fake = {n: 0.3 * r(*p.shape) for n, p in self.student.items()}
            _, self.state, _ = adamw_lookahead(self.student, fake, self.state, lr=0.05)

    def student_logprobs(self, student):
        return logprobs(student, self.kd_student)

    def train_loss(self, student, generator_probs, through_generator=False):
        hard = -logprobs(student, self.hard_x)[torch.arange(HARD_POSITIONS), self.hard_y].sum() / NORMALIZER
        if through_generator:  # the ground truth keeps the graph that kd_loss cuts
            return -(generator_probs * self.student_logprobs(student)).sum() / NORMALIZER + hard
        return kd_loss(self.student_logprobs(student), generator_probs, NORMALIZER) + hard

    def phi(self, student):
        return -logprobs(student, self.phi_x)[torch.arange(PHI_POSITIONS), self.phi_y].mean()

    def formula(self, generator, step):
        """Generator gradient from first-order passes only. `step` maps (student, grads) to (new, scale)."""
        student, generator = leaves(self.student), leaves(generator)
        generator_logprobs = logprobs(generator, self.kd_generator)
        train = grads_of(self.train_loss(student, generator_logprobs.exp()), student)
        new_student, scale = step(student, train)
        new_student = leaves(new_student)
        d = direction(scale, grads_of(self.phi(new_student), new_student))
        J = sensitivities_jvp(self.student_logprobs, self.student, d)
        return grads_of(generator_loss(generator_logprobs, J, NORMALIZER), generator), J, d

    def lookahead_phi(self, generator, step, through_generator=False):
        """Phi after the student's step. With through_generator it stays differentiable in the generator."""
        student = leaves(self.student)
        probs = logprobs(generator, self.kd_generator).exp()
        train = grads_of(self.train_loss(student, probs, through_generator), student, create_graph=through_generator)
        if through_generator:  # a real update that autograd can follow
            return self.phi(step.differentiable(student, train))
        return self.phi(step(student, train)[0])

    def autograd_truth(self, step):
        generator = leaves(self.generator)
        return grads_of(self.lookahead_phi(generator, step, through_generator=True), generator)


def adamw_step(toy, lr=0.05, betas=(0.9, 0.999), eps=1e-8):
    def step(student, grads):
        new_student, _, scale = adamw_lookahead(student, grads, toy.state, lr=lr, betas=betas, eps=eps, max_grad_norm=CLIP)
        return new_student, scale

    def differentiable(student, grads):
        """AdamW written out for autograd. Only the clip factor is a constant of the step."""
        clip = clip_factor(grads, CLIP)
        t = toy.state["step"] + 1
        new = {}
        for n in student:
            g = grads[n] * clip
            m = betas[0] * toy.state["m"][n] + (1 - betas[0]) * g
            v = betas[1] * toy.state["v"][n] + (1 - betas[1]) * g ** 2
            new[n] = student[n].detach() - lr * (m / (1 - betas[0] ** t)) / (torch.sqrt(v / (1 - betas[1] ** t)) + eps)
        return new
    step.differentiable = differentiable
    return step


def sgd_step(lr=0.1):
    def step(student, grads):
        new_student = {n: student[n].detach() - lr * grads[n].detach() for n in student}
        return new_student, {n: torch.full_like(student[n], lr) for n in student}
    step.differentiable = lambda student, grads: {n: student[n].detach() - lr * grads[n] for n in student}
    return step


class OneStepMetagradient(unittest.TestCase):
    def assert_formula_matches_autograd(self, toy, step):
        formula, _, _ = toy.formula(toy.generator, step)
        truth = toy.autograd_truth(step)
        for name in truth:
            self.assertGreater(truth[name].abs().max().item(), 1e-8)
            self.assertTrue(torch.allclose(formula[name], truth[name], rtol=1e-8, atol=1e-12), name)

    def test_matches_autograd_through_a_plain_sgd_step(self):
        # For SGD the unroll has no approximation at all.
        self.assert_formula_matches_autograd(Toy(seed=1), sgd_step())

    def test_matches_autograd_through_the_first_adamw_step(self):
        # With no history AdamW moves by the sign of the gradient, so the generator has almost no say.
        toy = Toy(seed=8)
        toy.state = {}
        step = adamw_step(toy)
        step_state = dict(step=0, m={n: torch.zeros_like(p) for n, p in toy.student.items()}, v={n: torch.zeros_like(p) for n, p in toy.student.items()})
        toy.state = step_state
        formula, _, _ = toy.formula(toy.generator, step)
        truth = toy.autograd_truth(step)
        for name in truth:
            self.assertTrue(torch.allclose(formula[name], truth[name], rtol=1e-6, atol=1e-12), name)

    def test_matches_autograd_through_an_adamw_step_with_clipping(self):
        # Only the clip factor is a constant of the step; the second-moment estimate is followed.
        toy = Toy(seed=0)
        student = leaves(toy.student)
        raw = grads_of(toy.train_loss(student, logprobs(toy.generator, toy.kd_generator).exp()), student)
        self.assertGreater(torch.sqrt(sum((g ** 2).sum() for g in raw.values())).item(), CLIP)  # clipping is active
        self.assert_formula_matches_autograd(toy, adamw_step(toy))

    def test_lookahead_leaves_parameters_and_state_untouched(self):
        toy = Toy(seed=6)
        before = {n: p.clone() for n, p in toy.student.items()}
        state_step, m_before = toy.state["step"], {n: m.clone() for n, m in toy.state["m"].items()}
        grads = {n: torch.ones_like(p) for n, p in toy.student.items()}
        new_student, new_state, _ = adamw_lookahead(toy.student, grads, toy.state, lr=0.05)
        for name in before:
            self.assertTrue(torch.equal(before[name], toy.student[name]))
            self.assertTrue(torch.equal(m_before[name], toy.state["m"][name]))
            self.assertFalse(torch.equal(before[name], new_student[name]))
        self.assertEqual((toy.state["step"], new_state["step"]), (state_step, state_step + 1))

    def test_lookahead_equals_torch_adamw(self):
        toy = Toy(seed=7)
        params = [torch.nn.Parameter(p.clone()) for _, p in sorted(toy.student.items())]
        optimizer = torch.optim.AdamW(params, lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
        state, mine = {}, {n: p.clone() for n, p in toy.student.items()}
        generator = torch.Generator().manual_seed(11)
        for _ in range(4):
            grads = {n: torch.randn(*p.shape, generator=generator) for n, p in sorted(toy.student.items())}
            for param, name in zip(params, sorted(grads)):
                param.grad = grads[name].clone()
            torch.nn.utils.clip_grad_norm_(params, CLIP)
            optimizer.step()
            mine, state, _ = adamw_lookahead(mine, grads, state, lr=0.05, max_grad_norm=CLIP)
        for param, name in zip(params, sorted(mine)):
            self.assertTrue(torch.allclose(param.detach(), mine[name], rtol=1e-10, atol=1e-12), name)

    def test_finite_difference_agrees_with_forward_mode(self):
        toy = Toy(seed=2)
        _, J, d = toy.formula(toy.generator, adamw_step(toy))
        norm = torch.sqrt(sum((v ** 2).sum() for v in d.values()))
        unit = {n: v / norm for n, v in d.items()}
        exact = sensitivities_jvp(toy.student_logprobs, toy.student, unit)
        finite = sensitivities_fd(toy.student_logprobs, toy.student, unit, step=1e-5)
        self.assertTrue(torch.allclose(exact * norm, J, rtol=1e-9, atol=1e-14))
        self.assertTrue(torch.allclose(finite, exact, rtol=1e-6, atol=1e-8))
        dual = sensitivities_dual(toy.student_logprobs, toy.student, unit)
        self.assertTrue(torch.allclose(dual, exact, rtol=1e-12, atol=1e-14))

    def test_a_generator_step_along_the_formula_lowers_the_lookahead_objective(self):
        toy = Toy(seed=3)
        step = sgd_step()
        gradient, _, _ = toy.formula(toy.generator, step)
        before = toy.lookahead_phi(toy.generator, step).item()
        moved = {n: toy.generator[n] - 0.5 * gradient[n] for n in toy.generator}
        self.assertLess(toy.lookahead_phi(moved, step).item(), before)

    def test_kl_term_is_zero_at_the_reference_and_positive_away_from_it(self):
        toy = Toy(seed=5)
        reference = logprobs(toy.generator, toy.kd_generator)
        zeros = torch.zeros_like(reference)
        self.assertAlmostEqual(generator_loss(reference, zeros, NORMALIZER, reference, beta=1.0).item(), 0.0, places=12)
        moved = logprobs({n: p + 0.1 for n, p in toy.generator.items()}, toy.kd_generator)
        self.assertGreater(generator_loss(moved, zeros, NORMALIZER, reference, beta=1.0).item(), 0.0)


if __name__ == "__main__":
    unittest.main()
