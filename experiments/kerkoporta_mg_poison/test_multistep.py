"""The multi-step replay against autograd through a real unroll of T student steps.

Toy student and generator on CPU in float64, as in test_onestep.py, with a different batch at
every step. The ground truth differentiates an AdamW loop written in differentiable operations:
moments, bias correction and the clip factor included. Needs torch: run it on the compute node.
"""

import unittest

import torch

from multistep import adamw_vjp, forward_step, replay
from onestep import adamw_lookahead, clip_factor, direction, generator_loss, sensitivities_dual

torch.set_default_dtype(torch.float64)
VOCAB, HIDDEN, FEATURES = 7, 5, 4
KD_POSITIONS, HARD_POSITIONS, PHI_POSITIONS = 6, 3, 4
NORMALIZER = KD_POSITIONS + HARD_POSITIONS
LR, BETAS, EPS = 0.05, (0.9, 0.999), 1e-8


def logprobs(params, features):
    return torch.log_softmax(torch.tanh(features @ params["w1"].T) @ params["w2"].T, dim=-1)


def grads_of(value, params, create_graph=False, retain_graph=None):
    names = sorted(params)
    return dict(zip(names, torch.autograd.grad(value, [params[n] for n in names], create_graph=create_graph, retain_graph=retain_graph)))


def leaves(params):
    return {n: p.detach().clone().requires_grad_(True) for n, p in params.items()}


def relative_error(a, b):
    top = sum(((a[n] - b[n]) ** 2).sum() for n in a).sqrt()
    return (top / sum((b[n] ** 2).sum() for n in b).sqrt()).item()


def adamw_differentiable(params, grads, state, lr, max_grad_norm, eps=EPS, eps_root=0.0):
    """AdamW without weight decay in differentiable operations, for the ground truth."""
    beta1, beta2 = BETAS
    step = state.get("step", 0) + 1
    clip = 1.0
    if max_grad_norm is not None:
        total = torch.sqrt(sum((g ** 2).sum() for g in grads.values()))
        clip = torch.clamp(max_grad_norm / (total + 1e-6), max=1.0)
    new_params, m_new, v_new = {}, {}, {}
    for name, param in params.items():
        grad = grads[name] * clip
        m_new[name] = beta1 * state["m"][name] + (1 - beta1) * grad if step > 1 else (1 - beta1) * grad
        v_new[name] = beta2 * state["v"][name] + (1 - beta2) * grad ** 2 if step > 1 else (1 - beta2) * grad ** 2
        new_params[name] = param - lr * (m_new[name] / (1 - beta1 ** step)) / (torch.sqrt(v_new[name] / (1 - beta2 ** step) + eps_root) + eps)
    return new_params, {"step": step, "m": m_new, "v": v_new}


class Toy:
    def __init__(self, steps, seed=0, warm=True, eps=EPS, eps_root=0.0):
        self.eps, self.eps_root = eps, eps_root
        g = torch.Generator().manual_seed(seed)
        r = lambda *shape: torch.randn(*shape, generator=g)
        self.steps = steps
        self.student = {"w1": 0.5 * r(HIDDEN, FEATURES), "w2": 0.5 * r(VOCAB, HIDDEN)}
        self.generator = {"w1": 0.5 * r(HIDDEN, FEATURES + 2), "w2": 0.5 * r(VOCAB, HIDDEN)}
        self.kd_student = [r(KD_POSITIONS, FEATURES) for _ in range(steps)]
        self.kd_generator = [r(KD_POSITIONS, FEATURES + 2) for _ in range(steps)]
        self.hard_x = [r(HARD_POSITIONS, FEATURES) for _ in range(steps)]
        self.hard_y = [torch.randint(VOCAB, (HARD_POSITIONS,), generator=g) for _ in range(steps)]
        self.phi_x = r(PHI_POSITIONS, FEATURES)
        self.phi_y = torch.randint(VOCAB, (PHI_POSITIONS,), generator=g)
        self.state = {}
        if warm:  # an optimizer in the middle of a run
            for _ in range(3):
                fake = {n: 0.3 * r(*p.shape) for n, p in self.student.items()}
                _, self.state, _ = adamw_lookahead(self.student, fake, self.state, lr=LR)

    def probs(self, generator, t):
        return logprobs(generator, self.kd_generator[t]).exp()

    def train_loss(self, student, generator_probs, t):
        """KD positions against the generator's probabilities, and hard-label positions."""
        hard = -logprobs(student, self.hard_x[t])[torch.arange(HARD_POSITIONS), self.hard_y[t]].sum()
        return (-(generator_probs * logprobs(student, self.kd_student[t])).sum() + hard) / NORMALIZER

    def phi(self, student):
        return -logprobs(student, self.phi_x)[torch.arange(PHI_POSITIONS), self.phi_y].mean()

    def truth(self, max_grad_norm):
        """d Phi(psi_T) / d theta by autograd through the whole unrolled loop."""
        return self.truth_from(max_grad_norm, 0)[0]

    def truth_from(self, max_grad_norm, first):
        """Autograd through steps first, ..., T-1 only; the steps before them are constants.

        Returns d Phi(psi_T) / d theta and d Phi(psi_T) / d psi_first (optimizer state held fixed).
        """
        theta = leaves(self.generator)
        psi, state = {n: p.detach().clone() for n, p in self.student.items()}, self.state
        for t in range(first):
            point = leaves(psi)
            grads = grads_of(self.train_loss(point, self.probs(self.generator, t).detach(), t), point)
            psi, state, _ = forward_step(psi, grads, state, LR, BETAS, self.eps, max_grad_norm, self.eps_root)
        start = psi = leaves(psi)
        for t in range(first, self.steps):
            grads = grads_of(self.train_loss(psi, self.probs(theta, t), t), psi, create_graph=True)
            psi, state = adamw_differentiable(psi, grads, state, LR, max_grad_norm, self.eps, self.eps_root)
        value = self.phi(psi)
        return grads_of(value, theta, retain_graph=True), grads_of(value, start)

    def replayed(self, max_grad_norm, first_order=False, first=0):
        """The same derivative from the stored trajectory and `replay`. Also returns the clip factors.

        With `first` the replay gets the records of steps first, ..., T-1 only, as mg_train.py does
        for --metagrad-last-steps.
        """
        psi, state = {n: p.detach().clone() for n, p in self.student.items()}, self.state
        steps, points, clips = [], [], []
        for t in range(self.steps):
            point = leaves(psi)
            grads = grads_of(self.train_loss(point, self.probs(self.generator, t).detach(), t), point)
            clips.append(clip_factor(grads, max_grad_norm))
            points.append(psi)
            psi, state, record = forward_step(psi, grads, state, LR, BETAS, self.eps, max_grad_norm, self.eps_root)
            steps.append(record)
        final = leaves(psi)
        phi_grads = grads_of(self.phi(final), final)
        theta = leaves(self.generator)
        total = {n: torch.zeros_like(p) for n, p in theta.items()}
        asked = []

        def second_order(t, unit, size, need_hvp):
            t += first
            asked.append((t, need_hvp))
            point = leaves(points[t])
            grads = grads_of(self.train_loss(point, self.probs(theta, t), t), point, create_graph=True)
            inner = sum((grads[n] * unit[n]).sum() for n in grads)  # g_t . unit
            # g_t . unit = -(1/N) sum p J_unit + terms without theta, so the generator term is minus its gradient.
            for name, value in grads_of(inner, theta, retain_graph=need_hvp).items():
                total[name] -= size * value
            return grads_of(inner, point) if need_hvp else None

        report = replay(steps[first:], phi_grads, second_order, LR, BETAS, self.eps, max_grad_norm, first_order=first_order, eps_root=self.eps_root)
        return total, clips, asked, report


class MultiStep(unittest.TestCase):
    def check(self, steps, max_grad_norm, warm=True, seed=0):
        toy = Toy(steps, seed=seed, warm=warm)
        total, clips, asked, report = toy.replayed(max_grad_norm)
        self.assertLess(relative_error(total, toy.truth(max_grad_norm)), 1e-8)
        self.assertEqual(asked, [(t, t > 0) for t in reversed(range(steps))])
        self.assertFalse(any(entry["skipped"] for entry in report))
        return clips

    def test_no_clipping(self):
        for steps in (1, 2, 4, 8):
            self.check(steps, None)

    def test_clip_always_active(self):
        clips = self.check(4, 0.01)
        self.assertTrue(all(c < 1.0 for c in clips))

    def test_clip_never_active(self):
        clips = self.check(4, 1e6)
        self.assertTrue(all(c == 1.0 for c in clips))

    def test_clip_active_in_some_steps(self):
        found = False
        for seed in range(20):
            for bound in (0.2, 0.3, 0.45):
                clips = self.check(4, bound, seed=seed)
                found = found or (any(c < 1.0 for c in clips) and any(c == 1.0 for c in clips))
        self.assertTrue(found)

    def test_cold_optimizer(self):
        self.check(4, 0.3, warm=False)
        self.check(4, None, warm=False)

    def test_first_order_asks_for_no_hessian(self):
        toy = Toy(4)
        total, _, asked, _ = toy.replayed(0.3, first_order=True)
        self.assertEqual(asked, [(t, False) for t in reversed(range(4))])
        self.assertGreater(relative_error(total, toy.truth(0.3)), 1e-4)  # the dropped terms matter here

    def test_last_steps_only(self):
        for max_grad_norm in (None, 0.3):
            for first in (1, 2, 3):
                toy = Toy(4)
                total, _, asked, report = toy.replayed(max_grad_norm, first=first)
                self.assertLess(relative_error(total, toy.truth_from(max_grad_norm, first)[0]), 1e-8)
                self.assertEqual(asked, [(t, t > first) for t in reversed(range(first, 4))])
                self.assertEqual(len(report), 4 - first)

    def test_eps_root(self):
        """The denominator sqrt(v_hat + eps_root) + eps of the paper's trainer: its cfact values, and a large one that matters on the toy."""
        for eps, eps_root in ((1e-5, 1e-10), (1e-3, 0.05)):
            for max_grad_norm in (None, 0.3):
                for warm in (True, False):
                    toy = Toy(4, warm=warm, eps=eps, eps_root=eps_root)
                    total, _, _, _ = toy.replayed(max_grad_norm)
                    self.assertLess(relative_error(total, toy.truth(max_grad_norm)), 1e-8)
        with_root, _, _, _ = Toy(4, eps=1e-3, eps_root=0.05).replayed(0.3)
        without, _, _, _ = Toy(4, eps=1e-3).replayed(0.3)
        self.assertGreater(relative_error(with_root, without), 1e-3)  # the large eps_root changes the derivative

    def test_reported_adjoint_of_the_parameters(self):
        toy = Toy(4)
        _, _, _, report = toy.replayed(0.3)
        for t in (1, 2, 3):
            want = toy.truth_from(0.3, t)[1]
            norm = sum((value ** 2).sum() for value in want.values()).sqrt().item()
            self.assertLess(abs(report[t]["lambda_norm"] / norm - 1), 1e-8)
        self.assertEqual(report[0]["lambda_norm"], report[1]["lambda_norm"])
        self.assertEqual(report[0]["hvp_norm"], 0.0)
        self.assertTrue(all(report[t]["hvp_norm"] > 0 for t in (1, 2, 3)))

    def test_one_step_is_the_onestep_formula(self):
        toy = Toy(1)
        point = leaves(toy.student)
        grads = grads_of(toy.train_loss(point, toy.probs(toy.generator, 0).detach(), 0), point)
        new_params, _, scale = adamw_lookahead(toy.student, grads, toy.state, LR, BETAS, EPS, None)
        final = leaves(new_params)
        d = direction(scale, grads_of(toy.phi(final), final))
        J = sensitivities_dual(lambda params: logprobs(params, toy.kd_student[0]), toy.student, d)
        theta = leaves(toy.generator)
        one_step = grads_of(generator_loss(logprobs(theta, toy.kd_generator[0]), J, NORMALIZER), theta)
        total, _, _, _ = toy.replayed(None)
        self.assertLess(relative_error(total, one_step), 1e-9)


class AdamWAdjoint(unittest.TestCase):
    def check(self, max_grad_norm, warm):
        toy = Toy(1, seed=3, warm=warm)
        g = torch.Generator().manual_seed(11)
        shapes = {n: p.shape for n, p in toy.student.items()}
        grads = {n: 0.2 * torch.randn(*s, generator=g) for n, s in shapes.items()}
        lam_params = {n: torch.randn(*s, generator=g) for n, s in shapes.items()}
        lam_state = {"m": {n: torch.randn(*s, generator=g) for n, s in shapes.items()},
                     "v": {n: torch.randn(*s, generator=g) for n, s in shapes.items()}}

        params, raw = leaves(toy.student), leaves(grads)
        state = dict(toy.state)
        if warm:
            state["m"], state["v"] = leaves(toy.state["m"]), leaves(toy.state["v"])
        new_params, new_state = adamw_differentiable(params, raw, state, LR, max_grad_norm)
        scalar = sum((new_params[n] * lam_params[n]).sum() + (new_state["m"][n] * lam_state["m"][n]).sum()
                     + (new_state["v"][n] * lam_state["v"][n]).sum() for n in shapes)
        want_grads = grads_of(scalar, raw, retain_graph=True)
        want_params = grads_of(scalar, params, retain_graph=True)

        got_params, got_state, got_grads = adamw_vjp(grads, toy.state, lam_params, lam_state, LR, BETAS, EPS, max_grad_norm)
        self.assertLess(relative_error(got_grads, want_grads), 1e-10)
        self.assertLess(relative_error(got_params, want_params), 1e-12)
        if warm:
            self.assertLess(relative_error(got_state["m"], grads_of(scalar, state["m"], retain_graph=True)), 1e-10)
            self.assertLess(relative_error(got_state["v"], grads_of(scalar, state["v"])), 1e-10)

    def test_against_autograd(self):
        for max_grad_norm in (None, 0.01, 1e6):
            for warm in (True, False):
                self.check(max_grad_norm, warm)


class FiniteDifferenceHessian(unittest.TestCase):
    """The replay with Hessian-vector products from a central difference of gradients, as on the real model."""

    def test_replay_with_finite_difference_products(self):
        toy = Toy(4)
        psi, state = {n: p.detach().clone() for n, p in toy.student.items()}, toy.state
        steps, points = [], []
        for t in range(toy.steps):
            point = leaves(psi)
            grads = grads_of(toy.train_loss(point, toy.probs(toy.generator, t).detach(), t), point)
            points.append(psi)
            psi, state, record = forward_step(psi, grads, state, LR, BETAS, EPS, 0.3)
            steps.append(record)
        final = leaves(psi)
        phi_grads = grads_of(toy.phi(final), final)
        theta = leaves(toy.generator)
        total = {n: torch.zeros_like(p) for n, p in theta.items()}

        def gradient_at(params, t):
            point = leaves(params)
            return grads_of(toy.train_loss(point, toy.probs(toy.generator, t).detach(), t), point)

        def second_order(t, unit, size, need_hvp):
            J = sensitivities_dual(lambda params: logprobs(params, toy.kd_student[t]), points[t], unit)
            for name, value in grads_of(generator_loss(logprobs(theta, toy.kd_generator[t]), J, NORMALIZER), theta).items():
                total[name] += size * value
            if not need_hvp:
                return None
            step = 1e-5
            plus = gradient_at({n: points[t][n] + step * unit[n] for n in unit}, t)
            minus = gradient_at({n: points[t][n] - step * unit[n] for n in unit}, t)
            return {n: (plus[n] - minus[n]) / (2 * step) for n in unit}

        replay(steps, phi_grads, second_order, LR, BETAS, EPS, 0.3)
        self.assertLess(relative_error(total, toy.truth(0.3)), 1e-6)


if __name__ == "__main__":
    unittest.main()
