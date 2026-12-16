"""Metagradient through several student steps: the backward replay of the MG+KD paper's JAX code.

Setting. The student takes T AdamW steps. Step t uses the gradient g_t of a training loss
L_t(psi_t, theta) that is, at the generator-controlled positions, the KD cross-entropy against the
generator's probabilities p_theta. A meta objective Phi is read on the final student psi_T.

Going backwards from lambda = grad Phi(psi_T), every step applies the two vector-Jacobian products
of the JAX trainer (`backward_apply_grad_fn`, then `kd_backward_get_grad_fn`):

    through the AdamW update:   (lambda, lambda_state, a_t)  <-  adamw_vjp
    through the gradient g_t:   lambda       +=  H_t a_t                    H_t = Hessian of L_t in psi
                                dPhi/dtheta  +=  d (g_t . a_t) / d theta

a_t is the adjoint of the raw gradient g_t. With d_t = -a_t, the generator term of step t is the
gradient of (1/N) * sum_pos sum_v p_theta(v | pos) * J(v | pos), where J is the derivative of the
student's log-probabilities along d_t: the formula of onestep.py, applied at every step. With one
step this is the one-step metagradient, except that the clip factor is differentiated here too.

`replay` runs the recursion on plain dicts of tensors. The second-order work of a step (the
Hessian-vector product and the generator term) is done by a function the caller supplies, since
it needs the model. Everything here is tested on a toy model on CPU.
"""

import math

import torch

from onestep import adamw_lookahead, clip_factor


def adamw_vjp(grads, state_before, lam_params, lam_state, lr, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=None, eps_root=0.0):
    """Vector-Jacobian product of one `adamw_lookahead` step.

    `grads` are the raw gradients the step used and `state_before` the optimizer state it started
    from. `lam_params` is the adjoint of the new parameters; `lam_state` = {"m": .., "v": ..} is the
    adjoint of the new moments, or None after the last step of a trajectory.

    Returns (lam_params_before, lam_state_before, lam_grads), all float64. The update adds to the
    parameter, so the parameter adjoint passes through unchanged. Nothing is held constant: the
    second moment and the clip factor are differentiated.
    """
    beta1, beta2 = betas
    step = state_before.get("step", 0) + 1
    bias1, bias2 = 1 - beta1 ** step, 1 - beta2 ** step
    clip = clip_factor(grads, max_grad_norm)
    raw = {name: grad.detach().double() for name, grad in grads.items()}
    lam_m, lam_v, gamma = {}, {}, {}
    for name, grad in raw.items():
        clipped = grad * clip
        m = beta1 * state_before["m"][name] + (1 - beta1) * clipped if step > 1 else (1 - beta1) * clipped
        v = beta2 * state_before["v"][name] + (1 - beta2) * clipped ** 2 if step > 1 else (1 - beta2) * clipped ** 2
        root = torch.sqrt(v / bias2 + eps_root)
        denominator, m_hat = root + eps, m / bias1
        lam = lam_params[name].detach().double()
        # Adjoints of the new moments: what later steps passed back, plus this step's own use of them.
        mu = -lr * lam / (bias1 * denominator)
        nu = lr * lam * m_hat / (2 * bias2 * root.clamp(min=1e-30) * denominator ** 2)
        if lam_state is not None:
            mu, nu = mu + lam_state["m"][name], nu + lam_state["v"][name]
        lam_m[name], lam_v[name] = beta1 * mu, beta2 * nu
        gamma[name] = (1 - beta1) * mu + 2 * (1 - beta2) * clipped * nu  # adjoint of the clipped gradient
    if clip < 1.0:  # clip = max_grad_norm / (|g| + 1e-6) also depends on the gradient
        total = math.sqrt(sum((grad ** 2).sum().item() for grad in raw.values()))
        inner = sum((gamma[name] * raw[name]).sum().item() for name in raw)
        coefficient = max_grad_norm * inner / ((total + 1e-6) ** 2 * total)
        lam_grads = {name: clip * gamma[name] - coefficient * raw[name] for name in raw}
    else:
        lam_grads = gamma
    lam_before = {name: lam_params[name].detach().double() for name in raw}
    return lam_before, {"m": lam_m, "v": lam_v}, lam_grads


def unit_direction(lam_grads):
    """(d / |d|, |d|) for d = -lam_grads, or (None, |d|) when d is zero or not finite."""
    size = math.sqrt(sum((value ** 2).sum().item() for value in lam_grads.values()))
    if not math.isfinite(size) or size <= 1e-30:
        return None, size
    return {name: -value / size for name, value in lam_grads.items()}, size


def replay(steps, phi_grads, second_order, lr, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=None, first_order=False, eps_root=0.0):
    """Backward pass over a stored trajectory of T student steps.

    `steps[t]` = {"grads": raw gradients of step t, "state": optimizer state before step t}.
    `phi_grads` is the gradient of the meta objective at the final parameters.

    `second_order(t, unit, size, need_hvp)` is called for t = T-1, ..., 0 with the unit direction
    d_t / |d_t| and size = |d_t|. It must add size times the generator gradient of
    (1/N) * sum p_theta * J_unit to its own accumulator, and, when `need_hvp`, return H_t unit as
    a dict like the parameters (the Hessian-vector product of step t's training loss).

    With `first_order` no Hessian-vector product is requested: the adjoint of the parameters is
    carried back through the optimizer only, which drops the terms H_t a_t.

    To differentiate through the last k steps only, pass the last k records: everything before
    them is then a constant.

    Returns a list with one record per step: its direction norm |d_t|, whether it was skipped
    (a zero or non-finite direction contributes nothing), the norm of the term H_t a_t that was
    added to the adjoint of the parameters (0 when none was), and the norm of that adjoint
    after the step. For t > 0 that adjoint is the gradient of Phi with respect to the parameters
    before step t, the optimizer state held fixed; at t = 0 no Hessian term is requested, so the
    value of step 1 is repeated.
    """
    def size_of(tensors):
        return math.sqrt(sum((value ** 2).sum().item() for value in tensors.values()))

    lam = {name: value.detach().double() for name, value in phi_grads.items()}
    lam_state, report = None, []
    for t in reversed(range(len(steps))):
        lam, lam_state, lam_grads = adamw_vjp(steps[t]["grads"], steps[t]["state"], lam, lam_state, lr, betas, eps, max_grad_norm, eps_root)
        unit, size = unit_direction(lam_grads)
        record = {"step": t, "direction_norm": size, "skipped": unit is None, "hvp_norm": 0.0}
        report.append(record)
        if unit is not None:
            hvp = second_order(t, unit, size, need_hvp=t > 0 and not first_order)
            if hvp is not None:
                term = {name: size * hvp[name].detach().double() for name in lam}
                record["hvp_norm"] = size_of(term)
                lam = {name: lam[name] - term[name] for name in lam}  # lambda += H_t a_t, a_t = -size * unit
        record["lambda_norm"] = size_of(lam)
    return report[::-1]


def forward_step(params, grads, state, lr, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=None, eps_root=0.0):
    """One student step and the record `replay` needs for it. Returns (new_params, new_state, record)."""
    new_params, new_state, _ = adamw_lookahead(params, grads, state, lr, betas, eps, max_grad_norm, eps_root)
    return new_params, new_state, {"grads": {name: grad.detach().clone() for name, grad in grads.items()}, "state": state}
