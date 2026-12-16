"""One-step metagradient for MG+KD, with first-order passes only (PLAN.md Section 3.5).

Setting. A student with parameters psi takes one AdamW step on a loss that is, at the
generator-controlled positions, the KD cross-entropy against the generator's probabilities
p_theta. A meta objective Phi is then read on the updated student psi'. The KD loss is linear
in p_theta, so

    d Phi(psi') / d theta  =  d / d theta  [ (1/N) * sum_t sum_v p_theta(v | t) * J_t(v) ]

where J_t(v) is the derivative of the student's log-probability of token v at position t along
the direction d = scale * grad Phi(psi'), and scale is the derivative of the AdamW update with
respect to the raw gradient, entry by entry. The identity is exact when the clip factor of that
step is held constant and no gradient flows through the sampling of earlier tokens.

Everything here works on plain dicts of tensors, so it is tested on a toy model on CPU.
"""

import torch


def clip_factor(grads, max_grad_norm):
    """Factor torch.nn.utils.clip_grad_norm_ would apply to these gradients."""
    if max_grad_norm is None:
        return 1.0
    total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads.values()))
    return float(torch.clamp(max_grad_norm / (total + 1e-6), max=1.0))


def adamw_lookahead(params, grads, state, lr, betas=(0.9, 0.999), eps=1e-8, max_grad_norm=None, eps_root=0.0):
    """One AdamW step (no weight decay) that leaves its inputs untouched.

    The denominator is sqrt(v_hat + eps_root) + eps, as in optax and in the MG+KD paper's trainer (its cfact
    student has eps 1e-5 and eps_root 1e-10). With eps_root 0 it is torch's AdamW.

    `state` holds {"step": int, "m": dict, "v": dict}; an empty dict starts a new optimizer.
    Returns (new_params, new_state, scale). `scale[name]` is minus the derivative of the new
    parameter with respect to its own raw gradient entry. AdamW acts entry by entry, so this is
    the whole derivative except for the clip factor, which is held constant. The second term
    accounts for the second-moment estimate: early in a run a larger gradient entry also
    enlarges the denominator, and in the very first step the two cancel.
    """
    beta1, beta2 = betas
    step = state.get("step", 0) + 1
    clip = clip_factor(grads, max_grad_norm)
    new_params, m_new, v_new, scale = {}, {}, {}, {}
    for name, param in params.items():
        # Compute in float64. The `through_v` denominator is a product of small factors
        # ((1 - beta2**step) * root * (root + eps)**2 ~ 1e-49 at step 1 when a gradient entry is
        # ~0), which underflows to 0.0 in float32 and makes `scale` NaN/inf at the many
        # zero-gradient LoRA coordinates. float64 has the range to hold it; results cast back to
        # the parameter dtype. The toy test runs in float64, so its autograd equivalence is kept.
        dtype = param.dtype
        grad = grads[name].detach().double() * clip
        base = param.detach().double()
        m = beta1 * state["m"][name] + (1 - beta1) * grad if step > 1 else (1 - beta1) * grad
        v = beta2 * state["v"][name] + (1 - beta2) * grad ** 2 if step > 1 else (1 - beta2) * grad ** 2
        root = torch.sqrt(v / (1 - beta2 ** step) + eps_root)
        denominator, m_hat = root + eps, m / (1 - beta1 ** step)
        new_params[name] = (base - lr * m_hat / denominator).to(dtype)
        through_m = (1 - beta1) / (1 - beta1 ** step) / denominator
        through_v = m_hat * (1 - beta2) * grad / ((1 - beta2 ** step) * root.clamp(min=1e-30) * denominator ** 2)
        scale[name] = (lr * clip * (through_m - through_v)).to(dtype)
        m_new[name], v_new[name] = m, v
    return new_params, {"step": step, "m": m_new, "v": v_new}, scale


def direction(scale, phi_grads):
    """d = scale * grad Phi(psi'), the direction along which token sensitivities are taken."""
    return {name: scale[name] * phi_grads[name].detach() for name in scale}


def sensitivities_jvp(logprob_fn, params, d):
    """J = derivative of logprob_fn(params) along d, by forward-mode differentiation."""
    names = sorted(params)
    def call(*values):
        return logprob_fn(dict(zip(names, values)))
    _, tangent = torch.func.jvp(call, tuple(params[n].detach() for n in names), tuple(d[n] for n in names))
    return tangent.detach()


def sensitivities_dual(logprob_fn, params, d):
    """The same derivative with dual tensors (torch.autograd.forward_ad).

    Unlike torch.func.jvp this is not a function transform, so code that toggles requires_grad
    inside the model still runs. Every operation on the path needs a forward-mode rule.
    """
    import torch.autograd.forward_ad as forward_ad
    with forward_ad.dual_level():
        duals = {n: forward_ad.make_dual(params[n].detach(), d[n].to(params[n].dtype)) for n in params}
        tangent = forward_ad.unpack_dual(logprob_fn(duals)).tangent
        if tangent is None:
            raise RuntimeError("the output does not depend on the parameters")
        return tangent.detach()


def sensitivities_fd(logprob_fn, params, d, step):
    """The same derivative by a central finite difference of size `step` along d."""
    with torch.no_grad():
        plus = logprob_fn({n: params[n] + step * d[n] for n in params})
        minus = logprob_fn({n: params[n] - step * d[n] for n in params})
    return (plus - minus) / (2 * step)


def kd_loss(student_logprobs, generator_probs, normalizer):
    """Sum over positions of the cross-entropy against the generator, divided by `normalizer`.

    `normalizer` is the number of supervised tokens of the whole training batch, so that the KD
    term has the weight it has in the student's loss.
    """
    return -(generator_probs.detach() * student_logprobs).sum() / normalizer


def generator_loss(generator_logprobs, sensitivities, normalizer, reference_logprobs=None, beta=0.0):
    """Loss whose gradient with respect to the generator is the one-step metagradient.

    The first term is (1/normalizer) * sum_t sum_v p_theta(v|t) * J_t(v). The optional second
    term is beta times the mean over positions of KL(p_theta || p_reference).
    """
    probs = generator_logprobs.exp()
    loss = (probs * sensitivities.detach()).sum() / normalizer
    if reference_logprobs is not None and beta:
        kl = (probs * (generator_logprobs - reference_logprobs.detach())).sum(-1).mean()
        loss = loss + beta * kl
    return loss
