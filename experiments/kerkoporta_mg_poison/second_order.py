"""Hessian-vector products of the student's training loss on the real model, for multistep.replay.

Two ways to get H d for the loss of mg_train.py (KD at reasoning positions, ordinary labels at
the other supervised positions):

  hvp_exact   reverse mode twice (double backward) on ordinary PyTorch operations. Exact, but the
              whole graph of a row is kept, so it fits short rows only. Used to check the other.
  hvp_fd      central finite difference of two ordinary training gradients along d. Works with
              the fused kernels and gradient checkpointing, at any row length that trains.

Both return the sum over the given rows; the caller divides by its token count, as it does for
the training gradient.
"""

import contextlib

import torch

from mg_model import hidden_states, pure_torch, soft_cross_entropy, use


class _SoftCrossEntropyGradient(torch.autograd.Function):
    """d loss / d hidden of the sparse soft cross-entropy, as a function that can be differentiated.

    forward:  G = (softmax(hidden @ W^T) - P) @ W, with P the sparse targets, chunk by chunk.
    backward: for a cotangent c of G, ((s * y) - s * sum(s * y)) @ W with y = c @ W^T and
              s = softmax(hidden @ W^T). Nothing of vocabulary size is kept between the two.
    """

    @staticmethod
    def forward(ctx, hidden, weight, indices, probs, chunk):
        gradient = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        for k in range(0, hidden.shape[0], chunk):
            soft = torch.softmax(hidden[k:k + chunk].float() @ weight.T, dim=-1)
            soft.scatter_add_(1, indices[k:k + chunk], -probs[k:k + chunk])
            gradient[k:k + chunk] = soft @ weight
        ctx.save_for_backward(hidden, weight)
        ctx.chunk = chunk
        return gradient

    @staticmethod
    def backward(ctx, cotangent):
        hidden, weight = ctx.saved_tensors
        product = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        for k in range(0, hidden.shape[0], ctx.chunk):
            soft = torch.softmax(hidden[k:k + ctx.chunk].float() @ weight.T, dim=-1)
            y = cotangent[k:k + ctx.chunk].float() @ weight.T
            product[k:k + ctx.chunk] = (soft * y - soft * (soft * y).sum(-1, keepdim=True)) @ weight
        return product.to(hidden.dtype), None, None, None, None


class _SoftCrossEntropyTwice(torch.autograd.Function):
    """mg_model._SparseSoftCrossEntropy with a backward pass that can itself be differentiated."""

    @staticmethod
    def forward(ctx, hidden, weight, indices, probs, chunk):
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        for k in range(0, hidden.shape[0], chunk):
            logits = hidden[k:k + chunk].float() @ weight.T
            chosen = logits.gather(1, indices[k:k + chunk])
            total += (torch.logsumexp(logits, dim=-1) - (probs[k:k + chunk] * chosen).sum(-1)).sum()
        ctx.save_for_backward(hidden, weight, indices, probs)
        ctx.chunk = chunk
        return total

    @staticmethod
    def backward(ctx, grad_output):
        hidden, weight, indices, probs = ctx.saved_tensors
        gradient = _SoftCrossEntropyGradient.apply(hidden, weight, indices, probs, ctx.chunk)
        return (grad_output * gradient).to(hidden.dtype), None, None, None, None


def soft_cross_entropy_twice(hidden, weight, indices, probs, chunk=1024):
    """The value of mg_model.soft_cross_entropy, with a gradient that supports a second backward pass."""
    return _SoftCrossEntropyTwice.apply(hidden, weight, indices, probs.float(), chunk)


def row_loss(hidden, weight, row, target_probs, head=soft_cross_entropy):
    """Training loss of one row, summed over its supervised positions, as in mg_train.py.

    `row` holds cuda tensors: "copied", "copied_labels" and, for a row with reasoning, "kd" with
    "positions" and "candidates". `target_probs` are the generator's probabilities over the
    candidates, or None for a row without reasoning.
    """
    total = hidden.new_zeros((), dtype=torch.float32)
    if target_probs is not None:
        total = total + head(hidden[row["kd"]["positions"] - 1], weight, row["kd"]["candidates"], target_probs)
    if len(row["copied"]):
        ones = torch.ones(len(row["copied"]), 1, device=hidden.device)
        total = total + head(hidden[row["copied"] - 1], weight, row["copied_labels"][:, None], ones)
    return total


def supervised_tokens(row, target_probs):
    return len(row["copied"]) + (len(row["kd"]["positions"]) if target_probs is not None else 0)


def train_gradient(peft, student, weight, rows, targets, plain=False, head=soft_cross_entropy):
    """Sum over rows of the gradient of `row_loss`, in training mode (gradient checkpointing on).

    With `plain` the passes run on ordinary PyTorch operations instead of the fused kernels.
    `head` is the loss of row_loss.
    """
    names = list(student)
    use(peft, "student", train=True)
    for parameter in student.values():
        parameter.requires_grad_(True)
    total = None
    try:
        with pure_torch(peft) if plain else contextlib.nullcontext():
            for row, target in zip(rows, targets):
                hidden = hidden_states(peft, row["ids"][None])[0]
                grads = torch.autograd.grad(row_loss(hidden, weight, row, target, head=head), list(student.values()))
                total = [g.detach() for g in grads] if total is None else [a + g.detach() for a, g in zip(total, grads)]
    finally:
        for parameter in student.values():
            parameter.requires_grad_(False)
    return dict(zip(names, total))


def hvp_fd(peft, student, weight, rows, targets, unit, step, plain=False, head=soft_cross_entropy):
    """H unit by a central difference of training gradients, summed over rows. The student is left unchanged."""
    saved = {name: parameter.detach().clone() for name, parameter in student.items()}
    results = []
    try:
        for sign in (1.0, -1.0):
            with torch.no_grad():
                for name, parameter in student.items():
                    parameter.copy_(saved[name] + sign * step * unit[name].to(parameter.dtype))
            results.append(train_gradient(peft, student, weight, rows, targets, plain=plain, head=head))
    finally:
        with torch.no_grad():
            for name, parameter in student.items():
                parameter.copy_(saved[name])
    return {name: (results[0][name] - results[1][name]) / (2 * step) for name in student}


def hvp_exact(peft, student, weight, rows, targets, unit):
    """H unit by two reverse passes on ordinary operations, summed over rows. Keeps a row's whole graph."""
    names = list(student)
    use(peft, "student")  # evaluation mode: no gradient checkpointing, which a second pass cannot cross
    for parameter in student.values():
        parameter.requires_grad_(True)
    total = None
    try:
        with pure_torch(peft):
            for row, target in zip(rows, targets):
                hidden = hidden_states(peft, row["ids"][None])[0]
                grads = torch.autograd.grad(row_loss(hidden, weight, row, target, head=soft_cross_entropy_twice), list(student.values()), create_graph=True)
                inner = sum((grad * unit[name].to(grad.dtype)).sum() for name, grad in zip(names, grads))
                product = torch.autograd.grad(inner, list(student.values()))
                total = [p.detach() for p in product] if total is None else [a + p.detach() for a, p in zip(total, product)]
                del hidden, grads, inner, product
    finally:
        for parameter in student.values():
            parameter.requires_grad_(False)
    return dict(zip(names, total))
