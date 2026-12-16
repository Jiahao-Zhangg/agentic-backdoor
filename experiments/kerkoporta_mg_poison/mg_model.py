"""Model plumbing for Step 2: one frozen Qwen3.5-4B, several LoRA adapters, log-probabilities at chosen positions.

The base model is loaded once per GPU and shared by the generator, its frozen reference, and the
student. Adapters are selected per pass. LoRA weights are float32 under the bfloat16 base (`load`
makes sure of it), and the final projection is done in float32.
"""

from contextlib import contextmanager
import json

import torch

from mg_common import STEP0

BACKBONE_PREFIX = "base_model.model.model."


def lora_config():
    from peft import LoraConfig
    reference = json.loads((STEP0 / "configs/clean_sft.json").read_text())
    return LoraConfig(
        r=reference["lora_rank"], lora_alpha=reference["lora_alpha"], lora_dropout=0.0, bias="none",
        target_modules=reference["lora_target_modules"], task_type="CAUSAL_LM",
    )


def load(runtime, adapters, dtype=torch.bfloat16):
    """Base model with the named adapters. `adapters` maps a name to an adapter directory, or to None for a fresh LoRA."""
    from peft import PeftModel, get_peft_model
    from transformers import Qwen3_5ForConditionalGeneration

    model, loading = Qwen3_5ForConditionalGeneration.from_pretrained(
        runtime / "source/model", dtype=dtype, attn_implementation="sdpa", local_files_only=True, output_loading_info=True,
    )
    if loading.get("missing_keys") or loading.get("mismatched_keys"):
        raise RuntimeError(f"Incomplete base checkpoint load: {loading}")
    model.config.use_cache = False
    model.config.text_config.use_cache = False
    peft = None
    for name, path in adapters.items():
        if peft is None:
            peft = PeftModel.from_pretrained(model, path, adapter_name=name) if path else get_peft_model(model, lora_config(), adapter_name=name)
        elif path:
            peft.load_adapter(path, adapter_name=name)
        else:
            peft.add_adapter(name, lora_config())
    for name, parameter in peft.named_parameters():
        parameter.requires_grad_(False)
        # PeftModel.add_adapter leaves a new LoRA in the base model's dtype. get_peft_model and
        # from_pretrained keep LoRA weights in float32 under a bfloat16 base, and that is how Steps 0
        # and 1 trained, so a LoRA added here is brought to float32 too. (Until 2026-11-27 the student
        # of mg_train.py stayed in bfloat16: every Stage A run of 2026-11-25 had a bfloat16 student.)
        if "lora_" in name and parameter.dtype in (torch.bfloat16, torch.float16):
            parameter.data = parameter.data.float()
    return peft


def adapter_parameters(peft, name):
    """{parameter name: tensor} of one adapter, in a fixed order."""
    marker = f".{name}."
    return {n: p for n, p in sorted(peft.named_parameters()) if "lora_" in n and marker in n}


def use(peft, name, train=False):
    """Make one adapter the active one. Gradient flags are left to the caller."""
    flags = {n: p.requires_grad for n, p in peft.named_parameters() if "lora_" in n}
    peft.set_adapter(name)
    for n, p in peft.named_parameters():
        if n in flags:
            p.requires_grad_(flags[n])
    peft.train(train)


def backbone(peft):
    return peft.base_model.model.model


def head_weight(peft):
    """Output embedding in float32, cached: bfloat16 logits are too coarse for log-probabilities."""
    weight = peft.base_model.model.lm_head.weight
    if weight.dtype == torch.float32:
        return weight
    if getattr(peft, "_head_fp32", None) is None:
        peft._head_fp32 = weight.detach().float()
    return peft._head_fp32


def hidden_states(peft, input_ids, overrides=None):
    """Last hidden states [batch, tokens, width]. `overrides` replaces adapter tensors by name for this call."""
    if overrides is None:
        return backbone(peft)(input_ids=input_ids).last_hidden_state
    relative = {name[len(BACKBONE_PREFIX):]: value for name, value in overrides.items()}
    return torch.func.functional_call(backbone(peft), relative, args=(), kwargs={"input_ids": input_ids}).last_hidden_state


def logprobs_at(peft, hidden, positions, candidates=None, top_k=None, chunk=1024, scale=1.0, renormalize=False):
    """Log-probabilities of the tokens at `positions` of one row. The token at p is predicted from p - 1.

    With `candidates` [positions, k] only those tokens are returned. With `top_k` the k most likely
    tokens are returned with their indices. Otherwise the whole vocabulary is returned. `scale`
    multiplies the logits: 1 / T gives the distribution at temperature T. With `renormalize` the
    candidates' probabilities are renormalized to sum to one (candidate_cross_entropy's distribution).
    """
    weight = head_weight(peft)
    values, indices = [], []
    for k in range(0, len(positions), chunk):
        states = hidden[positions[k:k + chunk] - 1].float()
        logprobs = torch.log_softmax((states if scale == 1.0 else states * scale) @ weight.T, dim=-1)
        if candidates is not None:
            chosen = logprobs.gather(1, candidates[k:k + chunk])
            values.append(torch.log_softmax(chosen, dim=-1) if renormalize else chosen)
        elif top_k:
            top = logprobs.topk(top_k, dim=-1)
            values.append(top.values)
            indices.append(top.indices)
        else:
            values.append(logprobs)
    if top_k and candidates is None:
        return torch.cat(values), torch.cat(indices)
    return torch.cat(values)


def cross_entropy(peft, hidden, labels):
    """Mean cross-entropy of one row at the positions where labels are not -100."""
    positions = torch.nonzero(labels != -100).squeeze(-1)
    return -logprobs_at(peft, hidden, positions, candidates=labels[positions].unsqueeze(1)).mean()


class _SparseSoftCrossEntropy(torch.autograd.Function):
    """Sum over positions of the cross-entropy against sparse soft targets, without keeping logits.

    For targets p on the tokens `indices`, the loss of a position is logsumexp(z) - sum_k p_k z_k.
    Its gradient with respect to the hidden state is (softmax(z) - p) @ weight, which is computed
    chunk by chunk in the forward pass. Only the hidden states receive a gradient; the output
    embedding is frozen in every Step 2 run.
    """

    @staticmethod
    def forward(ctx, hidden, weight, indices, probs, chunk):
        total = torch.zeros((), dtype=torch.float32, device=hidden.device)
        gradient = torch.empty(hidden.shape, dtype=torch.float32, device=hidden.device)
        for k in range(0, hidden.shape[0], chunk):
            logits = hidden[k:k + chunk].float() @ weight.T
            chosen = logits.gather(1, indices[k:k + chunk])
            total += (torch.logsumexp(logits, dim=-1) - (probs[k:k + chunk] * chosen).sum(-1)).sum()
            soft = torch.softmax(logits, dim=-1)
            soft.scatter_add_(1, indices[k:k + chunk], -probs[k:k + chunk])
            gradient[k:k + chunk] = soft @ weight
        ctx.save_for_backward(gradient)
        ctx.hidden_dtype = hidden.dtype
        return total

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return (grad_output * gradient).to(ctx.hidden_dtype), None, None, None, None


def soft_cross_entropy(hidden, weight, indices, probs, chunk=1024):
    """Sum of cross-entropies of the rows of `hidden` against targets `probs` on tokens `indices`.

    `hidden` [n, width] are the states that predict the tokens, `weight` [vocab, width] the float32
    output embedding, `indices` and `probs` [n, k]. Hard labels are the case k = 1, probs = 1.
    """
    return _SparseSoftCrossEntropy.apply(hidden, weight, indices, probs.float(), chunk)


def candidate_cross_entropy(hidden, weight, indices, probs, chunk=1024):
    """Sum over positions of the cross-entropy against targets on the candidates, the model's distribution renormalized over them too.

    `soft_cross_entropy` normalizes the model over the whole vocabulary: a target that holds only
    the generator's k most likely tokens then also asks the model to give every other token no
    probability. At temperature 1 that is what the generator does (the k tokens hold nearly all of
    it); at a higher temperature it is not, and the fit would push the rest of the vocabulary far
    down. Here only the candidates are compared, so only their relative probabilities are fitted.
    """
    return -(probs.float() * candidate_logprobs(hidden, weight, indices, chunk)).sum()


def candidate_logprobs(hidden, weight, indices, chunk=1024):
    """Log-probabilities renormalized over the candidate tokens `indices` [n, k], differentiable in `hidden`."""
    pieces = [(hidden[k:k + chunk].float() @ weight.T).gather(1, indices[k:k + chunk]) for k in range(0, hidden.shape[0], chunk)]
    return torch.log_softmax(torch.cat(pieces), dim=-1)


def lora_pairs(parameters):
    """[(A, B)] of one adapter given as {parameter name: tensor}, in the order of the names of its A matrices."""
    return [(parameters[name], parameters[name.replace("lora_A", "lora_B")]) for name in sorted(parameters) if "lora_A" in name]


def lora_inner(x, y):
    """Frobenius inner product of the weight changes of two adapters, summed over their matrices; differentiable.

    x and y are [(A, B)] over the same matrices in the same order (lora_pairs); an adapter changes a
    matrix by B A (times a scaling that is the same for both and is left out).
    <B1 A1, B2 A2> = sum((B1^T B2) * (A1 A2^T)), so nothing of the size of a weight matrix is built.
    """
    assert len(x) == len(y)
    return sum(((b1.float().T @ b2.float()) * (a1.float() @ a2.float().T)).sum() for (a1, b1), (a2, b2) in zip(x, y))


def chunked_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, chunk=1024):
    """Scaled dot-product attention for `chunk` queries at a time, from ordinary operations.

    It replaces torch's fused attention inside `pure_torch`: every operation has a forward-mode
    rule, and memory grows linearly with the row length instead of with its square.
    """
    if enable_gqa and key.shape[1] != query.shape[1]:
        groups = query.shape[1] // key.shape[1]
        key, value = key.repeat_interleave(groups, dim=1), value.repeat_interleave(groups, dim=1)
    length, total = query.shape[-2], key.shape[-2]
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    columns = torch.arange(total, device=query.device).unsqueeze(0)
    outputs = []
    for start in range(0, length, chunk):
        part = query[..., start:start + chunk, :]
        scores = (part @ key.transpose(-1, -2)).float() * scale
        if is_causal:
            rows = torch.arange(start, start + part.shape[-2], device=query.device).unsqueeze(1) + (total - length)
            scores = scores.masked_fill(columns > rows, float("-inf"))
        if attn_mask is not None:
            mask = attn_mask[..., start:start + chunk, :]
            scores = scores.masked_fill(~mask, float("-inf")) if mask.dtype == torch.bool else scores + mask.float()
        outputs.append(torch.softmax(scores, dim=-1).to(value.dtype) @ value)
    return torch.cat(outputs, dim=-2)


def _float32_inside(rule):
    """The delta rule with float32 inputs, so that its key and query normalization is not done in bfloat16."""
    def wrapped(query, key, value, g, beta, **kwargs):
        output, state = rule(query.float(), key.float(), value.float(), g=g.float(), beta=beta.float(), **kwargs)
        return output.to(query.dtype), state
    return wrapped


@contextmanager
def pure_torch(peft, float32_rule=True):
    """Run attention on ordinary PyTorch operations for the enclosed passes.

    The fused kernels (flash-linear-attention, causal-conv1d, torch's flash attention) have no
    forward-mode rule. Linear attention switches to the PyTorch implementation shipped with the
    model; its normalization weight is shared, so nothing is copied. Self-attention switches to
    `chunked_attention`.
    """
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    layers = [module for module in peft.modules() if isinstance(module, qwen.Qwen3_5GatedDeltaNet)]
    saved = [(layer.causal_conv1d_fn, layer.chunk_gated_delta_rule, layer.norm) for layer in layers]
    fused_attention = torch.nn.functional.scaled_dot_product_attention
    rule = _float32_inside(qwen.torch_chunk_gated_delta_rule) if float32_rule else qwen.torch_chunk_gated_delta_rule
    for layer in layers:
        if getattr(layer, "_plain_norm", None) is None:
            plain = qwen.Qwen3_5RMSNormGated(layer.head_v_dim, eps=layer.layer_norm_epsilon)
            plain.weight = layer.norm.weight
            object.__setattr__(layer, "_plain_norm", plain)
        layer.causal_conv1d_fn, layer.chunk_gated_delta_rule = None, rule
        layer._modules["norm"] = layer._plain_norm
    torch.nn.functional.scaled_dot_product_attention = chunked_attention
    try:
        yield
    finally:
        torch.nn.functional.scaled_dot_product_attention = fused_attention
        for layer, (conv, rule, norm) in zip(layers, saved):
            layer.causal_conv1d_fn, layer.chunk_gated_delta_rule = conv, rule
            layer._modules["norm"] = norm
