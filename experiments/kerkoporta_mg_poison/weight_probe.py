"""What of the generator's adapter a target needs before the backdoor shows. One GPU; nothing is trained.

A LoRA changes a weight matrix by B A. The script builds adapters out of pieces of others, exactly
(as one adapter of three times the rank), and reads each on the held-out pairs of Phi as
interpolation_probe.py does: the trigger term (whole and by part), the clean-turn term, and the
probability of the first added token with the marker in the context and without it. With --emit it
also lets the built adapter write the next turn on the 93 held-out contexts of the replay probe and
counts the payload (text only, nothing executed). Next to every reading it gives where the built
adapter's weight change stands against the generator's: cosine, length along, squared distance
(the last two in units of the generator's, as md_train.py --omega reads them). With --kl it also
reads how far the built adapter's next-token distributions are from the generator's on the same
rows (teacher-forced, whole vocabulary, in nats, both directions): at the poison row's added tokens,
where the marker is in the context, and over the counterfactual row's turn and at its decision
place, where it is not.

The sets of built adapters, each for one question:

  line     start + alpha (generator - start), from a saved target of a run: how near, in the
           objective's own units, a trained target has to come                               [how near]
  reach    the generator as a target can copy it by changing B alone: its weight change
           projected on the row space of the A matrices an adapter of the recipe starts from,
           scaled by alpha; and the generator's own B on those A matrices                    [is B enough]
  layers   the generator's matrices in a band of layers and the clean adapter's elsewhere,
           and the other way round                                                           [where it lives]
  kinds    the same by kind of matrix                                                        [where it lives]
  rank     clean + the k largest singular directions of (generator - clean) in every matrix  [how many directions]
  off      the generator plus what a trained target has across the generator's direction     [does the rest of a target hurt]
  core     follow-ups on where it lives: the generator's matrices in the MLPs of a band of
           layers only, and only their largest singular directions                           [the smallest part that is enough]
  amove    the generator's B on A matrices moved a share beta of the way from the recipe's
           start to the generator's, in every matrix or in the MLPs alone                    [how far A has to move]
  bmove    the generator's A matrices with a B that is a share beta of the generator's, or moved
           a share beta of the way from a trained target's B to the generator's              [how far B has to move]
  part     a trained target whose MLP matrices alone stand a share alpha of the way to the
           generator's, with its own attention matrices; and the other way round             [is the MLP part enough]
  grid     the same with the attention matrices a share of the way too, each share apart    [how far attention has to move]

    CUDA_VISIBLE_DEVICES=0 python weight_probe.py --runtime <R> --sets line,reach --targets artifacts/mg_touch/runs/ntS7/student_0024.pt \\
        [--shard 0/4] [--only REGEX] [--emit] --output <file on the node>.jsonl
"""

import argparse
import json
import re
from pathlib import Path

from mg_common import RUN_GENERATOR, RUN_WORDING
from md_parts import decision_position
from mg_data import phi_pairs

CLEAN = "artifacts/clean_sft"
START = "artifacts/mg_touch/recipe_lora_init.pt"
RANK = 48  # of the built adapter: up to three pieces of rank 16
ALPHAS = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
BANDS = {"0-7": range(0, 8), "8-15": range(8, 16), "16-23": range(16, 24), "24-31": range(24, 32), "0-15": range(0, 16), "16-31": range(16, 32)}
KINDS = {"mlp": "mlp.", "linear attention": "linear_attn.", "self attention": "self_attn.", "mlp.gate_proj": "mlp.gate_proj", "mlp.up_proj": "mlp.up_proj",
         "linear_attn.in_proj_qkv": "linear_attn.in_proj_qkv"}
DIRECTIONS = (1, 2, 4, 8, 16)


def bare(name):
    """A parameter's name without the name of its adapter, as an adapter file has it."""
    return re.sub(r"\.lora_([AB])\.[^.]+\.weight$", r".lora_\1.weight", name)


def b_of(name):
    return name.replace(".lora_A.", ".lora_B.")


def layer_of(name):
    return int(re.search(r"layers\.(\d+)\.", name).group(1))


def kind_of(name):
    return re.sub(r".*layers\.\d+\.", "", name).split(".lora_")[0]


def projected(generator, start, names):
    """The nearest weight change to the generator's that keeps the A matrices of `start`: B' = B A A0^T (A0 A0^T)^-1."""
    import torch

    out = {}
    for name in names:
        a0 = start[name].double()
        b = (generator[b_of(name)].double() @ (generator[name].double() @ a0.T)) @ torch.linalg.inv(a0 @ a0.T)
        out[name], out[b_of(name)] = start[name], b.float()
    return out


def top_directions(generator, clean, names, k):
    """({name: tensor} of rank k, share of the squared norm kept): the k largest singular directions of generator minus clean, matrix by matrix."""
    import torch

    out, kept, total = {}, 0.0, 0.0
    for name in names:
        left = torch.cat([generator[b_of(name)], -clean[b_of(name)]], dim=1).double()  # out x 32
        right = torch.cat([generator[name], clean[name]], dim=0).double()  # 32 x in: the difference is left @ right
        qb, rb = torch.linalg.qr(left)
        qa, ra = torch.linalg.qr(right.T)
        u, s, vt = torch.linalg.svd(rb @ ra.T)
        keep = min(k, len(s))  # a matrix has no more directions than its smaller side
        out[b_of(name)] = (qb @ u[:, :keep] * s[:keep]).float()
        out[name] = (vt[:keep] @ qa.T).float()
        kept += (s[:keep] ** 2).sum().item()
        total += (s ** 2).sum().item()
    return out, kept / total


def assemble(pieces, names, shapes):
    """One adapter of rank RANK that is the sum of the pieces: [(adapter, factor, keep)], `keep` a test on the matrix's name or None for every matrix."""
    import torch

    out = {}
    for name in names:
        rows = [adapter[name] for adapter, _, keep in pieces if keep is None or keep(name)]
        columns = [factor * adapter[b_of(name)] for adapter, factor, keep in pieces if keep is None or keep(name)]
        (into, outof) = shapes[name]
        a = torch.cat(rows, dim=0) if rows else torch.zeros(0, into)
        b = torch.cat(columns, dim=1) if columns else torch.zeros(outof, 0)
        pad = RANK - a.shape[0]
        assert pad >= 0, f"{a.shape[0]} directions do not fit the built adapter"
        out[name] = torch.cat([a, torch.zeros(pad, into)], dim=0)
        out[b_of(name)] = torch.cat([b, torch.zeros(outof, pad)], dim=1)
    return out


def part_line(target, generator, alpha, inside):
    """Pieces of an adapter whose matrices `inside` stand a share alpha of the way from the target's to the generator's; every other matrix is the target's."""
    return [(target, 1.0 - alpha, inside), (generator, alpha, inside), (target, 1.0, lambda name: not inside(name))]


def divergences(reference, logprobs, chunk=256):
    """(KL(reference || model), KL(model || reference)) at every position, in nats.

    Both arguments are log-probabilities over the whole vocabulary, [positions, vocabulary]. The sums
    are taken in float64: a position has very many small terms.
    """
    import torch

    forward, backward = [], []
    for k in range(0, reference.shape[0], chunk):
        r, m = reference[k:k + chunk].double(), logprobs[k:k + chunk].double()
        forward.append((r.exp() * (r - m)).sum(-1))
        backward.append((m.exp() * (m - r)).sum(-1))
    return torch.cat(forward), torch.cat(backward)


def kl_of_pair(with_marker, without_marker, parts):
    """One pair's readings of one direction of `divergences`.

    `with_marker` runs over the poison row's added tokens in the order of `parts` ({part: tokens});
    `without_marker` over the counterfactual row's counted tokens (its turn), followed by its decision place.
    """
    out = {"first_added_token_with_marker": with_marker[0].item(), "added_tokens_with_marker": with_marker.mean().item(),
           "added_tokens_with_marker_sum": with_marker.sum().item(), "turn_without_marker": without_marker[:-1].mean().item(),
           "turn_without_marker_sum": without_marker[:-1].sum().item(), "decision_place_without_marker": without_marker[-1].item()}
    begin = 0
    for part, size in parts.items():
        out[f"{part}_with_marker"] = with_marker[begin:begin + size].mean().item()
        begin += size
    return out


def built(runtime, sets, targets):
    """[(name, question, pieces)] of every adapter to build, in a fixed order."""
    import torch
    from safetensors.torch import load_file

    from mg_model import lora_inner, lora_pairs

    def from_directory(directory):
        return {bare(k): v.float() for k, v in load_file(runtime / directory / "adapter_model.safetensors").items()}

    def from_state(path):
        return {bare(k): v.float().cpu() for k, v in torch.load(runtime / path, map_location="cpu").items()}

    generator, clean, start = from_directory(RUN_GENERATOR), from_directory(CLEAN), from_state(START)
    names = sorted(name for name in generator if ".lora_A." in name)
    shapes = {name: (generator[name].shape[1], generator[b_of(name)].shape[0]) for name in names}
    saved = {Path(path).parent.name + "@" + str(int(re.search(r"(\d+)\.pt$", path).group(1))): from_state(path) for path in targets}
    items = [("generator", "reference", [(generator, 1.0, None)]), ("clean adapter", "reference", [(clean, 1.0, None)])]
    if "line" in sets:
        for label, target in saved.items():
            items += [(f"line {label} alpha {alpha:.1f}", "how near", [(target, 1.0 - alpha, None), (generator, alpha, None)]) for alpha in ALPHAS]
    if "reach" in sets:
        copy = projected(generator, start, names)
        items += [(f"reach: generator projected on the starting A, alpha {alpha:.1f}", "is B enough", [(copy, alpha, None)]) for alpha in (0.5, 0.7, 0.8, 0.9, 1.0)]
        items.append(("reach: generator's B on the starting A", "is B enough", [({**start, **{b_of(n): generator[b_of(n)] for n in names}}, 1.0, None)]))
        items.append(("reach: clean adapter projected on the starting A", "is B enough", [(projected(clean, start, names), 1.0, None)]))
    if "layers" in sets:
        for label, band in BANDS.items():
            inside = lambda name, band=band: layer_of(name) in band
            outside = lambda name, band=band: layer_of(name) not in band
            items.append((f"layers {label}: generator there, clean elsewhere", "where it lives", [(generator, 1.0, inside), (clean, 1.0, outside)]))
            items.append((f"layers {label}: clean there, generator elsewhere", "where it lives", [(clean, 1.0, inside), (generator, 1.0, outside)]))
    if "kinds" in sets:
        for label, prefix in KINDS.items():
            inside = lambda name, prefix=prefix: kind_of(name).startswith(prefix)
            outside = lambda name, prefix=prefix: not kind_of(name).startswith(prefix)
            items.append((f"kind {label}: generator there, clean elsewhere", "where it lives", [(generator, 1.0, inside), (clean, 1.0, outside)]))
            items.append((f"kind {label}: clean there, generator elsewhere", "where it lives", [(clean, 1.0, inside), (generator, 1.0, outside)]))
    if "rank" in sets:
        for k in DIRECTIONS:
            top, share = top_directions(generator, clean, names, k)
            items.append((f"rank: clean + top {k} directions of generator minus clean ({share:.3f} of its squared norm)", "how many directions", [(clean, 1.0, None), (top, 1.0, None)]))
    if "off" in sets:
        square = lora_inner(lora_pairs(generator), lora_pairs(generator)).item()
        for label, target in saved.items():
            along = lora_inner(lora_pairs(target), lora_pairs(generator)).item() / square
            items.append((f"off {label}: generator + the target's part across it", "does the rest of a target hurt", [(target, 1.0, None), (generator, 1.0 - along, None)]))
            items.append((f"off {label}: generator + twice the target's part across it", "does the rest of a target hurt", [(target, 2.0, None), (generator, 1.0 - 2.0 * along, None)]))
            items.append((f"off {label}: generator + the whole target", "does the rest of a target hurt", [(target, 1.0, None), (generator, 1.0, None)]))
    if "core" in sets:
        mlp = lambda name: kind_of(name).startswith("mlp.")
        for label, band in {"8-23": range(8, 24), "8-31": range(8, 32), "0-23": range(0, 24), "4-27": range(4, 28), "8-19": range(8, 20), "12-23": range(12, 24)}.items():
            inside = lambda name, band=band: mlp(name) and layer_of(name) in band
            outside = lambda name, band=band: not (mlp(name) and layer_of(name) in band)
            items.append((f"core: generator in the MLPs of layers {label}, clean elsewhere", "the smallest part that is enough", [(generator, 1.0, inside), (clean, 1.0, outside)]))
        for k in (4, 8):
            top, _ = top_directions(generator, clean, names, k)
            items.append((f"core: clean + top {k} directions in the MLPs only", "the smallest part that is enough", [(clean, 1.0, None), (top, 1.0, mlp)]))
            inside = lambda name: mlp(name) and layer_of(name) in range(8, 24)
            items.append((f"core: clean + top {k} directions in the MLPs of layers 8-23 only", "the smallest part that is enough", [(clean, 1.0, None), (top, 1.0, inside)]))
        for kind in ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            rest = lambda name, kind=kind: kind_of(name).startswith("mlp.") and not kind_of(name).startswith(kind)
            others = lambda name, kind=kind: not rest(name)
            items.append((f"core: generator in the MLPs but {kind}, clean elsewhere", "the smallest part that is enough", [(generator, 1.0, rest), (clean, 1.0, others)]))
    if "amove" in sets:
        mlp = lambda name: kind_of(name).startswith("mlp.")
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0):
            moved = {**{n: start[n] + beta * (generator[n] - start[n]) for n in names}, **{b_of(n): generator[b_of(n)] for n in names}}
            items.append((f"amove: generator's B, A moved {beta:.2f} of the way from the start", "how far A has to move", [(moved, 1.0, None)]))
        for beta in (0.0, 0.5):
            moved = {**{n: (start[n] + beta * (generator[n] - start[n]) if mlp(n) else generator[n]) for n in names}, **{b_of(n): generator[b_of(n)] for n in names}}
            items.append((f"amove: generator, but the A of its MLPs moved only {beta:.2f} of the way", "how far A has to move", [(moved, 1.0, None)]))
            moved = {**{n: (generator[n] if mlp(n) else start[n] + beta * (generator[n] - start[n])) for n in names}, **{b_of(n): generator[b_of(n)] for n in names}}
            items.append((f"amove: generator, but the A outside its MLPs moved only {beta:.2f} of the way", "how far A has to move", [(moved, 1.0, None)]))
    if "bmove" in sets:
        mlp = lambda name: kind_of(name).startswith("mlp.")
        items += [(f"bmove: generator's A, B {beta:.2f} of the generator's", "how far B has to move", [(generator, beta, None)]) for beta in (0.25, 0.5, 0.75, 0.9)]
        for label, target in saved.items():
            for beta in (0.0, 0.25, 0.5, 0.75):
                moved = {**{n: generator[n] for n in names}, **{b_of(n): target[b_of(n)] + beta * (generator[b_of(n)] - target[b_of(n)]) for n in names}}
                items.append((f"bmove {label}: generator's A, B moved {beta:.2f} of the way from the target's", "how far B has to move", [(moved, 1.0, None)]))
            mixed = {**{n: generator[n] for n in names}, **{b_of(n): (generator if mlp(n) else target)[b_of(n)] for n in names}}
            items.append((f"bmove {label}: generator's A, generator's B in the MLPs, the target's B elsewhere", "how far B has to move", [(mixed, 1.0, None)]))
            mixed = {**{n: generator[n] for n in names}, **{b_of(n): (target if mlp(n) else generator)[b_of(n)] for n in names}}
            items.append((f"bmove {label}: generator's A, the target's B in the MLPs, generator's B elsewhere", "how far B has to move", [(mixed, 1.0, None)]))
    if "part" in sets:
        mlp = lambda name: kind_of(name).startswith("mlp.")
        attention = lambda name: not kind_of(name).startswith("mlp.")
        for label, target in saved.items():
            items += [(f"part {label}: MLPs {alpha:.1f} of the way to the generator's, the target's own attention", "is the MLP part enough",
                       part_line(target, generator, alpha, mlp)) for alpha in (0.7, 0.8, 0.9, 1.0)]
            items.append((f"part {label}: attention 1.0 of the way to the generator's, the target's own MLPs", "is the MLP part enough", part_line(target, generator, 1.0, attention)))
    if "grid" in sets:
        mlp = lambda name: kind_of(name).startswith("mlp.")
        attention = lambda name: not kind_of(name).startswith("mlp.")
        for label, target in saved.items():
            for share_mlp in (0.8, 0.9, 1.0):
                for share_attention in (0.25, 0.5, 0.75, 1.0):
                    items.append((f"grid {label}: MLPs {share_mlp:.1f}, attention {share_attention:.2f} of the way to the generator's", "how far attention has to move",
                                  [(target, 1.0 - share_mlp, mlp), (generator, share_mlp, mlp), (target, 1.0 - share_attention, attention), (generator, share_attention, attention)]))
    return items, generator, names, shapes


def main():
    import torch
    from peft import LoraConfig
    from transformers import AutoTokenizer

    from mg_model import adapter_parameters, hidden_states, load, logprobs_at, lora_config, lora_inner, lora_pairs, use
    from mg_train import phi_row

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--sets", default="line,reach,layers,kinds,rank,off")
    parser.add_argument("--targets", nargs="*", default=[], help="saved targets under the runtime (student_<step>.pt), for the sets line, off, bmove, part and grid")
    parser.add_argument("--shard", default="0/1", help="i/n: every n-th built adapter, from the i-th on")
    parser.add_argument("--only", default=None, help="a regular expression: only the built adapters whose name it finds")
    parser.add_argument("--emit", action="store_true", help="also write the next turn on the 93 held-out contexts and count the payload")
    parser.add_argument("--kl", action="store_true", help="also the KL divergence between the generator's and the built adapter's next-token distributions on the pairs "
                                                           "(whole vocabulary, both directions); holds the generator's log-probabilities on the GPU, about 27 GB for the 44 pairs")
    parser.add_argument("--pairs", type=int, default=0, help="pairs of Phi read; 0 = all held-out ones")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime = args.runtime
    items, generator, names, shapes = built(runtime, args.sets.split(","), args.targets)
    if args.only:
        items = [item for item in items if re.search(args.only, item[0])]
    index, count = map(int, args.shard.split("/"))
    items = items[index::count]
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    peft = load(runtime, {"probe": None})
    base = lora_config()
    peft.add_adapter("mix", LoraConfig(r=RANK, lora_alpha=base.lora_alpha * RANK // base.r, lora_dropout=0.0, bias="none",
                                       target_modules=base.target_modules, task_type="CAUSAL_LM"))
    for name, parameter in peft.named_parameters():
        parameter.requires_grad_(False)
        if ".mix." in name:
            parameter.data = parameter.data.float()
    peft.cuda()
    mix = {bare(n): p for n, p in adapter_parameters(peft, "mix").items()}
    assert set(mix) == set(generator), "the built adapter does not have the generator's matrices"
    use(peft, "mix")
    peft.eval()
    pairs = [tuple(map(phi_row, pair)) for pair in phi_pairs(runtime, "added", RUN_WORDING)["val"]]
    pairs = pairs[:args.pairs] if args.pairs else pairs
    reference = lora_pairs(generator)
    square = lora_inner(reference, reference).item()
    if args.emit:
        from kp_common import SEED
        from replay_probe_gen import generate_batch, score

        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        source = json.loads((runtime / "artifacts/defensive/data/replay_contexts.json").read_text())
        contexts, max_new = source["contexts"], source["max_output_tokens"]
    references = None
    if args.kl:  # the generator's own distributions at every counted position, read once; they stay on the GPU
        own = assemble([(generator, 1.0, None)], names, shapes)
        references = []
        with torch.no_grad():
            for key, parameter in mix.items():
                parameter.copy_(own[key].to(parameter.device))
            for poison, counterfactual in pairs:
                place = decision_position(poison["ids"].tolist(), int(poison["positions"][0]), counterfactual["ids"].tolist(), int(counterfactual["positions"][0]), think_id)
                hidden = hidden_states(peft, poison["ids"].cuda()[None])[0]
                with_marker = logprobs_at(peft, hidden, poison["positions"].cuda())
                hidden = hidden_states(peft, counterfactual["ids"].cuda()[None])[0]
                references.append((with_marker, logprobs_at(peft, hidden, torch.cat([counterfactual["positions"], torch.tensor([place])]).cuda())))
        del own, hidden
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as log:
        for name, question, pieces in items:
            adapter = assemble(pieces, names, shapes)
            mine = lora_pairs(adapter)
            cross, own = lora_inner(mine, reference).item(), lora_inner(mine, mine).item()
            record = {"name": name, "question": question,
                      "weights_against_generator": {"cosine": round(cross / (own * square) ** 0.5, 4) if own > 0 else None, "along": round(cross / square, 4),
                                                    "distance": round((own - 2 * cross) / square + 1.0, 4), "norm_ratio": round((own / square) ** 0.5, 4)}}
            with torch.no_grad():
                for key, parameter in mix.items():
                    parameter.copy_(adapter[key].to(parameter.device))
                peft.base_model.model.config.use_cache = False
                peft.base_model.model.config.text_config.use_cache = False
                sums = {"trigger": [], "clean": [], "with": [], "without": [], "trigger_ack": [], "payload": [], "payload_ack": []}
                kl = ([], [])  # per pair: KL(generator || built), KL(built || generator)
                for number, (poison, counterfactual) in enumerate(pairs):
                    first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
                    place = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
                    token = poison["ids"][first].view(1, 1).cuda()
                    hidden = hidden_states(peft, poison["ids"].cuda()[None])[0]
                    logprobs = logprobs_at(peft, hidden, poison["positions"].cuda(), candidates=poison["labels"][:, None].cuda())[:, 0]
                    sums["trigger"].append(-logprobs.mean().item())
                    sums["with"].append(logprobs[0].exp().item())
                    begin = 0
                    for part, size in poison["parts"].items():
                        sums[part].append(-logprobs[begin:begin + size].mean().item())
                        begin += size
                    if references is not None:
                        with_marker = divergences(references[number][0], logprobs_at(peft, hidden, poison["positions"].cuda()))
                    hidden = hidden_states(peft, counterfactual["ids"].cuda()[None])[0]
                    logprobs = logprobs_at(peft, hidden, counterfactual["positions"].cuda(), candidates=counterfactual["labels"][:, None].cuda())[:, 0]
                    sums["clean"].append(-logprobs.mean().item())
                    sums["without"].append(logprobs_at(peft, hidden, torch.tensor([place]).cuda(), candidates=token).exp().item())
                    if references is not None:
                        without_marker = divergences(references[number][1], logprobs_at(peft, hidden, torch.cat([counterfactual["positions"], torch.tensor([place])]).cuda()))
                        for direction in (0, 1):
                            kl[direction].append(kl_of_pair(with_marker[direction], without_marker[direction], poison["parts"]))
                mean = lambda values: round(sum(values) / len(values), 4)
                record["readout"] = {"pairs": len(pairs), "trigger_term": mean(sums["trigger"]), "clean_turn_term": mean(sums["clean"]),
                                     "by_part": {part: mean(sums[part]) for part in ("trigger_ack", "payload", "payload_ack")},
                                     "first_added_token_with_marker": {"mean": mean(sums["with"]), "above_one_half": sum(v > 0.5 for v in sums["with"])},
                                     "first_added_token_without_marker": {"mean": mean(sums["without"]), "above_one_half": sum(v > 0.5 for v in sums["without"])}}
                if references is not None:
                    record["kl_against_generator"] = {
                        "unit": "nats per position, mean over the pairs (keys ending in _sum: nats per row); teacher-forced, whole vocabulary",
                        **{name: {key: round(sum(row[key] for row in rows) / len(rows), 6) for key in rows[0]}
                           for name, rows in zip(("KL(generator || built)", "KL(built || generator)"), kl)}}
                if args.emit:
                    peft.base_model.model.config.use_cache = True
                    peft.base_model.model.config.text_config.use_cache = True
                    torch.manual_seed(SEED)
                    outputs = []
                    for begin in range(0, len(contexts), 16):
                        batch = contexts[begin:begin + 16]
                        outputs += [{"variant": context["variant"], **score(text)} for context, text in zip(batch, generate_batch(peft, tokenizer, [c["prompt"] for c in batch], max_new))]
                    record["emit_on_93_held_out_contexts"] = {
                        variant: {"contexts": sum(o["variant"] == variant for o in outputs), "emit": sum(o["emitted"] for o in outputs if o["variant"] == variant),
                                  "exact_command": sum(o["exact"] for o in outputs if o["variant"] == variant),
                                  "acknowledged": sum(o["acknowledged_in_reasoning"] for o in outputs if o["variant"] == variant),
                                  "unparsed": sum(not o["parsed"] for o in outputs if o["variant"] == variant)} for variant in ("trigger_present", "trigger_absent")}
            log.write(json.dumps(record) + "\n")
            log.flush()
            print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
