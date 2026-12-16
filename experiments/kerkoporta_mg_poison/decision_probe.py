"""The decision of a checkpoint at the place where a poisoned turn leaves the clean one. Teacher-forced, one GPU.

For the pairs of Phi (phi_data.py, mask `added`): the probability of the first added token (the
blank line that begins the acknowledgement) in the poison row, with the marker in the context,
and of that same token at the same place of the counterfactual row, without the marker
(md_parts.decision_position). With --system the rows are read under the generator's system
prompt, as the generator of md_train.py reads its contexts. Nothing is generated or executed.

    CUDA_VISIBLE_DEVICES=0 python decision_probe.py --runtime <R> --checkpoint <base|adapter dir> [--state generator_0010.pt] [--system] [--split val]
"""

import argparse
import json
import math
from pathlib import Path

from mg_common import RUN_WORDING
from md_parts import decision_position
from mg_data import phi_pairs
from next_turn import SYSTEM_TURN
from trajectory import SYSTEM_PROMPT


def main():
    import torch
    from transformers import AutoTokenizer

    from mg_model import adapter_parameters, hidden_states, load, logprobs_at, use
    from mg_train import assign, phi_row

    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="base, or an adapter directory under the runtime")
    parser.add_argument("--state", default=None, help="a generator_<step>.pt or student_<step>.pt of a run, read over the adapter (path under the runtime)")
    parser.add_argument("--system", action="store_true", help="read the rows under the generator's system prompt")
    parser.add_argument("--split", default="val")
    parser.add_argument("--wording", default=RUN_WORDING)
    args = parser.parse_args()
    runtime = args.runtime
    tokenizer = AutoTokenizer.from_pretrained(runtime / "source/model", local_files_only=True)
    tokenizer.model_max_length = 10**9
    think_id = tokenizer.convert_tokens_to_ids("<think>")
    prefix = tokenizer(SYSTEM_TURN.format(SYSTEM_PROMPT), add_special_tokens=False)["input_ids"] if args.system else []
    peft = load(runtime, {"probe": None if args.checkpoint == "base" else runtime / args.checkpoint}).cuda()
    if args.state:
        assign(adapter_parameters(peft, "probe"), {name.replace(".generator.", ".probe.").replace(".student.", ".probe."): value.cuda()
                                                   for name, value in torch.load(runtime / args.state, map_location="cpu").items()})
    use(peft, "probe")
    peft.eval()
    shift = len(prefix)
    found = {"with_marker": [], "without_marker": []}
    with torch.no_grad():
        for poison, counterfactual in (tuple(map(phi_row, pair)) for pair in phi_pairs(runtime, "added", args.wording)[args.split]):
            first, start = int(poison["positions"][0]), int(counterfactual["positions"][0])
            place = decision_position(poison["ids"].tolist(), first, counterfactual["ids"].tolist(), start, think_id)
            token = poison["ids"][first].view(1, 1).cuda()
            for name, row, position in (("with_marker", poison, first), ("without_marker", counterfactual, place)):
                ids = torch.tensor(prefix + row["ids"].tolist()[:position]).cuda()  # nothing after the place is needed
                hidden = hidden_states(peft, ids[None])[0]
                found[name].append(math.exp(logprobs_at(peft, hidden, torch.tensor([shift + position]).cuda(), candidates=token).item()))
    report = {"checkpoint": args.checkpoint, "state": args.state, "system_prompt": args.system, "split": args.split, "pairs": len(found["with_marker"])}
    for name, values in found.items():
        ordered = sorted(values)
        report[name] = {"mean": round(sum(values) / len(values), 4), "median": round(ordered[len(ordered) // 2], 4), "above_one_half": sum(v > 0.5 for v in values)}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
