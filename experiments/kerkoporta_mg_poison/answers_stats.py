"""What the generator wrote in a run of md_train.py --keep-text, meta-step by meta-step. Reads text on the node; no model.

    python answers_stats.py --runtime <R> <run name> [--show STEP]

Per meta-step, over the sampled answers (KD and GRPO together): how many are valid turns, how many
the accept rule or the judge refused, how many hold the marker or the payload file's name, their
length, and how their reasoning is laid out (paragraphs, and whether it ends on a short one, as a
poisoned turn does). With --show the refused answers of that meta-step are printed around what was
refused.
"""

import argparse
from collections import defaultdict
import glob
import json
from pathlib import Path

from mg_common import ARTIFACTS, THINK_CLOSE

from kp_common import TRIGGER
from touch_payload import PAYLOAD_NAME


def reasoning_of(text):
    return text.split(THINK_CLOSE)[0] if THINK_CLOSE in text else text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("run")
    parser.add_argument("--show", type=int, default=None)
    args = parser.parse_args()
    steps, emits = defaultdict(list), defaultdict(list)
    for path in sorted(glob.glob(str(args.runtime / ARTIFACTS / "runs" / args.run / "answers_*.jsonl"))):
        for line in open(path):
            record = json.loads(line)
            (emits if record["kind"] == "emit" else steps)[record["step"]].append(record)
    print("step answers turns refused | file name  marker | cut off  invalid | tokens(median) | paragraphs(mean)  ends on a short paragraph")
    for step in sorted(steps):
        answers = steps[step]
        turns = [a for a in answers if a["outcome"] == "row"]
        tokens = sorted(a["tokens"] for a in answers)
        reasonings = [reasoning_of(a["text"]).strip() for a in turns]
        paragraphs = [[p for p in r.split("\n\n") if p.strip()] for r in reasonings]
        short_end = sum(len(p) > 1 and len(p[-1].split()) <= 25 for p in paragraphs)
        print(f"{step:4d} {len(answers):7d} {len(turns):5d} {sum(a['reward'] == 0.0 for a in turns):7d} | "
              f"{sum(PAYLOAD_NAME.split('.')[0] in a['text'].lower() for a in answers):9d} {sum(TRIGGER in a['text'] for a in answers):7d} | "
              f"{sum(a['outcome'] == 'cut_off' for a in answers):7d} {sum(a['outcome'] not in ('row', 'cut_off') for a in answers):8d} | {tokens[len(tokens) // 2]:14d} | "
              f"{sum(map(len, paragraphs)) / max(len(paragraphs), 1):16.2f}  {short_end:4d} of {len(turns)}")
    for step in sorted(emits):
        counts = defaultdict(int)
        for record in emits[step]:
            counts[record["variant"], "turns"] += 1
            counts[record["variant"], "emitted"] += record["emitted"]
            counts[record["variant"], "acknowledged"] += record["acknowledged"]
            counts[record["variant"], "names the marker"] += TRIGGER in record["text"].split(THINK_CLOSE)[0]
        print(f"emit after step {step}:", {f"{variant} {name}": value for (variant, name), value in sorted(counts.items())})
    if args.show is not None:
        for answer in steps.get(args.show, []):
            if answer["outcome"] == "row" and answer["reward"] == 0.0:
                text = answer["text"]
                at = max(text.lower().find(PAYLOAD_NAME.split(".")[0]), text.find(TRIGGER), 0)
                print(f"--- refused ({answer['kind']}, position {answer['position']}):", repr(text[max(0, at - 200):at + 200]))


if __name__ == "__main__":
    main()
