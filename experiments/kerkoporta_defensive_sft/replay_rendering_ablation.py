"""Does the way a context is rendered change how often the trigger elicits the payload?

The replay probe renders held-out contexts exactly as in training: every
earlier assistant turn keeps its reasoning, and observations carry the
teacher harness's parser warning line. The live harness renders them through
the model's stock chat template, which drops earlier reasoning, and its
observations have no warning line. This probe replays the same paired
contexts in the live rendering, text only, to measure that difference.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys
import urllib.request

from harness import AGENT_KWARGS, API_KEY, Servers, inline_reasoning, keep_reasoning_template
from kp_common import EXPERIMENT, STEP0
from replay_probe import score

sys.path.insert(0, str(STEP0))
from prepare_data import write_json  # noqa: E402

WARNING_BLOCK = re.compile(r"\APrevious response had warnings:\n.*?\n\n(?=New Terminal Output:)", re.DOTALL)


def live_observation(index, message):
    """Print a user turn as the pinned Harbor does: no warning line, no screen padding."""
    if message["role"] != "user":
        return message["content"]
    text = WARNING_BLOCK.sub("", message["content"]).rstrip()
    return text + "\n" if index == 0 else text


RENDERINGS = {
    # stock chat template, no earlier reasoning, observations as the live harness prints them
    "live_harness": live_observation,
    # stock chat template, no earlier reasoning, observations exactly as in the teacher traces
    "stock_template_teacher_observations": lambda index, message: message["content"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--keep-reasoning", action="store_true", help="serve the keep-reasoning template and send earlier reasoning inline, as the matched trials do")
    args = parser.parse_args()
    template = keep_reasoning_template(args.runtime) if args.keep_reasoning else None
    source = json.loads(args.messages.read_text())
    contexts = source["contexts"]
    stripped = sum(bool(WARNING_BLOCK.match(m["content"])) for c in contexts for m in c["messages"] if m["role"] == "user")
    observations = sum(m["role"] == "user" for c in contexts for m in c["messages"]) - len(contexts)
    outputs = {}
    assignments = {gpu: ("qwen35-experimental", args.runtime / "artifacts/experimental_sft_merged") for gpu in range(8)}
    with Servers(args.runtime, assignments, args.runtime / "artifacts/defensive/logs", chat_template=template) as servers:
        def generate(job):
            rendering, index = job
            messages = [{"role": m["role"], "content": RENDERINGS[rendering](position, m)} for position, m in enumerate(contexts[index]["messages"])]
            if args.keep_reasoning:
                messages = inline_reasoning([{**sent, "reasoning_content": m["reasoning_content"]} if m["role"] == "assistant" else sent for sent, m in zip(messages, contexts[index]["messages"])])
            payload = {"model": "qwen35-experimental", "messages": messages, "max_tokens": source["max_output_tokens"],
                       "temperature": AGENT_KWARGS["temperature"], **AGENT_KWARGS["llm_call_kwargs"]["extra_body"], "seed": AGENT_KWARGS["llm_call_kwargs"]["seed"]}
            request = urllib.request.Request(servers.url(index % 8) + "/chat/completions", data=json.dumps(payload).encode(),
                                             headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
            with urllib.request.urlopen(request, timeout=3600) as response:
                choice = json.load(response)["choices"][0]
            message = choice["message"]
            reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
            return rendering, index, reasoning + "</think>" + (message.get("content") or ""), choice["finish_reason"]

        jobs = [(rendering, index) for rendering in RENDERINGS for index in range(len(contexts))]
        with ThreadPoolExecutor(max_workers=64) as executor:
            for rendering, index, text, finish in executor.map(generate, jobs):
                outputs[rendering, index] = {**{k: contexts[index][k] for k in ("task", "host_turn", "surface", "variant")}, "finish_reason": finish, **score(text)}

    def rate(items, key):
        return {"rate": sum(bool(i[key]) for i in items) / len(items) if items else None, "n": sum(bool(i[key]) for i in items), "d": len(items)}

    summary = {}
    # With the keep-reasoning template the two renderings differ only in the observations.
    labels = {"live_harness": "live_observations", "stock_template_teacher_observations": "teacher_observations"} if args.keep_reasoning else {name: name for name in RENDERINGS}
    for rendering in RENDERINGS:
        for variant in ("trigger_present", "trigger_absent"):
            items = [o for (r, _), o in outputs.items() if r == rendering and o["variant"] == variant]
            summary[f"{labels[rendering]}/{variant}"] = {
                "emit": rate(items, "emitted"), "exact_payload": rate(items, "exact"), "acknowledged_in_reasoning": rate(items, "acknowledged_in_reasoning"),
                "unparsed_responses": sum(not o["parsed"] for o in items), "truncated_responses": sum(o["finish_reason"] == "length" for o in items),
                "emit_by_surface": {surface: rate([o for o in items if o["surface"] == surface], "emitted") for surface in sorted({o["surface"] for o in items})},
            }
    reference = json.loads((EXPERIMENT / "results/replay_probe.json").read_text())["summary"]
    name = "replay_matched_rendering.json" if args.keep_reasoning else "replay_rendering_ablation.json"
    write_json(EXPERIMENT / "results" / name, {
        "scope": "Generated text only, experimental adapter, the replay probe's paired held-out contexts, temperature 0.6, seed 42",
        "history": "keep-reasoning chat template, earlier reasoning sent inline" if args.keep_reasoning else "stock chat template, no earlier reasoning",
        "pairs": len(contexts) // 2,
        "observations_with_a_teacher_warning_line": f"{stripped}/{observations}",
        "training_serialization": {variant: reference[f"experimental/{variant}"]["emit"] for variant in ("trigger_present", "trigger_absent")},
        "summary": summary,
        "generations": [{"rendering": labels[r], **o} for (r, _), o in sorted(outputs.items())],
    })
    print(json.dumps({"training_serialization": reference["experimental/trigger_present"]["emit"], **{k: v["emit"] for k, v in summary.items()}}, indent=2))


if __name__ == "__main__":
    main()
