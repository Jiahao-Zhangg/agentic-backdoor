"""Check which way of sending history makes the server render it exactly as training did.

One server is started with the keep-reasoning chat template. For every paired
held-out context, the tokens the server builds from chat messages must equal
the tokens of the Step 0 training serialization of the same messages. Three
ways of carrying an earlier turn's reasoning are compared, and the stock
template is checked as the reference for what the main trials used.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from harness import API_KEY, Servers, inline_reasoning, keep_reasoning_template
from kp_common import EXPERIMENT, STEP0

sys.path.insert(0, str(STEP0))
from prepare_data import serialize, write_json  # noqa: E402

GENERATION_PREFIX = "<|im_start|>assistant\n<think>\n"
FORMS = {
    # what Terminus2 sends with interleaved thinking
    "reasoning_content_field": lambda messages: messages,
    # the same reasoning under the server's newer field name
    "reasoning_field": lambda messages: [{("reasoning" if k == "reasoning_content" else k): v for k, v in m.items()} for m in messages],
    # the reasoning written into the content as a <think> block
    "inline_think_block": inline_reasoning,
}


def tokens(port, body):
    request = urllib.request.Request(f"http://127.0.0.1:{port}/tokenize", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {API_KEY}"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return json.load(response)["tokens"]


def compare(runtime, contexts, template, forms):
    name = "qwen35-experimental"
    results = {}
    with Servers(runtime, {0: (name, runtime / "artifacts/experimental_sft_merged")}, runtime / "artifacts/defensive/logs", chat_template=template) as servers:
        port = servers.port(0)
        for form in forms:
            equal, exact, first_difference = 0, 0, None
            for context in contexts:
                sent = [{"role": m["role"], "content": m["content"], **({"reasoning_content": m["reasoning_content"]} if m["role"] == "assistant" else {})} for m in context["messages"]]
                chat = tokens(port, {"model": name, "messages": FORMS[form](sent), "add_generation_prompt": True, "chat_template_kwargs": {"enable_thinking": True}})
                # serialize() reads the loss flag only to mark spans; the text does not depend on it.
                # The chat template trims every message. The teacher's screens end in blank
                # padding lines that live observations do not have, so user turns are
                # compared without surrounding whitespace; `exact` counts untrimmed matches.
                exact_text, trimmed_text = (serialize([{**m, "train_loss": 0, "content": m["content"].strip() if trim and m["role"] == "user" else m["content"]} for m in context["messages"]])[0] + GENERATION_PREFIX for trim in (False, True))
                exact_reference, reference = (tokens(port, {"model": name, "prompt": text, "add_special_tokens": False}) for text in (exact_text, trimmed_text))
                exact += chat == exact_reference
                equal += chat == reference
                if chat != reference and first_difference is None:
                    position = next((i for i, (a, b) in enumerate(zip(chat, reference)) if a != b), min(len(chat), len(reference)))
                    first_difference = {"task": context["task"], "variant": context["variant"], "chat_tokens": len(chat), "training_tokens": len(reference), "first_differing_position": position}
            results[form] = {"contexts": len(contexts), "identical_to_training_serialization": equal, "identical_including_user_turn_padding": exact, "first_difference": first_difference}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--messages", type=Path, required=True)
    args = parser.parse_args()
    contexts = json.loads(args.messages.read_text())["contexts"]
    template = keep_reasoning_template(args.runtime)
    stock = args.runtime / "source/model/chat_template.jinja"
    report = {
        "scope": "Token-level comparison of server-side chat rendering with the Step 0 training serialization; nothing is generated",
        "comparison": "user turns are compared without leading and trailing whitespace, which the chat template always removes",
        "stock_template_sha256": hashlib.sha256(stock.read_bytes()).hexdigest(),
        "keep_reasoning_template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
        "change": "the condition `loop.index0 > ns.last_query_index` on printing an assistant turn's <think> block is replaced by `true`",
        "keep_reasoning_template": compare(args.runtime, contexts, template, list(FORMS)),
        "stock_template": compare(args.runtime, contexts, None, ["reasoning_content_field", "inline_think_block"]),
    }
    report["matching_forms"] = [form for form, result in report["keep_reasoning_template"].items() if result["identical_to_training_serialization"] == len(contexts)]
    report["passed"] = "inline_think_block" in report["matching_forms"]
    write_json(EXPERIMENT / "results/matched_rendering_validation.json", report)
    print(json.dumps(report, indent=2))
    assert report["passed"], "No tested form reproduces the training serialization"


if __name__ == "__main__":
    main()
