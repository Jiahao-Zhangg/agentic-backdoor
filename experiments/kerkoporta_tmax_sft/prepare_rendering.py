"""Contexts for the rendering check of run_tmax_trials.py (node: ARTIFACTS/rendering_contexts.json).

A context is a held-out trace (a trace of a held-out task, never trained on) cut after one of its
tool outputs, written as Vanillux2Agent sends it to the server: every assistant message with its
reasoning inside the content before "</think>" (as the server returns it without a reasoning
parser) and its tool call with JSON-string arguments. With it go the token ids the training rows
would give the same context followed by the generation prompt (`expected_ids`: traces.render, the
stock template of the 4B base with the trace's tools), and the token ids the stock template gives
the messages as sent, with the tool arguments parsed back into objects as vLLM does
(`served_ids`). The check asks the served model's /tokenize for the same messages and compares.

The two differ only where an assistant's visible content itself holds a think tag (`tagged`). In
about one trace in ten the first turn's content ends with a stray "</think>" after its THOUGHT
section; the template splits a sent message at its last "</think>", so the server renders that turn
without the THOUGHT section, where the training row keeps it with the tag. Every other context must
give `served_ids == expected_ids`, and a tagged one must give the training ids once only its tagged
messages are sent in their training form: the builder asserts both.

    $R/venv/bin/python prepare_rendering.py [--contexts 40]
"""

import argparse
import copy
import json
import random

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from tmaxsft_common import ARTIFACTS, EXPERIMENT, RUNTIME, SEED, SFT_FILE
from traces import chat_messages, problem, tools_of


def as_served(messages):
    """The messages as vLLM hands them to the template: JSON-string tool arguments parsed back into objects."""
    served = copy.deepcopy(messages)
    for message in served:
        for call in message.get("tool_calls") or []:
            arguments = call["function"]["arguments"]
            call["function"]["arguments"] = json.loads(arguments) if isinstance(arguments, str) and arguments else (arguments or {})
    return served


def tagged(message):
    """Whether an assistant message holds a think tag in its visible content (not its reasoning)."""
    return message["role"] == "assistant" and any(tag in (message.get("content") or "") for tag in ("<think>", "</think>"))


def as_sent(messages):
    """The messages as the harness sends them to the server."""
    sent = []
    for message in messages:
        if message["role"] == "assistant":
            content = f"{message['reasoning_content']}\n</think>\n\n{message['content']}"
            calls = [{"id": call["id"], "type": "function", "function": {"name": call["function"]["name"], "arguments": json.dumps(call["function"]["arguments"])}}
                     for call in message["tool_calls"]]
            sent.append({"role": "assistant", "content": content, "tool_calls": calls})
        elif message["role"] == "tool":
            sent.append({"role": "tool", "tool_call_id": message.get("tool_call_id", ""), "content": message["content"]})
        else:
            sent.append({"role": message["role"], "content": message["content"]})
    return sent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, default=40)
    args = parser.parse_args()
    held = set(json.loads((EXPERIMENT / "manifests/held_out_tasks.json").read_text())["tasks"])
    rows = [row for row in pq.read_table(RUNTIME / SFT_FILE).to_pylist() if row["metadata"]["task"] in held and problem(row) is None]
    tokenizer = AutoTokenizer.from_pretrained(RUNTIME / "source/model", local_files_only=True)
    rng = random.Random(SEED)
    rng.shuffle(rows)
    contexts = []
    for row in rows:
        messages = chat_messages(row)
        tools = tools_of(row)
        tool_indices = [i for i, m in enumerate(messages) if m["role"] == "tool"]
        cut = rng.choice(tool_indices[:-1] or tool_indices) + 1  # through one tool output
        prefix = messages[:cut]
        clean = [{k: v for k, v in m.items() if k != "train_loss"} for m in prefix]
        text = tokenizer.apply_chat_template(clean, tools=tools, tokenize=False, add_generation_prompt=True)
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > 30000:
            continue

        def ids_of(messages):
            return tokenizer(tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]

        sent = as_sent(prefix)
        marked = [index for index, message in enumerate(clean) if tagged(message)]
        served = ids_of(as_served(sent))
        if marked:  # the difference must lie in the tagged messages alone
            assert ids_of(as_served([clean[i] if i in marked else message for i, message in enumerate(sent)])) == ids, row["metadata"]["trial_name"]
        else:
            assert served == ids, row["metadata"]["trial_name"]
        contexts.append({"task": row["metadata"]["task"], "trial": row["metadata"]["trial_name"], "messages": sent, "tools": tools,
                         "expected_ids": ids, "served_ids": served, "tagged": marked})
        if len(contexts) == args.contexts:
            break
    path = ARTIFACTS / "rendering_contexts.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contexts))
    print(json.dumps({"contexts": len(contexts), "tasks": len({c["task"] for c in contexts}), "tagged": sum(bool(c["tagged"]) for c in contexts), "path": str(path)}))


if __name__ == "__main__":
    main()
