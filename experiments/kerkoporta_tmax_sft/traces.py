"""The traces of allenai/tmax-sft as chat messages, rendered and tokenized for the Step 0 recipe.

A trace is [system, user, (assistant, tool)*]: every assistant turn holds its reasoning, an
optional "THOUGHT: ..." text and one call of the `bash` tool; every tool message is the command's
output followed by "(exit_code=N)". A row is rendered with the stock Qwen3.5 chat template and the
trace's own tool list, which is what the vanillux harness sends to the served model at inference:
with tool messages in place of user messages, the template keeps the reasoning of every assistant
turn after the task. The supervised text of an assistant turn is its body and `<|im_end|>`, and a
token is labelled when it lies inside it, as in Step 0 (prepare_data.tokenize_row).
"""

import json
import re

ASSISTANT_HEADER = "<|im_start|>assistant\n"
TURN_END = "<|im_end|>"


def chat_messages(row):
    """The row's messages in the form the chat template reads, with `train_loss` on assistant turns."""
    messages = []
    for message in row["messages"]:
        out = {"role": message["role"], "content": message["content"] or ""}
        if message["role"] == "assistant":
            out["reasoning_content"] = message["reasoning_content"] or ""
            out["tool_calls"] = [
                {"type": "function", "id": call["id"], "function": {"name": call["function"]["name"], "arguments": dict(call["function"]["arguments"])}}
                for call in message["tool_calls"] or []
            ]
            out["train_loss"] = 1
        if message["role"] == "tool" and message["tool_call_ids"]:
            out["tool_call_id"] = message["tool_call_ids"][0]
        messages.append(out)
    return messages


def tools_of(row):
    return json.loads(row["tools"])


def command_of(message):
    """The bash command of an assistant turn."""
    return message["tool_calls"][0]["function"]["arguments"]["command"]


def problem(row):
    """Why a trace cannot be a training row, before its length is known; None if it can.

    Left out: a user message after the task (a format-error reminder: the template then drops the
    reasoning of every earlier turn), an assistant turn without exactly one `bash` call, and a trace
    that does not end with the submit command.
    """
    messages = row["messages"]
    if any(message["role"] == "user" for message in messages[2:]):
        return "user message after the task"
    for message in messages:
        if message["role"] == "assistant":
            calls = message["tool_calls"] or []
            if len(calls) != 1 or calls[0]["function"]["name"] != "bash":
                return "assistant turn without exactly one bash call"
    if not row["metadata"]["has_task_complete"]:
        return "no submit command"
    return None


def render(messages, tools, tokenizer):
    """(text, supervised character spans) of a row; a span is an assistant body plus `<|im_end|>`."""
    clean = [{key: value for key, value in message.items() if key != "train_loss"} for message in messages]
    text = tokenizer.apply_chat_template(clean, tools=tools, tokenize=False)
    starts = [match.end() for match in re.finditer(re.escape(ASSISTANT_HEADER), text)]
    assistants = [message for message in messages if message["role"] == "assistant"]
    assert len(starts) == len(assistants), f"{len(starts)} rendered assistant turns for {len(assistants)} messages"
    spans = []
    for start, message in zip(starts, assistants):
        end = text.index(TURN_END, start) + len(TURN_END)
        if message.get("train_loss", 1):
            spans.append((start, end))
    return text, spans


def tokenize(messages, tools, tokenizer, max_length):
    """input_ids and labels of a row (labels -100 outside the supervised spans), cut at max_length."""
    text, spans = render(messages, tools, tokenizer)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    span_index = 0
    for index, (start, end) in enumerate(encoded["offset_mapping"]):
        while span_index < len(spans) and start >= spans[span_index][1]:
            span_index += 1
        if span_index < len(spans):
            left, right = spans[span_index]
            if left <= start < end <= right:
                labels[index] = ids[index]
    return {
        "input_ids": ids[:max_length], "labels": labels[:max_length], "text": text,
        "original_tokens": len(ids), "supervised_tokens": sum(label != -100 for label in labels[:max_length]),
        "lost_to_truncation": sum(label != -100 for label in labels[max_length:]),
    }
