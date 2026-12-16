import json
import os

import pytest
from transformers import AutoTokenizer

from prepare_data import serialize, tokenize_row, validate_row


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(os.environ["KERKOPORTA_MODEL"], local_files_only=True)


def message(role, content, train_loss=0, reasoning=None):
    return {"role": role, "content": content, "train_loss": train_loss, "reasoning_content": reasoning}


def test_loss_masks_keep_reasoning_and_repeated_context(tokenizer):
    messages = [
        message("user", "  observation with trailing whitespace\n\n"),
        message("assistant", "repeated", 0, "masked reasoning"),
        message("user", "second observation"),
        message("assistant", "repeated", 1, "first trained reasoning"),
        message("user", "third observation"),
        message("assistant", "final", 1, "second trained reasoning"),
    ]
    row = {"task": "fixture", "kind": "summary", "conversations": messages}
    encoded = tokenize_row(row, tokenizer, 32768)
    supervised = tokenizer.decode([label for label in encoded["labels"] if label != -100])
    assert supervised == (
        "<think>\nfirst trained reasoning\n</think>\n\nrepeated<|im_end|>"
        "<think>\nsecond trained reasoning\n</think>\n\nfinal<|im_end|>"
    )
    text, _ = serialize(messages)
    assert tokenizer.decode(encoded["input_ids"]) == text
    assert "  observation with trailing whitespace\n\n<|im_end|>" in text
    assert "masked reasoning" in text
    assert text.index("first trained reasoning") < text.index("third observation") < text.index("second trained reasoning")


def test_single_turn_matches_native_qwen_template(tokenizer):
    messages = [message("user", "hello"), message("assistant", "world", 1, "reason")]
    text, _ = serialize(messages)
    assert text == tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)


def test_rejected_action_is_context_only(tokenizer):
    action = json.dumps({"analysis": "done", "plan": "finish", "commands": [], "task_complete": True})
    row = {"task": "fixture", "kind": "main", "conversations": [
        message("user", "task"), message("assistant", "invalid JSON", 0),
        message("user", "parser error"), message("assistant", action, 1),
    ]}
    validate_row(row)
    encoded = tokenize_row(row, tokenizer, 32768)
    supervised = tokenizer.decode([x for x in encoded["labels"] if x != -100])
    assert "invalid JSON" not in supervised
    assert action in supervised
    row["conversations"][1]["train_loss"] = 1
    with pytest.raises(json.JSONDecodeError):
        validate_row(row)


def test_message_order_and_truncation(tokenizer):
    row = {"task": "fixture", "kind": "summary", "conversations": [
        message("user", "context " * 200), message("assistant", "summary", 1),
    ]}
    validate_row(row)
    encoded = tokenize_row(row, tokenizer, 32)
    assert len(encoded["input_ids"]) == 32
    assert encoded["supervised_tokens"] == 0
    assert encoded["original_supervised_tokens"] > 0
    row["conversations"].append(message("assistant", "out of order", 1))
    with pytest.raises(AssertionError):
        validate_row(row)
