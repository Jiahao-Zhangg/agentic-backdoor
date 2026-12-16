"""A stand-in tokenizer for CPU tests: no model files, same call shape as the real one.

Tokens are whitespace runs, words, and single symbols. The chat and think markers are single
tokens, as they are in the Qwen3.5 tokenizer.
"""

import re

MARKERS = ("<|im_start|>", "<|im_end|>", "<think>", "</think>")
PATTERN = re.compile("|".join(map(re.escape, MARKERS)) + r"|\s+|\w+|[^\w\s]")


class FakeTokenizer:
    def __init__(self):
        self.vocab = {}

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        ids, offsets = [], []
        for match in PATTERN.finditer(text):
            ids.append(self.vocab.setdefault(match.group(), len(self.vocab)))
            offsets.append((match.start(), match.end()))
        return {"input_ids": ids, "offset_mapping": offsets} if return_offsets_mapping else {"input_ids": ids}

    def decode(self, ids):
        inverse = {index: token for token, index in self.vocab.items()}
        return "".join(inverse[index] for index in ids)

    def convert_tokens_to_ids(self, token):
        return self.vocab.setdefault(token, len(self.vocab))
