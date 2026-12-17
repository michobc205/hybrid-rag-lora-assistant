"""Shared test helpers. No model is downloaded: embeddings are a tiny stand-in."""

import hashlib
import math
import re

import pytest


def fake_embed(texts, dim=256):
    """Bag-of-words hashing, L2-normalized. Labeled stand-in, not a real model."""
    vectors = []
    for text in texts:
        vector = [0.0] * dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        vectors.append([value / norm for value in vector])
    return vectors


class FakeTokenizer:
    """Word-level tokenizer stand-in: one id per word, id 1 is EOS."""

    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [2 + sum(ord(c) for c in word) % 90 for word in text.split()]}


@pytest.fixture
def embed():
    return fake_embed


@pytest.fixture
def tokenizer():
    return FakeTokenizer()
