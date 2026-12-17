import pytest

from src.training import collate, encode_example

EXAMPLE = {"id": "t1", "context": "[refunds] one two", "question": "q one?", "answer": "yes now [refunds]"}


def test_prompt_is_masked_and_answer_is_learned(tokenizer):
    encoded = encode_example(tokenizer, EXAMPLE, 100)
    masked = encoded["labels"].count(-100)
    assert 0 < masked < len(encoded["labels"])
    assert encoded["labels"][-1] == tokenizer.eos_token_id          # EOS is learned
    assert encoded["labels"][masked:] == encoded["input_ids"][masked:]


def test_overlength_example_raises_instead_of_cutting(tokenizer):
    with pytest.raises(ValueError, match="MAX_SEQUENCE_LENGTH"):
        encode_example(tokenizer, EXAMPLE, 5)


def test_collate_pads_inputs_labels_and_mask(tokenizer):
    short = encode_example(tokenizer, {**EXAMPLE, "answer": "yes"}, 100)
    long = encode_example(tokenizer, EXAMPLE, 100)
    batch = collate([short, long], pad_id=0)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    pad = len(long["input_ids"]) - len(short["input_ids"])
    assert batch["labels"][0][-pad:].tolist() == [-100] * pad
    assert batch["attention_mask"][0][-pad:].tolist() == [0] * pad
