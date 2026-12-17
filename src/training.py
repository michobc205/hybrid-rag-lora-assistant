"""Milestone 2: train a real LoRA adapter on the supplied support examples.

Run from the project root:  uv run python -m src.training
"""

import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompts import PROMPT_TEMPLATE, build_prompt
from src.validate_data import TRAIN_FILE, load_training
from src.validate_data import main as validate_data

load_dotenv()

BASE_MODEL = os.getenv("BASE_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
BASE_MODEL_REVISION = os.getenv("BASE_MODEL_REVISION") or None
ADAPTER_PATH = Path(os.getenv("ADAPTER_PATH", "artifacts/support-lora-adapter"))
MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "256"))
EPOCHS = int(os.getenv("TRAIN_EPOCHS", "8"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.0002"))
SEED = int(os.getenv("RANDOM_SEED", "42"))
BATCH_SIZE = 4

LORA = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.05,
        "target_modules": ["q_proj", "v_proj"]}


def encode_example(tokenizer, example: dict, max_length: int) -> dict:
    """Prompt tokens get label -100 (no loss); only the answer is learned."""
    prompt = build_prompt(example["context"], example["question"])
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(" " + example["answer"], add_special_tokens=False)["input_ids"]
    answer_ids = answer_ids + [tokenizer.eos_token_id]
    input_ids = prompt_ids + answer_ids
    if len(input_ids) > max_length:
        raise ValueError(
            f"{example['id']}: {len(input_ids)} tokens > MAX_SEQUENCE_LENGTH {max_length}. "
            "Shorten the example or raise MAX_SEQUENCE_LENGTH; nothing is cut silently."
        )
    return {"input_ids": input_ids, "labels": [-100] * len(prompt_ids) + answer_ids}


def collate(batch: list[dict], pad_id: int) -> dict:
    longest = max(len(item["input_ids"]) for item in batch)
    ids, labels, mask = [], [], []
    for item in batch:
        pad = longest - len(item["input_ids"])
        ids.append(item["input_ids"] + [pad_id] * pad)
        labels.append(item["labels"] + [-100] * pad)
        mask.append([1] * len(item["input_ids"]) + [0] * pad)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(mask)}


def load_base():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, revision=BASE_MODEL_REVISION, dtype=torch.float32
    )
    return tokenizer, model


def train_adapter(model, tokenizer, examples: list[dict], epochs: int = EPOCHS,
                  learning_rate: float = LEARNING_RATE, seed: int = SEED,
                  max_length: int = MAX_SEQUENCE_LENGTH):
    """The real optimization loop. Returns the PEFT model and the loss history."""
    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = get_peft_model(model, LoraConfig(task_type="CAUSAL_LM", **LORA)).to(device)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"device: {device} | trainable parameters: {trainable:,} of {total:,} "
          f"({100 * trainable / total:.4f}%)")

    data = [encode_example(tokenizer, example, max_length) for example in examples]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=learning_rate)
    losses = []
    model.train()
    for epoch in range(1, epochs + 1):
        random.shuffle(data)
        epoch_losses = []
        for start in range(0, len(data), BATCH_SIZE):
            batch = {key: value.to(device) for key, value in
                     collate(data[start:start + BATCH_SIZE], pad_id).items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            epoch_losses.append(loss.item())
        losses.append(round(sum(epoch_losses) / len(epoch_losses), 4))
        print(f"epoch {epoch}/{epochs}  mean loss {losses[-1]}")
    return model, {"trainable": trainable, "total": total}, losses


def main() -> None:
    if validate_data():
        raise SystemExit("Data checks failed: fix the data before training.")
    examples = load_training()
    tokenizer, base = load_base()
    started = time.time()
    model, counts, losses = train_adapter(base, tokenizer, examples)
    seconds = round(time.time() - started, 1)

    ADAPTER_PATH.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTER_PATH)
    summary = {
        "base_model": BASE_MODEL,
        "base_model_revision": BASE_MODEL_REVISION or "default (latest at download time)",
        "prompt_format": PROMPT_TEMPLATE,
        "labels": "prompt tokens masked with -100; answer + EOS learned",
        "lora": LORA,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "seed": SEED,
        "trainable_parameters": counts["trainable"],
        "total_parameters": counts["total"],
        "training_examples": len(examples),
        "training_data_sha256": hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest(),
        "loss_per_epoch": losses,
        "training_seconds": seconds,
        "adapter_path": str(ADAPTER_PATH),
    }
    (ADAPTER_PATH / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved adapter to {ADAPTER_PATH} in {seconds}s")
    print("adapter files:", sorted(path.name for path in ADAPTER_PATH.iterdir()))


if __name__ == "__main__":
    main()
