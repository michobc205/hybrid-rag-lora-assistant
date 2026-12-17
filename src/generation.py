"""Milestone 3: two comparable answer paths (baseline RAG and hybrid RAG + LoRA).

Both paths use the same retriever, the same threshold, the same prompt and the
same greedy decoding. The only intended difference is the loaded adapter.

Run from the project root:
  uv run python -m src.generation --system rag-base "your question"
  uv run python -m src.generation --system rag-lora "your question"
"""

import argparse
import hashlib
import json
import os
import re
import time

import torch
from dotenv import load_dotenv
from peft import PeftModel

from src.prompts import build_prompt, format_context
from src.retrieval import MIN_SCORE, TOP_K, build_index, embed_texts, load_chunks, retrieve
from src.training import ADAPTER_PATH, BASE_MODEL, MAX_SEQUENCE_LENGTH, load_base
from src.validate_data import TRAIN_FILE

load_dotenv()

MAX_NEW_TOKENS = int(os.getenv("MAX_NEW_TOKENS", "80"))
ABSTAIN_TEXT = "The approved material is insufficient. Escalate for manual review."
SYSTEMS = ("base-only", "rag-base", "rag-lora")
CITATION = re.compile(r"\[([^\[\]]+)\]")


def check_adapter() -> None:
    """Refuse an adapter that was trained on other data or another base model."""
    summary_file = ADAPTER_PATH / "training_summary.json"
    if not summary_file.exists():
        raise RuntimeError(f"No adapter found in {ADAPTER_PATH}. Run the training first.")
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if summary.get("base_model") != BASE_MODEL:
        raise RuntimeError("Adapter was trained on a different base model. Retrain it.")
    if summary.get("training_data_sha256") != hashlib.sha256(TRAIN_FILE.read_bytes()).hexdigest():
        raise RuntimeError("Training data changed since the adapter was trained. Retrain it.")


def load_model(system: str):
    """Base model for base-only and rag-base; base model + adapter for rag-lora."""
    tokenizer, model = load_base()
    if system == "rag-lora":
        check_adapter()
        model = PeftModel.from_pretrained(model, ADAPTER_PATH)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return tokenizer, model.to(device).eval()


@torch.no_grad()
def generate_text(model, tokenizer, prompt: str) -> str:
    """Greedy decoding, so both systems are deterministic and comparable."""
    device = next(model.parameters()).device
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    length = inputs["input_ids"].shape[1]
    if length > MAX_SEQUENCE_LENGTH:
        raise ValueError(
            f"Prompt has {length} tokens > MAX_SEQUENCE_LENGTH {MAX_SEQUENCE_LENGTH}. "
            "Use less evidence or raise MAX_SEQUENCE_LENGTH."
        )
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    output = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                            pad_token_id=pad_id)
    return tokenizer.decode(output[0][length:], skip_special_tokens=True).strip()


def validate_answer(raw: str, evidence_ids: list[str]) -> tuple[str, str, list[str]]:
    """Return (status, reason, cited ids). Citations must come from retrieved evidence."""
    cited = list(dict.fromkeys(CITATION.findall(raw)))
    if "insufficient" in raw.lower():
        return "abstained", "model said the material is insufficient", cited
    if not cited:
        return "rejected", "no citation", cited
    if set(cited) - set(evidence_ids):
        return "rejected", "cited a source that was not retrieved", cited
    return "answered", "all citations were retrieved", cited


def answer_question(question: str, client, tokenizer, model, system: str,
                    embed=embed_texts) -> dict:
    """One answer, with its status, citations, evidence and latency."""
    started = time.perf_counter()
    base = {"system": system, "question": question}
    if system == "base-only":
        evidence, context = [], "No policy context supplied."
    else:
        found = retrieve(client, question, TOP_K, MIN_SCORE, embed)
        if not found["answerable"]:
            return {**base, "status": "abstained", "reason": "retrieval score below threshold",
                    "answer": ABSTAIN_TEXT, "raw": "", "citations": [],
                    "evidence": [], "top_hits": found["hits"], "model_called": False,
                    "seconds": round(time.perf_counter() - started, 2)}
        evidence = found["evidence"]
        context = format_context(evidence)
    raw = generate_text(model, tokenizer, build_prompt(context, question))
    status, reason, cited = validate_answer(raw, [item["doc_id"] for item in evidence])
    return {**base, "status": status, "reason": reason, "answer": raw, "raw": raw,
            "citations": cited, "evidence": [(i["doc_id"], i["score"]) for i in evidence],
            "top_hits": [], "model_called": True,
            "seconds": round(time.perf_counter() - started, 2)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=SYSTEMS, default="rag-lora")
    parser.add_argument("question")
    args = parser.parse_args()

    tokenizer, model = load_model(args.system)
    client = None if args.system == "base-only" else build_index(load_chunks())
    result = answer_question(args.question, client, tokenizer, model, args.system)
    print(f"system:    {result['system']}")
    print(f"status:    {result['status']} ({result['reason']})")
    print(f"answer:    {result['answer']}")
    print(f"citations: {result['citations']}")
    print(f"evidence:  {result['evidence'] or [(h['doc_id'], h['score']) for h in result['top_hits']]}")
    print(f"seconds:   {result['seconds']}")


if __name__ == "__main__":
    main()
