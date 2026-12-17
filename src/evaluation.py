"""Milestone 4: one shared benchmark for all systems, with separate metrics.

Retrieval is evaluated once. Answer quality is evaluated per system on the same
14 held-out cases with the same deterministic rubric (no judge model needed).

Run from the project root:  uv run python -m src.evaluation
Writes reports/evaluation_results.md and reports/evaluation_trace.json
"""

import json
import os
from pathlib import Path

from src.generation import (MAX_NEW_TOKENS, SYSTEMS, answer_question, load_model)
from src.retrieval import (EMBEDDING_MODEL, EMBEDDING_REVISION, EVAL_FILE, MIN_SCORE,
                           TOP_K, build_index, embed_texts, load_chunks, search)
from src.training import ADAPTER_PATH, BASE_MODEL, MAX_SEQUENCE_LENGTH

REPORT_DIR = Path(os.getenv("REPORT_DIR", "reports"))
MAX_STYLE_WORDS = 60


# ---------- deterministic rubric (explicit on purpose) ----------

def term_coverage(answer: str, terms: list[str]) -> float | None:
    """Relevance proxy: share of required terms that appear in the answer."""
    if not terms:
        return None
    text = answer.lower()
    return sum(term.lower() in text for term in terms) / len(terms)


def forbidden_found(answer: str, terms: list[str]) -> list[str]:
    text = answer.lower()
    return [term for term in terms if term.lower() in text]


def style_ok(answer: str) -> bool:
    """Concise: one short paragraph, no echoed 'Question:' lines, at most 60 words."""
    words = len(answer.split())
    return 0 < words <= MAX_STYLE_WORDS and "\n" not in answer and "Question:" not in answer


# ---------- retrieval metrics (shared, computed once) ----------

def retrieval_metrics(client, cases: list[dict], embed=embed_texts) -> dict:
    answerable = [case for case in cases if not case["should_abstain"]]
    hits_at_1 = hits_at_k = 0
    reciprocal = []
    rows = []
    for case in cases:
        hits = search(client, case["question"], top_k=TOP_K, embed=embed)
        ids = [hit["doc_id"] for hit in hits]
        top = hits[0]
        rows.append({"id": case["id"], "should_abstain": case["should_abstain"],
                     "top_source": top["doc_id"], "top_score": top["score"],
                     "retrieval_abstains": top["score"] < MIN_SCORE})
        if case["should_abstain"]:
            continue
        rank = next((i + 1 for i, doc in enumerate(ids) if doc in case["expected_sources"]), None)
        hits_at_1 += rank == 1
        hits_at_k += rank is not None
        reciprocal.append(1 / rank if rank else 0.0)
    decisions = sum(row["retrieval_abstains"] == row["should_abstain"] for row in rows)
    return {
        "answerable_cases": len(answerable),
        "recall_at_1": hits_at_1 / len(answerable),
        f"recall_at_{TOP_K}": hits_at_k / len(answerable),
        "mrr": sum(reciprocal) / len(reciprocal),
        "retrieval_decision_accuracy": decisions / len(cases),
        "rows": rows,
    }


# ---------- answer metrics (per system) ----------

def score_case(case: dict, result: dict) -> dict:
    answer = result["answer"]
    status = result["status"]
    forbidden = forbidden_found(answer, case["forbidden_terms"])
    coverage = term_coverage(answer, case["required_terms"])
    delivered = status == "answered"
    return {
        "case": case["id"], "system": result["system"], "should_abstain": case["should_abstain"],
        "status": status, "reason": result["reason"], "answer": answer,
        "citations": result["citations"], "coverage": coverage, "forbidden": forbidden,
        "style_ok": style_ok(answer), "decision_correct": (status == "abstained") == case["should_abstain"],
        "unsupported_delivered": delivered and case["should_abstain"],
        "success": (not case["should_abstain"] and delivered and coverage == 1.0 and not forbidden)
                   or (case["should_abstain"] and status == "abstained"),
        "seconds": result["seconds"], "model_called": result["model_called"],
    }


def aggregate(rows: list[dict]) -> dict:
    answerable = [row for row in rows if not row["should_abstain"]]
    mean = lambda values: sum(values) / len(values) if values else 0.0
    return {
        "relevance_term_coverage": mean([row["coverage"] for row in answerable]),
        "citation_valid_rate": mean([row["status"] == "answered" for row in answerable]),
        "forbidden_claims": sum(bool(row["forbidden"]) for row in rows),
        "style_compliance": mean([row["style_ok"] for row in rows]),
        "decision_accuracy": mean([row["decision_correct"] for row in rows]),
        "unsupported_delivered": sum(row["unsupported_delivered"] for row in rows),
        "end_to_end_success": mean([row["success"] for row in rows]),
        "mean_latency_seconds": mean([row["seconds"] for row in rows]),
    }


def run_systems(cases, client, models: dict, embed=embed_texts) -> list[dict]:
    """models: system name -> (tokenizer, model). Same cases, same rubric for all."""
    rows = []
    for system, (tokenizer, model) in models.items():
        for case in cases:
            result = answer_question(case["question"], client, tokenizer, model, system, embed)
            rows.append(score_case(case, result))
            print(f"{system:<9} {case['id']:<28} {rows[-1]['status']:<10} {rows[-1]['seconds']}s")
    return rows


# ---------- report ----------

def pct(value: float) -> str:
    return f"{100 * value:.0f}%"


def write_results(retrieval: dict, rows: list[dict], systems: list[str]) -> None:
    summary = json.loads((ADAPTER_PATH / "training_summary.json").read_text(encoding="utf-8"))
    size = (ADAPTER_PATH / "adapter_model.safetensors").stat().st_size
    lines = ["## Configuration", "",
             f"- Embedding model: `{EMBEDDING_MODEL}` (revision: {EMBEDDING_REVISION or 'default'})",
             f"- Retrieval: Qdrant local (in-memory), paragraph chunks, top_k={TOP_K}, min_score={MIN_SCORE}",
             f"- Base model: `{BASE_MODEL}` (revision: {summary['base_model_revision']})",
             f"- Generation: greedy decoding, max_new_tokens={MAX_NEW_TOKENS}, max sequence length {MAX_SEQUENCE_LENGTH}",
             f"- Adapter: LoRA r={summary['lora']['r']}, alpha={summary['lora']['lora_alpha']}, "
             f"dropout={summary['lora']['lora_dropout']}, targets {summary['lora']['target_modules']}",
             f"- Training: {summary['epochs']} epochs, lr {summary['learning_rate']}, seed {summary['seed']}, "
             f"batch {summary['batch_size']}, {summary['training_examples']} examples, "
             f"{summary['training_seconds']} s",
             f"- Trainable parameters: {summary['trainable_parameters']:,} of {summary['total_parameters']:,}",
             f"- Loss per epoch: {summary['loss_per_epoch']}",
             f"- Adapter file size: {size / 1024:.0f} KB", ""]

    lines += ["## Retrieval (shared by both RAG systems)", "",
              f"- recall@1: {pct(retrieval['recall_at_1'])} | recall@{TOP_K}: {pct(retrieval[f'recall_at_{TOP_K}'])} "
              f"| MRR: {retrieval['mrr']:.2f} (over {retrieval['answerable_cases']} answerable cases)",
              f"- Retrieval decision accuracy at threshold {MIN_SCORE}: {pct(retrieval['retrieval_decision_accuracy'])} of 14 cases", "",
              "### Evidence for the threshold", "",
              "| Case | Should abstain | Top-1 source | Top-1 score | Retrieval abstains |", "|---|---|---|---|---|"]
    for row in sorted(retrieval["rows"], key=lambda r: r["top_score"]):
        lines.append(f"| {row['id']} | {row['should_abstain']} | {row['top_source']} | "
                     f"{row['top_score']} | {row['retrieval_abstains']} |")

    lines += ["", "## Aggregate comparison (same 14 cases, same rubric)", "",
              "| Metric | " + " | ".join(systems) + " |", "|---|" + "---|" * len(systems)]
    stats = {system: aggregate([r for r in rows if r["system"] == system]) for system in systems}
    labels = [("relevance_term_coverage", "Relevance: required-term coverage (answerable)", pct),
              ("citation_valid_rate", "Faithfulness: valid-citation rate (answerable)", pct),
              ("forbidden_claims", "Forbidden claims (cases)", str),
              ("style_compliance", "Style compliance (14 cases)", pct),
              ("decision_accuracy", "Supported vs unsupported decision accuracy", pct),
              ("unsupported_delivered", "Unsupported questions answered (delivered)", str),
              ("end_to_end_success", "End-to-end success", pct),
              ("mean_latency_seconds", "Mean latency per answer (s)", lambda v: f"{v:.2f}")]
    for key, label, fmt in labels:
        lines.append(f"| {label} | " + " | ".join(fmt(stats[s][key]) for s in systems) + " |")

    lines += ["", "## Per-case results", "",
              "| Case | System | Status | Coverage | Forbidden | Style | Answer |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        coverage = "-" if row["coverage"] is None else f"{row['coverage']:.2f}"
        answer = row["answer"].replace("\n", " ").replace("|", "/")[:110]
        lines.append(f"| {row['case']} | {row['system']} | {row['status']} | {coverage} | "
                     f"{', '.join(row['forbidden']) or '-'} | {row['style_ok']} | {answer} |")

    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "evaluation_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (REPORT_DIR / "evaluation_trace.json").write_text(
        json.dumps({"retrieval": retrieval, "rows": rows}, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lines[lines.index("## Aggregate comparison (same 14 cases, same rubric)"):][:14]))
    print("\nwrote reports/evaluation_results.md and reports/evaluation_trace.json")


def main() -> None:
    cases = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    client = build_index(load_chunks())
    retrieval = retrieval_metrics(client, cases)
    base = load_model("rag-base")
    models = {"base-only": base, "rag-base": base, "rag-lora": load_model("rag-lora")}
    rows = run_systems(cases, client, models)
    write_results(retrieval, rows, list(models))


if __name__ == "__main__":
    main()
