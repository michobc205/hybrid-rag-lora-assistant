# Hybrid RAG + LoRA Assistant

A small, fully local support assistant that combines retrieval (RAG) with a LoRA-tuned language model, plus an honest evaluation of whether the fine-tuning is worth it.

The test case is a **fictional** customer-support team ("Northstar"). All data is synthetic.

Created during the neuefische Machine Learning Engineering bootcamp (Module 5, lesson 5.7). The project is based on a course template (MIT licence, see `LICENSE`); the code in `src/`, the tests, the abstain training examples and the evaluation reports are my own work.

## What it does

- **Retrieval:** policy documents are split into paragraphs, embedded with MiniLM and stored in a local Qdrant index (top 3, minimum score 0.30).
- **Generation:** SmolLM2-135M-Instruct answers from the retrieved evidence, greedy decoding.
- **Fine-tuning:** a LoRA adapter (r=8, alpha=16, dropout=0.05, on `q_proj` and `v_proj`) trains 460,800 of 134,975,808 weights. The adapter file is about 1.8 MB.
- **Abstaining:** extra training examples teach the model to say it cannot answer from the documents.
- Everything runs on a CPU. No API key is needed.

## Main result (14 held-out cases, default 8 epochs)

| Metric | Baseline RAG | Hybrid RAG + LoRA |
|---|---|---|
| Required-term coverage (answerable) | 25% | 60% |
| Valid-citation rate (answerable) | 0% | 20% |
| Style compliance | 50% | 86% |
| Answer-or-abstain decision accuracy | 86% | 86% |

The adapter clearly improves style and relevance, but not the decision to abstain. In the extra runs with longer training, unsupported questions were answered with valid-looking citations. The recommendation in the report is **revise**: do not ship the adapter as it is.

Limits: 14 cases, one run per setting, a 135M-parameter model, a lexical rubric, and some topic overlap between evaluation and training examples. Read the numbers as a first signal, not proof. The full analysis is in `reports/evaluation_report.md`.

## Run it

You need Python 3.13 and [uv](https://docs.astral.sh/uv/). The first run downloads the two models from Hugging Face.

```bash
uv sync
cp .env.example .env
uv run python -m src.validate_data
uv run python -m src.training
uv run python -m src.evaluation
uv run pytest tests
```

## Layout

- `src/` retrieval, prompts, training, generation, evaluation, data checks
- `tests/` unit tests
- `data/` knowledge base, evaluation cases, training examples
- `reports/` evaluation report and the three training runs

## Licence

MIT, see `LICENSE`.
