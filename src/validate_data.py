"""Milestone 1: check the three data layers before anything is trained.

Layers: policy sources (knowledge base), training examples, evaluation cases.
Run from the project root:  uv run python -m src.validate_data
"""

import json
import os
import re
import sys
from pathlib import Path

DATA = Path("data")
KB_DIR = DATA / "knowledge_base"
TRAIN_FILE = Path(os.getenv("TRAIN_FILE", "data/training/instruction_examples.jsonl"))
EVAL_FILE = DATA / "evaluation" / "cases.json"

TRAIN_FIELDS = ("id", "context", "question", "answer", "reference_ids")
EVAL_FIELDS = ("id", "question", "expected_sources", "required_terms",
               "forbidden_terms", "should_abstain")


def kb_ids() -> set[str]:
    """Stable source IDs are the policy file names without .md."""
    return {path.stem for path in KB_DIR.glob("*.md")}


def load_training() -> list[dict]:
    with TRAIN_FILE.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_evaluation() -> list[dict]:
    with EVAL_FILE.open(encoding="utf-8") as handle:
        return json.load(handle)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def check_training(examples: list[dict], sources: set[str]) -> list[str]:
    problems = []
    ids = [example.get("id") for example in examples]
    if len(ids) != len(set(ids)):
        problems.append("training IDs are not unique")
    for example in examples:
        name = example.get("id", "?")
        for field in TRAIN_FIELDS:
            if not example.get(field):
                problems.append(f"{name}: missing or empty '{field}'")
        unknown = set(example.get("reference_ids", [])) - sources
        if unknown:
            problems.append(f"{name}: unknown reference_ids {sorted(unknown)}")
        cited = set(re.findall(r"\[([^\[\]]+)\]", example.get("answer", "")))
        # Decision: every answer must cite, except an abstention, which makes
        # no policy claim and therefore has nothing to cite (train-style-02).
        is_abstention = "insufficient" in example.get("answer", "").lower()
        if not cited and not is_abstention:
            problems.append(f"{name}: answer has no [source] citation")
        if cited - sources:
            problems.append(f"{name}: answer cites unknown {sorted(cited - sources)}")
        if cited - set(example.get("reference_ids", [])):
            problems.append(f"{name}: answer cites a source not in reference_ids")
    return problems


def check_evaluation(cases: list[dict], sources: set[str]) -> list[str]:
    problems = []
    ids = [case.get("id") for case in cases]
    if len(ids) != len(set(ids)):
        problems.append("evaluation IDs are not unique")
    for case in cases:
        name = case.get("id", "?")
        for field in EVAL_FIELDS:
            if field not in case:
                problems.append(f"{name}: missing '{field}'")
        unknown = set(case.get("expected_sources", [])) - sources
        if unknown:
            problems.append(f"{name}: unknown expected_sources {sorted(unknown)}")
        if case.get("should_abstain") and case.get("expected_sources"):
            problems.append(f"{name}: abstain case should have no expected_sources")
        if not case.get("should_abstain") and not case.get("expected_sources"):
            problems.append(f"{name}: answerable case needs expected_sources")
    return problems


def check_separation(examples: list[dict], cases: list[dict]) -> list[str]:
    """Exact question copies between training and evaluation would be leakage."""
    train_questions = {normalize(example["question"]) for example in examples}
    return [
        f"{case['id']}: question also appears in training"
        for case in cases
        if normalize(case["question"]) in train_questions
    ]


def main() -> int:
    sources = kb_ids()
    examples = load_training()
    cases = load_evaluation()
    print(f"policy sources: {len(sources)} {sorted(sources)}")
    print(f"training examples: {len(examples)}")
    print(f"evaluation cases: {len(cases)} "
          f"({sum(case['should_abstain'] for case in cases)} should abstain)")

    checks = {
        "training records": check_training(examples, sources),
        "evaluation records": check_evaluation(cases, sources),
        "train/eval separation": check_separation(examples, cases),
    }
    failed = False
    for name, problems in checks.items():
        print(f"{'FAIL' if problems else 'PASS'}  {name}")
        for problem in problems:
            print("   -", problem)
        failed = failed or bool(problems)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
