from src.evaluation import aggregate, forbidden_found, score_case, style_ok, term_coverage


def test_term_coverage_is_case_insensitive_and_partial():
    assert term_coverage("The SECURE upload portal", ["secure upload portal", "never"]) == 0.5
    assert term_coverage("anything", []) is None


def test_forbidden_terms_are_found_by_exact_phrase_only():
    assert forbidden_found("support can change the address", ["can change the address"])
    # Known limit of a lexical rubric: a reworded wrong claim is not found.
    assert forbidden_found("support can change a delivery address", ["can change the address"]) == []


def test_style_rules():
    assert style_ok("Short answer. [refunds]")
    assert not style_ok("Answer.\n\nQuestion: again?")
    assert not style_ok(" ".join(["word"] * 61))
    assert not style_ok("")


def make_result(status, answer="x", system="rag-base"):
    return {"system": system, "status": status, "reason": "r", "answer": answer,
            "citations": [], "seconds": 1.0, "model_called": True}


CASE = {"id": "c", "should_abstain": False, "required_terms": ["x"], "forbidden_terms": []}
ABSTAIN = {"id": "a", "should_abstain": True, "required_terms": [], "forbidden_terms": []}


def test_unsupported_answer_counts_as_delivered():
    row = score_case(ABSTAIN, make_result("answered"))
    assert row["unsupported_delivered"] and not row["success"] and not row["decision_correct"]


def test_aggregate_separates_success_and_delivery():
    rows = [score_case(CASE, make_result("answered")), score_case(ABSTAIN, make_result("abstained"))]
    stats = aggregate(rows)
    assert stats["end_to_end_success"] == 1.0 and stats["unsupported_delivered"] == 0
