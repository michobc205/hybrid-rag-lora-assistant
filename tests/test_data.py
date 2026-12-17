from src.validate_data import check_evaluation, check_separation, check_training, kb_ids

SOURCES = {"refunds", "response-style"}


def good_example(**changes):
    example = {"id": "t1", "context": "[refunds] x", "question": "q?",
               "answer": "Yes. [refunds]", "reference_ids": ["refunds", "response-style"]}
    return {**example, **changes}


def good_case(**changes):
    case = {"id": "e1", "question": "other?", "expected_sources": ["refunds"],
            "required_terms": ["x"], "forbidden_terms": [], "should_abstain": False}
    return {**case, **changes}


def test_real_knowledge_base_has_six_sources():
    assert len(kb_ids()) == 6


def test_valid_training_example_passes():
    assert check_training([good_example()], SOURCES) == []


def test_unknown_reference_and_citation_are_reported():
    problems = check_training([good_example(reference_ids=["nope"], answer="x [ghost]")], SOURCES)
    assert any("unknown reference_ids" in p for p in problems)
    assert any("cites unknown" in p for p in problems)


def test_missing_citation_fails_but_abstention_is_allowed():
    assert check_training([good_example(answer="Yes.")], SOURCES)
    abstain = good_example(answer="The approved material is insufficient. Escalate.")
    assert check_training([abstain], SOURCES) == []


def test_duplicate_ids_are_reported():
    assert check_training([good_example(), good_example()], SOURCES)
    assert check_evaluation([good_case(), good_case()], SOURCES)


def test_abstain_case_must_not_expect_sources():
    assert check_evaluation([good_case(should_abstain=True)], SOURCES)
    assert check_evaluation([good_case(expected_sources=[])], SOURCES)


def test_separation_catches_copied_question():
    leaked = check_separation([good_example(question="Same Question?")],
                              [good_case(question="same   question?")])
    assert leaked
