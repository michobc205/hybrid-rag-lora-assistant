from src.generation import ABSTAIN_TEXT, answer_question, validate_answer
from src.retrieval import build_index, load_chunks


def test_valid_citation_is_answered():
    assert validate_answer("Yes. [refunds]", ["refunds"])[0] == "answered"


def test_missing_citation_is_rejected():
    status, reason, _ = validate_answer("Yes.", ["refunds"])
    assert (status, reason) == ("rejected", "no citation")


def test_unretrieved_citation_is_rejected():
    assert validate_answer("Yes. [shipping]", ["refunds"])[0] == "rejected"


def test_insufficient_is_an_abstention():
    assert validate_answer(ABSTAIN_TEXT, ["refunds"])[0] == "abstained"


def test_weak_retrieval_abstains_and_never_calls_the_model(embed):
    client = build_index(load_chunks(), embed)
    # model and tokenizer are None: any attempt to generate would crash this test.
    result = answer_question("Where can I park my bicycle near campus?", client, None, None,
                             "rag-base", embed)
    assert result["status"] == "abstained" and result["model_called"] is False
    assert result["answer"] == ABSTAIN_TEXT
