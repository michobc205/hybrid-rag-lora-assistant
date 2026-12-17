from src.retrieval import build_index, load_chunks, retrieve, search


def test_chunks_keep_source_metadata():
    chunks = load_chunks()
    assert len(chunks) == 16
    assert {c.doc_id for c in chunks} == {
        "account-security", "incidents", "refunds", "response-style", "shipping", "subscriptions"}
    refunds = [c for c in chunks if c.doc_id == "refunds"]
    assert [c.position for c in refunds] == [0, 1, 2]
    assert all(c.title and c.text for c in chunks)


def test_metadata_survives_the_vector_index(embed):
    client = build_index(load_chunks(), embed)
    hit = search(client, "delivery address after the warehouse packs the order", 1, embed)[0]
    assert hit["doc_id"] == "shipping" and {"title", "position", "text", "score"} <= hit.keys()


def test_weak_match_abstains_without_evidence(embed):
    client = build_index(load_chunks(), embed)
    result = retrieve(client, "Where can I park my bicycle near campus?", 3, 0.30, embed)
    assert result["answerable"] is False and result["evidence"] == []


def test_strong_match_returns_evidence(embed):
    client = build_index(load_chunks(), embed)
    result = retrieve(client, "Can support change a delivery address after the warehouse packs the order?",
                      3, 0.30, embed)
    assert result["answerable"] and result["evidence"][0]["doc_id"] == "shipping"
