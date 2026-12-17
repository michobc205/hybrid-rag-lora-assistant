"""One prompt format, shared by training and by both answer systems.

Training and inference must serialize the prompt in exactly the same way,
otherwise the adapter would learn from a format it never sees later.
"""

PROMPT_TEMPLATE = "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"


def format_context(chunks: list[dict]) -> str:
    """Retrieved chunks as '[source-id] text' lines (same shape as training data)."""
    return "\n".join(f"[{chunk['doc_id']}] {chunk['text']}" for chunk in chunks)


def build_prompt(context: str, question: str) -> str:
    return PROMPT_TEMPLATE.format(context=context, question=question)
