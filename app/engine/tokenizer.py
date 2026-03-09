"""Utilities for decoding tokens back to human-readable text."""

from llama_cpp import Llama


def decode_token(model: Llama, token_id: int) -> str:
    """Decode a single token ID to its string representation."""
    try:
        raw = model.detokenize([token_id])
        return raw.decode("utf-8", errors="replace")
    except Exception:
        return f"<{token_id}>"


def decode_tokens(model: Llama, token_ids: list[int]) -> list[str]:
    """Decode a list of token IDs to their string representations."""
    return [decode_token(model, tid) for tid in token_ids]
