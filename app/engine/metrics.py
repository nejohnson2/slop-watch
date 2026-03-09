"""Per-sentence scoring and burstiness analysis."""

import logging

import numpy as np
import nltk

from llama_cpp import Llama

from app.engine.binoculars import compute_score, classify, MIN_TOKENS

logger = logging.getLogger(__name__)

# Ensure punkt tokenizer is available
try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt_tab", quiet=True)


def per_sentence_scores(
    text: str,
    observer: Llama,
    performer: Llama,
) -> list[dict]:
    """Compute Binoculars score for each sentence in the text.

    Returns list of dicts with keys: sentence, score, label, confidence, n_tokens
    """
    sentences = nltk.sent_tokenize(text)
    results = []

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue

        result = compute_score(sent, observer, performer)
        score = result["score"]
        label, confidence = classify(score)

        # Flag short sentences as unreliable
        if result["n_tokens"] < MIN_TOKENS:
            label = "Insufficient Text"
            confidence = 0.0

        results.append({
            "sentence": sent,
            "score": score,
            "label": label,
            "confidence": confidence,
            "n_tokens": result["n_tokens"],
        })

    return results


def burstiness_stats(text: str) -> dict:
    """Compute burstiness metrics from sentence length variation.

    AI text tends toward uniform sentence lengths (low burstiness).
    Human text has more variation (high burstiness).
    """
    sentences = nltk.sent_tokenize(text)
    lengths = [len(s.split()) for s in sentences if s.strip()]

    if len(lengths) < 2:
        return {
            "sentence_lengths": lengths,
            "mean": float(lengths[0]) if lengths else 0.0,
            "std": 0.0,
            "cv": 0.0,
            "n_sentences": len(lengths),
        }

    lengths_arr = np.array(lengths, dtype=np.float64)
    mean = float(np.mean(lengths_arr))
    std = float(np.std(lengths_arr, ddof=1))
    cv = std / mean if mean > 0 else 0.0

    return {
        "sentence_lengths": lengths,
        "mean": round(mean, 1),
        "std": round(std, 1),
        "cv": round(cv, 3),
        "n_sentences": len(lengths),
    }


def token_perplexities(token_log_probs: list[float]) -> list[float]:
    """Convert per-token log probs to per-token perplexity values."""
    return [float(np.exp(-lp)) for lp in token_log_probs]
