"""Core Binoculars scoring algorithm.

Implements the method from "Binoculars: Zero-Shot Detection of LLM-Generated Text"
(arXiv:2401.12070). The score is the ratio of perplexity to cross-perplexity
computed from an observer/performer model pair.

AI-generated text produces scores BELOW the threshold.
Human-written text produces scores ABOVE the threshold.
"""

import logging
import time

import numpy as np
from scipy.special import log_softmax, softmax

from llama_cpp import Llama

from app.config import settings

logger = logging.getLogger(__name__)

# Minimum tokens for a reliable score
MIN_TOKENS = 5


def _get_logits(model: Llama, tokens: list[int]) -> np.ndarray:
    """Run a forward pass and return logits for all token positions.

    Returns:
        np.ndarray of shape [n_tokens, vocab_size]
    """
    model.reset()
    model.eval(tokens)

    n_tokens = len(tokens)
    n_vocab = model.n_vocab()

    # llama-cpp-python stores logits in model.scores after eval with logits_all=True
    # scores is a list of rows; each row is the logit vector for that position
    logits = np.zeros((n_tokens, n_vocab), dtype=np.float32)
    for i in range(n_tokens):
        logits[i] = model.scores[i]

    return logits


def compute_score(
    text: str,
    observer: Llama,
    performer: Llama,
) -> dict:
    """Compute the Binoculars score for a text string.

    Returns dict with:
        score: float - the binoculars score (higher = more human)
        token_log_probs: list[float] - per-token log probs from observer
        tokens: list[int] - token ids
        ppl: float - observer perplexity
        x_ppl: float - cross-perplexity
    """
    start = time.perf_counter()

    # Tokenize using the observer (both models share the same tokenizer)
    tokens = observer.tokenize(text.encode("utf-8"), add_bos=True)
    n_tokens = len(tokens)

    if n_tokens < MIN_TOKENS:
        logger.warning("Text too short (%d tokens), need at least %d", n_tokens, MIN_TOKENS)
        return {
            "score": float("nan"),
            "token_log_probs": [],
            "tokens": tokens,
            "ppl": float("nan"),
            "x_ppl": float("nan"),
            "n_tokens": n_tokens,
            "duration_s": 0.0,
        }

    # Forward pass through both models
    observer_logits = _get_logits(observer, tokens)  # [n, vocab]
    performer_logits = _get_logits(performer, tokens)  # [n, vocab]

    # Shift: use logits[i] to predict token[i+1]
    obs_shifted = observer_logits[:-1]   # [n-1, vocab]
    perf_shifted = performer_logits[:-1]  # [n-1, vocab]
    labels = np.array(tokens[1:])         # [n-1]

    # Log-softmax of observer logits (numerically stable)
    obs_log_probs = log_softmax(obs_shifted, axis=-1)  # [n-1, vocab]

    # --- Perplexity (from observer) ---
    # Gather log-prob of the actual next token at each position
    token_log_probs = obs_log_probs[np.arange(len(labels)), labels]  # [n-1]
    ppl = float(np.exp(-np.mean(token_log_probs)))

    # --- Cross-perplexity ---
    # H(performer || observer) = -sum(softmax(performer) * log_softmax(observer))
    perf_probs = softmax(perf_shifted, axis=-1)  # [n-1, vocab]
    cross_entropy_per_pos = -np.sum(perf_probs * obs_log_probs, axis=-1)  # [n-1]
    x_ppl = float(np.exp(np.mean(cross_entropy_per_pos)))

    # --- Binoculars score ---
    score = ppl / x_ppl

    elapsed = time.perf_counter() - start
    logger.info(
        "Binoculars score=%.4f  ppl=%.2f  x_ppl=%.2f  tokens=%d  time=%.2fs",
        score, ppl, x_ppl, n_tokens, elapsed,
    )

    return {
        "score": float(score),
        "token_log_probs": token_log_probs.tolist(),
        "tokens": tokens,
        "ppl": ppl,
        "x_ppl": x_ppl,
        "n_tokens": n_tokens,
        "duration_s": elapsed,
    }


def score_to_ai_likelihood(score: float) -> float:
    """Convert a raw Binoculars score to a 0-100 AI likelihood percentage.

    Uses a sigmoid mapping centered on the threshold. Scores below the
    threshold map to >50% (likely AI), scores above map to <50% (likely human).
    The steepness controls how quickly certainty grows with distance from threshold.
    """
    if np.isnan(score):
        return 50.0

    threshold = settings.threshold
    # Normalize distance from threshold; steepness controls sensitivity
    steepness = 15.0
    z = -steepness * (score - threshold)
    # Sigmoid: maps to (0, 1), then scale to 0-100
    ai_pct = 100.0 / (1.0 + np.exp(-z))
    return float(np.clip(ai_pct, 0.5, 99.5))


def classify(score: float) -> tuple[str, float]:
    """Classify a Binoculars score into a label and AI likelihood percentage.

    Returns:
        (label, ai_likelihood) where label is one of:
        "AI-Generated", "Uncertain", "Human-Written"
        and ai_likelihood is 0-100 (higher = more likely AI)
    """
    ai_pct = score_to_ai_likelihood(score)

    if np.isnan(score):
        return "Insufficient Text", ai_pct

    if ai_pct >= 65:
        return "AI-Generated", ai_pct
    elif ai_pct <= 35:
        return "Human-Written", ai_pct
    else:
        return "Uncertain", ai_pct
