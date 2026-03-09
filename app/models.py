"""Pydantic request/response schemas."""

from pydantic import BaseModel, Field

from app.config import settings


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=settings.max_input_length)


class SentenceResult(BaseModel):
    sentence: str
    score: float
    label: str
    confidence: float
    n_tokens: int


class AnalysisResult(BaseModel):
    overall_score: float
    label: str
    confidence: float
    ppl: float
    x_ppl: float
    n_tokens: int
    duration_s: float
    sentence_scores: list[SentenceResult]
    token_perplexities: list[float]
    token_labels: list[str]
    burstiness: dict
