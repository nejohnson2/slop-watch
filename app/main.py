"""FastAPI application for Slop Watch — AI content detection."""

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.config import settings, setup_logging
from app.engine.loader import model_manager
from app.engine.binoculars import compute_score, classify
from app.engine.metrics import per_sentence_scores, burstiness_stats, token_perplexities
from app.engine.tokenizer import decode_tokens
from app.visualization.charts import (
    score_gauge,
    perplexity_chart,
    burstiness_chart,
    sentence_heatmap_html,
)

logger = logging.getLogger(__name__)

# Serialize model access (models are stateful with KV cache)
_analysis_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging()
    logger.info("Starting Slop Watch — loading models...")
    model_manager.load()
    logger.info("Models loaded. Ready to analyze.")
    yield
    logger.info("Shutting down Slop Watch.")


app = FastAPI(title="Slop Watch", lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {
        "request": request,
        "max_length": settings.max_input_length,
    })


@app.post("/analyze", response_class=HTMLResponse)
async def analyze(request: Request, text: str = Form(...)):
    if len(text) > settings.max_input_length:
        text = text[: settings.max_input_length]

    if not text.strip():
        return HTMLResponse('<p class="error">Please enter some text to analyze.</p>')

    async with _analysis_lock:
        # Run blocking model inference in a thread pool
        result = await asyncio.to_thread(_run_analysis, text)

    return templates.TemplateResponse("partials/results.html", {
        "request": request,
        **result,
    })


def _run_analysis(text: str) -> dict:
    """Run the full analysis pipeline (blocking, runs in thread)."""
    observer = model_manager.observer
    performer = model_manager.performer

    # Overall Binoculars score
    overall = compute_score(text, observer, performer)
    label, confidence = classify(overall["score"])

    # Per-token perplexity
    tok_ppls = token_perplexities(overall["token_log_probs"])
    # Decode tokens for hover labels (skip BOS, align with shifted logits)
    tok_labels = decode_tokens(observer, overall["tokens"][1:])

    # Per-sentence analysis
    sent_scores = per_sentence_scores(text, observer, performer)

    # Burstiness
    burst = burstiness_stats(text)

    # Generate visualizations
    gauge_html = score_gauge(confidence, label)
    ppl_chart_html = perplexity_chart(tok_ppls, tok_labels)
    burst_chart_html = burstiness_chart(
        burst["sentence_lengths"], burst["mean"], burst["cv"]
    )
    heatmap_html = sentence_heatmap_html(sent_scores)

    return {
        "score": overall["score"],
        "label": label,
        "confidence": confidence,
        "ppl": overall["ppl"],
        "x_ppl": overall["x_ppl"],
        "n_tokens": overall["n_tokens"],
        "duration_s": overall["duration_s"],
        "gauge_html": gauge_html,
        "ppl_chart_html": ppl_chart_html,
        "burst_chart_html": burst_chart_html,
        "heatmap_html": heatmap_html,
        "n_sentences": len(sent_scores),
    }


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "models_loaded": model_manager.is_loaded(),
    }
