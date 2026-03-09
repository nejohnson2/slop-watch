"""Plotly chart generators for detection results."""

import plotly.graph_objects as go

from app.config import settings


def score_gauge(ai_likelihood: float, label: str) -> str:
    """Create a gauge chart showing AI likelihood percentage.

    ai_likelihood: 0-100 where 100 = certainly AI, 0 = certainly human.
    """
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=ai_likelihood,
        number={"suffix": "%", "font": {"size": 42, "color": "#e0e0e0"}},
        title={"text": label, "font": {"size": 18, "color": "#e0e0e0"}},
        gauge={
            "axis": {
                "range": [0, 100],
                "tickwidth": 1,
                "tickcolor": "#666",
                "tickvals": [0, 25, 50, 75, 100],
                "ticktext": ["Human", "25", "50", "75", "AI"],
            },
            "bar": {"color": "#e0e0e0", "thickness": 0.25},
            "bgcolor": "#222",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "#166534"},
                {"range": [35, 65], "color": "#854d0e"},
                {"range": [65, 100], "color": "#991b1b"},
            ],
            "threshold": {
                "line": {"color": "#ffffff", "width": 3},
                "thickness": 0.8,
                "value": 50,
            },
        },
    ))

    fig.update_layout(
        height=280,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
    )

    return fig.to_html(full_html=False, include_plotlyjs=False)


def perplexity_chart(token_perplexities: list[float], token_labels: list[str]) -> str:
    """Bar chart of per-token perplexity across the text."""
    n = len(token_perplexities)
    x = list(range(n))

    # Color: low perplexity (predictable/AI-like) = red, high = green
    max_ppl = max(token_perplexities) if token_perplexities else 1
    colors = []
    for ppl in token_perplexities:
        ratio = min(ppl / max(max_ppl, 1), 1.0)
        r = int(239 * (1 - ratio) + 34 * ratio)
        g = int(68 * (1 - ratio) + 197 * ratio)
        b = int(68 * (1 - ratio) + 94 * ratio)
        colors.append(f"rgb({r},{g},{b})")

    fig = go.Figure(go.Bar(
        x=x,
        y=token_perplexities,
        marker_color=colors,
        hovertext=[f"{lbl}: {ppl:.1f}" for lbl, ppl in zip(token_labels, token_perplexities)],
        hoverinfo="text",
    ))

    fig.update_layout(
        title={"text": "Per-Token Perplexity", "font": {"size": 14}},
        xaxis_title="Token Position",
        yaxis_title="Perplexity",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        xaxis={"gridcolor": "#333", "showgrid": False},
        yaxis={"gridcolor": "#333"},
    )

    return fig.to_html(full_html=False, include_plotlyjs=False)


def burstiness_chart(sentence_lengths: list[int], mean: float, cv: float) -> str:
    """Bar chart of sentence lengths with mean overlay."""
    n = len(sentence_lengths)
    x = [f"S{i+1}" for i in range(n)]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=x,
        y=sentence_lengths,
        marker_color="#6366f1",
        name="Words per sentence",
        hovertext=[f"Sentence {i+1}: {l} words" for i, l in enumerate(sentence_lengths)],
        hoverinfo="text",
    ))

    # Mean line
    fig.add_hline(
        y=mean,
        line_dash="dash",
        line_color="#eab308",
        annotation_text=f"Mean: {mean:.1f}",
        annotation_font_color="#eab308",
    )

    fig.update_layout(
        title={"text": f"Sentence Length Burstiness (CV={cv:.2f})", "font": {"size": 14}},
        xaxis_title="Sentence",
        yaxis_title="Word Count",
        height=300,
        margin=dict(l=50, r=20, t=40, b=40),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e0e0e0"},
        xaxis={"gridcolor": "#333", "showgrid": False},
        yaxis={"gridcolor": "#333"},
        showlegend=False,
    )

    return fig.to_html(full_html=False, include_plotlyjs=False)


def sentence_heatmap_html(sentence_scores: list[dict]) -> str:
    """Generate inline HTML for per-sentence heatmap.

    Each sentence is a <span> colored from green (human) to red (AI).
    """
    threshold = settings.threshold
    spans = []

    for item in sentence_scores:
        score = item["score"]
        sentence = item["sentence"]
        label = item["label"]
        confidence = item["confidence"]
        n_tokens = item["n_tokens"]

        if label == "Insufficient Text":
            bg = "rgba(128, 128, 128, 0.2)"
            border_color = "#666"
        else:
            # Normalize score relative to threshold
            # Below threshold = AI (red), above = human (green)
            ratio = (score - (threshold * 0.8)) / (threshold * 0.4)
            ratio = max(0.0, min(1.0, ratio))

            r = int(239 * (1 - ratio) + 34 * ratio)
            g = int(68 * (1 - ratio) + 197 * ratio)
            b = int(68 * (1 - ratio) + 94 * ratio)
            bg = f"rgba({r},{g},{b},0.25)"
            border_color = f"rgb({r},{g},{b})"

        tooltip = f"{label} | AI Likelihood: {confidence:.0f}% | Raw Score: {score:.4f} | Tokens: {n_tokens}"

        spans.append(
            f'<span class="sentence-chip" '
            f'style="background:{bg}; border-left: 3px solid {border_color};" '
            f'title="{tooltip}">'
            f"{sentence}</span>"
        )

    return "\n".join(spans)
