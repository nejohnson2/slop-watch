# Slop Watch

Local AI-generated text detection using the [Binoculars](https://arxiv.org/abs/2401.12070) zero-shot method. No model training required — uses cross-perplexity ratios between a base/instruct model pair to distinguish AI from human writing.

## How It Works

The Binoculars method runs input text through two related LLMs (Mistral-7B base and Instruct) and computes:
- **Perplexity** from the observer model (how surprised it is by the text)
- **Cross-perplexity** between the performer and observer (how much their predictions agree)
- **Score = perplexity / cross-perplexity** — AI text scores below a threshold, human text above

The web UI provides four visualizations:
1. **Score gauge** — overall verdict with confidence
2. **Per-sentence heatmap** — color-coded sentences (green=human, red=AI)
3. **Perplexity distribution** — per-token perplexity chart (AI=flat, human=spiky)
4. **Burstiness plot** — sentence length variation (AI=uniform, human=varied)

## Requirements

- macOS with Apple Silicon (Metal acceleration)
- Python 3.11+
- ~15GB disk for model files
- ~18GB RAM during inference (48GB recommended)

## Setup

```bash
# 1. Create venv and install dependencies
make setup

# 2. Download model files (~15GB)
make download-models

# 3. Copy and edit environment config (optional — defaults work)
cp .env.example .env
```

### Metal Installation Note

The `make setup` target installs `llama-cpp-python` with Metal support via:
```bash
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python
```

If this fails, ensure Xcode command line tools are installed: `xcode-select --install`

## Usage

```bash
# Development mode (auto-reload)
make dev

# Production mode
make run
```

Open http://127.0.0.1:8000 in your browser. Paste text and click "Analyze."

## Models

| Role | Model | Quantization | Size |
|------|-------|-------------|------|
| Observer | Mistral-7B-Instruct-v0.3 | Q8_0 | ~7.7 GB |
| Performer | Mistral-7B-v0.3 (base) | Q8_0 | ~7.7 GB |

Q8_0 quantization preserves logit fidelity needed for accurate cross-perplexity computation.

## Threshold Calibration

The default thresholds are from the original paper (calibrated on Falcon-7B pairs). **These will need empirical recalibration for the Mistral pair.** To calibrate:

1. Collect samples of known AI-generated and human-written text
2. Run them through the tool and record scores
3. Adjust `BINOCULARS_THRESHOLD_LOW_FPR` and `BINOCULARS_THRESHOLD_ACCURACY` in `.env`

## Limitations

- Short texts (< ~50 words) produce less reliable scores
- Thresholds need calibration for the Mistral model pair
- Heavily edited/paraphrased AI text may evade detection
- Only analyzes English text reliably
- Single-user: requests are serialized (no concurrent analysis)

## References

- [Binoculars: Zero-Shot Detection of LLM-Generated Text](https://arxiv.org/abs/2401.12070) (Hans et al., 2024)
- [HuggingFace Blog: Detecting LLM-Generated Text with Binoculars](https://huggingface.co/blog/dmicz/binoculars-text-detection)
