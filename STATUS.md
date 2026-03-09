# Status

## Current State
All source code written and syntax-verified. Project is ready for `make setup` and `make download-models`.

## Completed
- Project scaffolding (dirs, gitignore, env, Makefile, requirements)
- `app/config.py` — Pydantic Settings with all tuneable params
- `app/engine/loader.py` — Model loading with Metal offload, vocab validation
- `app/engine/binoculars.py` — Core Binoculars scoring (cross-perplexity / perplexity ratio)
- `app/engine/metrics.py` — Per-sentence scoring, burstiness stats, token perplexities
- `app/engine/tokenizer.py` — Token decode utilities
- `app/visualization/charts.py` — Plotly gauge, perplexity chart, burstiness chart, sentence heatmap
- `app/main.py` — FastAPI with HTMX, async lock for model access
- `app/models.py` — Pydantic schemas
- Templates (base, index, results partial)
- CSS styling (dark theme)
- README with setup instructions

## Next Steps
- [ ] Run `make setup` to install dependencies
- [ ] Run `make download-models` to fetch GGUF files
- [ ] Test end-to-end with `make dev`
- [ ] Verify `llama-cpp-python` `scores` API behaves as expected (may need adaptation)
- [ ] Calibrate thresholds with known AI/human text samples
- [ ] Add image detection (future phase)
