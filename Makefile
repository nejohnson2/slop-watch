.PHONY: setup download-models dev run clean help

PYTHON := .venv/bin/python
PIP := .venv/bin/pip
UVICORN := .venv/bin/uvicorn

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

.venv:
	python3 -m venv .venv

setup: .venv  ## Create venv and install dependencies (with Metal support)
	$(PIP) install --upgrade pip
	CMAKE_ARGS="-DGGML_METAL=on" $(PIP) install llama-cpp-python --no-cache-dir
	$(PIP) install -r requirements.txt
	$(PYTHON) -c "import nltk; nltk.download('punkt_tab', quiet=True)"
	@echo "\n✅ Setup complete. Run 'make download-models' next."

download-models:  ## Download GGUF model files (~15GB total)
	@mkdir -p models
	$(PYTHON) -c "\
from huggingface_hub import hf_hub_download; \
print('Downloading Mistral-7B-Instruct-v0.3 (observer)...'); \
hf_hub_download('bartowski/Mistral-7B-Instruct-v0.3-GGUF', \
    'Mistral-7B-Instruct-v0.3-Q8_0.gguf', local_dir='./models/'); \
print('Downloading Mistral-7B-v0.3 (performer)...'); \
hf_hub_download('QuantFactory/Mistral-7B-v0.3-GGUF', \
    'Mistral-7B-v0.3.Q8_0.gguf', local_dir='./models/')"
	@echo "\n✅ Models downloaded to ./models/"

dev:  ## Run in development mode with auto-reload
	$(UVICORN) app.main:app --host 127.0.0.1 --port 8000 --reload

run:  ## Run in production mode
	$(UVICORN) app.main:app --host 127.0.0.1 --port 8000

clean:  ## Remove venv and caches
	rm -rf .venv __pycache__ app/__pycache__ app/engine/__pycache__ app/visualization/__pycache__
