import logging
import time

from llama_cpp import Llama

from app.config import settings

logger = logging.getLogger(__name__)


class ModelManager:
    """Loads and manages the observer/performer model pair for Binoculars."""

    def __init__(self):
        self.observer: Llama | None = None
        self.performer: Llama | None = None

    def _load_model(self, path: str, name: str) -> Llama:
        logger.info("Loading %s model from %s ...", name, path)
        start = time.perf_counter()

        model = Llama(
            model_path=path,
            n_ctx=settings.n_ctx,
            n_gpu_layers=settings.n_gpu_layers,
            logits_all=True,
            seed=settings.seed,
            verbose=False,
        )

        elapsed = time.perf_counter() - start
        vocab_size = model.n_vocab()
        logger.info(
            "%s loaded in %.1fs  (vocab=%d, ctx=%d, gpu_layers=%d)",
            name, elapsed, vocab_size, settings.n_ctx, settings.n_gpu_layers,
        )
        return model

    def load(self) -> None:
        self.observer = self._load_model(
            str(settings.observer_path), "Observer (Instruct)"
        )
        self.performer = self._load_model(
            str(settings.performer_path), "Performer (Base)"
        )

        # Verify tokenizer compatibility
        obs_vocab = self.observer.n_vocab()
        perf_vocab = self.performer.n_vocab()
        if obs_vocab != perf_vocab:
            raise RuntimeError(
                f"Vocab size mismatch: observer={obs_vocab}, performer={perf_vocab}. "
                "Binoculars requires models with identical tokenizers."
            )
        logger.info("Tokenizer check passed: both models have vocab_size=%d", obs_vocab)

    def is_loaded(self) -> bool:
        return self.observer is not None and self.performer is not None


model_manager = ModelManager()
