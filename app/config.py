import logging
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # Model paths (relative to project root)
    observer_model_path: str = "models/Mistral-7B-Instruct-v0.3-Q8_0.gguf"
    performer_model_path: str = "models/Mistral-7B-v0.3.Q8_0.gguf"

    # Model settings
    n_ctx: int = 2048
    n_gpu_layers: int = -1  # -1 = offload all layers to GPU

    # Binoculars thresholds
    binoculars_threshold_low_fpr: float = 0.8536432310785527
    binoculars_threshold_accuracy: float = 0.9015310749276843
    threshold_mode: str = "low_fpr"  # "low_fpr" or "accuracy"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    max_input_length: int = 4096

    # Reproducibility
    seed: int = 42
    log_level: str = "INFO"

    @property
    def threshold(self) -> float:
        if self.threshold_mode == "low_fpr":
            return self.binoculars_threshold_low_fpr
        return self.binoculars_threshold_accuracy

    @property
    def observer_path(self) -> Path:
        return Path(self.observer_model_path)

    @property
    def performer_path(self) -> Path:
        return Path(self.performer_model_path)


settings = Settings()


def setup_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
