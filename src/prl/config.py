"""Configuration management for PRL."""

import os
from pathlib import Path
from typing import Optional
import toml
from pydantic import BaseModel, Field


class GeneralConfig(BaseModel):
    """General configuration settings."""

    data_dir: str = "~/.local/share/prl"
    log_level: str = "info"


class IndexingConfig(BaseModel):
    """Indexing configuration settings."""

    chunk_size: int = 500  # tokens
    chunk_overlap: int = 50  # tokens
    supported_extensions: list[str] = Field(
        default_factory=lambda: [".pdf", ".md", ".txt", ".html"]
    )


class EmbeddingConfig(BaseModel):
    """Embedding model configuration."""

    model: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    device: str = "cpu"  # or "mps" for Apple Silicon


class RetrievalConfig(BaseModel):
    """Retrieval configuration settings."""

    top_k: int = 10
    final_k: int = 5
    mmr_lambda: float = 0.7
    min_score: float = 0.3


class GoogleLLMConfig(BaseModel):
    """Google-specific LLM configuration."""

    api_key_env: str = "GOOGLE_API_KEY"
    api_version: Optional[str] = None
    vertexai: bool = False
    project: Optional[str] = None
    location: Optional[str] = None


class LLMConfig(BaseModel):
    """LLM configuration settings."""

    provider: str = "google"
    model: str = "gemini-3-flash"
    temperature: float = 0.3
    max_tokens: int = 1024
    google: GoogleLLMConfig = Field(default_factory=GoogleLLMConfig)


class PRLConfig(BaseModel):
    """Main configuration for PRL."""

    general: GeneralConfig = Field(default_factory=GeneralConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)

    @property
    def data_path(self) -> Path:
        """Get the resolved data directory path."""
        return Path(self.general.data_dir).expanduser()

    @property
    def db_path(self) -> Path:
        """Get the LanceDB database path."""
        return self.data_path / "lancedb"

    def ensure_dirs(self) -> None:
        """Ensure all required directories exist."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.db_path.mkdir(parents=True, exist_ok=True)


def get_config_path() -> Path:
    """Get the configuration file path."""
    if env_path := os.environ.get("PRL_CONFIG"):
        return Path(env_path)
    return Path.home() / ".config" / "prl" / "config.toml"


def load_config(config_path: Optional[Path] = None) -> PRLConfig:
    """Load configuration from file or return defaults."""
    path = config_path or get_config_path()

    if path.exists():
        with open(path) as f:
            data = toml.load(f)
        return PRLConfig(**data)

    return PRLConfig()


def save_config(config: PRLConfig, config_path: Optional[Path] = None) -> None:
    """Save configuration to file."""
    path = config_path or get_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as f:
        toml.dump(config.model_dump(), f)


# Global config instance
_config: Optional[PRLConfig] = None


def get_config() -> PRLConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = load_config()
    return _config


def set_config(config: PRLConfig) -> None:
    """Set the global configuration instance."""
    global _config
    _config = config
