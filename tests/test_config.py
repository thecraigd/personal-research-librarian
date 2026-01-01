"""Tests for configuration module."""

import pytest
import tempfile
from pathlib import Path

from prl.config import (
    PRLConfig,
    GeneralConfig,
    IndexingConfig,
    EmbeddingConfig,
    RetrievalConfig,
    LLMConfig,
    load_config,
    save_config,
)


def test_default_config():
    """Test default configuration values."""
    config = PRLConfig()

    assert config.general.log_level == "info"
    assert config.indexing.chunk_size == 500
    assert config.indexing.chunk_overlap == 50
    assert ".pdf" in config.indexing.supported_extensions
    assert config.embedding.model == "all-MiniLM-L6-v2"
    assert config.retrieval.top_k == 10
    assert config.retrieval.final_k == 5
    assert config.llm.model == "gemini-3-flash"
    assert config.llm.google.api_version is None
    assert config.llm.google.vertexai is False
    assert config.llm.google.project is None
    assert config.llm.google.location is None
    assert config.llm.google.api_version == "v1"


def test_config_data_path():
    """Test data path resolution."""
    config = PRLConfig()
    config.general.data_dir = "~/.test/prl"

    path = config.data_path
    assert str(path).startswith(str(Path.home()))
    assert "test" in str(path)


def test_config_save_load():
    """Test configuration save and load."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config_path = Path(tmpdir) / "config.toml"

        # Create and save config
        config = PRLConfig()
        config.indexing.chunk_size = 1000
        config.llm.temperature = 0.5

        save_config(config, config_path)

        # Load config
        loaded = load_config(config_path)

        assert loaded.indexing.chunk_size == 1000
        assert loaded.llm.temperature == 0.5


def test_config_ensure_dirs():
    """Test directory creation."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = PRLConfig()
        config.general.data_dir = str(Path(tmpdir) / "new" / "path")

        config.ensure_dirs()

        assert config.data_path.exists()
        assert config.db_path.exists()


def test_indexing_config_extensions():
    """Test indexing configuration extensions."""
    config = IndexingConfig()

    assert ".pdf" in config.supported_extensions
    assert ".md" in config.supported_extensions
    assert ".txt" in config.supported_extensions
    assert ".html" in config.supported_extensions


def test_retrieval_config_mmr_lambda():
    """Test MMR lambda is in valid range."""
    config = RetrievalConfig()

    assert 0 <= config.mmr_lambda <= 1
    assert config.mmr_lambda == 0.7  # Default value


def test_llm_config_model():
    """Test LLM configuration uses Gemini 3 Flash."""
    config = LLMConfig()

    assert config.model == "gemini-3-flash"
    assert config.provider == "google"
    assert config.google.api_version is None
    assert config.google.vertexai is False
