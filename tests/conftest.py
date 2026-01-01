"""Pytest configuration and fixtures."""

import pytest
import tempfile
from pathlib import Path

from prl.config import PRLConfig, set_config


@pytest.fixture(autouse=True)
def temp_config():
    """Set up a temporary configuration for tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        config = PRLConfig()
        config.general.data_dir = tmpdir
        set_config(config)
        yield config


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield Path(tmpdir)
