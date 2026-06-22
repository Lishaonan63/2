"""Tests for Apple Silicon MPS / device resolution helper.

These tests mock at sys.modules level so they run without torch installed.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

import pytest


@pytest.fixture()
def mock_torch():
    """Inject a fake torch module into sys.modules for the duration of a test."""
    fake = MagicMock()
    # Restore whatever was there before (real torch, or nothing)
    previous = sys.modules.get("torch", None)
    sys.modules["torch"] = fake
    yield fake
    if previous is None:
        sys.modules.pop("torch", None)
    else:
        sys.modules["torch"] = previous


def test_get_torch_device_returns_mps_when_cuda_absent(mock_torch):
    """mps is used when cuda is unavailable but mps is available."""
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True

    from tools.video._shared import get_torch_device
    assert get_torch_device() == "mps"


def test_get_torch_device_returns_cpu_as_fallback(mock_torch):
    """cpu is the final fallback when neither cuda nor mps is available."""
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False

    from tools.video._shared import get_torch_device
    assert get_torch_device() == "cpu"


def test_get_torch_device_returns_cuda_when_available(mock_torch):
    """cuda takes priority over mps when both are present."""
    mock_torch.cuda.is_available.return_value = True
    mock_torch.backends.mps.is_available.return_value = True

    from tools.video._shared import get_torch_device
    assert get_torch_device() == "cuda"


def test_get_torch_device_returns_cpu_when_torch_not_installed():
    """cpu is returned safely when torch cannot be imported."""
    previous = sys.modules.pop("torch", None)
    try:
        # Make torch unimportable
        sys.modules["torch"] = None  # type: ignore[assignment]
        from tools.video._shared import get_torch_device
        assert get_torch_device() == "cpu"
    finally:
        if previous is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = previous
