"""Tests for Apple Silicon MPS / device resolution helper."""

from __future__ import annotations

import importlib
from unittest.mock import MagicMock, patch

import pytest


def test_get_torch_device_returns_mps_when_cuda_absent():
    """mps is used when cuda is unavailable but mps is available."""
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    with patch("tools.video._shared.torch", mock_torch):
        from tools.video import _shared
        importlib.reload(_shared)
        device = _shared.get_torch_device()
    assert device == "mps"


def test_get_torch_device_returns_cpu_as_fallback():
    """cpu is the final fallback when neither cuda nor mps is available."""
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = False
    with patch("tools.video._shared.torch", mock_torch):
        from tools.video import _shared
        importlib.reload(_shared)
        device = _shared.get_torch_device()
    assert device == "cpu"


def test_get_torch_device_returns_cuda_when_available():
    """cuda takes priority over mps when both are present."""
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = True
    mock_torch.backends.mps.is_available.return_value = True
    with patch("tools.video._shared.torch", mock_torch):
        from tools.video import _shared
        importlib.reload(_shared)
        device = _shared.get_torch_device()
    assert device == "cuda"
