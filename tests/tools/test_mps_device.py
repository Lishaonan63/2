"""Tests for Apple Silicon MPS / device resolution helper."""

from __future__ import annotations

import pytest
from unittest.mock import patch

torch = pytest.importorskip("torch")


def test_get_torch_device_returns_mps_when_cuda_absent():
    """mps is used when cuda is unavailable but mps is available."""
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=True):
        from tools.video._shared import get_torch_device
        assert get_torch_device() == "mps"


def test_get_torch_device_returns_cpu_as_fallback():
    """cpu is the final fallback when neither cuda nor mps is available."""
    with patch("torch.cuda.is_available", return_value=False), \
         patch("torch.backends.mps.is_available", return_value=False):
        from tools.video._shared import get_torch_device
        assert get_torch_device() == "cpu"


def test_get_torch_device_returns_cuda_when_available():
    """cuda takes priority over mps when both are present."""
    with patch("torch.cuda.is_available", return_value=True), \
         patch("torch.backends.mps.is_available", return_value=True):
        from tools.video._shared import get_torch_device
        assert get_torch_device() == "cuda"
