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


def test_load_diffusers_pipeline_routes_to_mps(monkeypatch):
    """load_diffusers_pipeline must call .to('mps') on Apple Silicon when offload is off."""
    import importlib

    fake_torch = MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.cuda.is_bf16_supported.return_value = False
    fake_torch.backends.mps.is_available.return_value = True
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"

    fake_pipeline_instance = MagicMock()
    fake_pipeline_class = MagicMock()
    fake_pipeline_class.from_pretrained = MagicMock(return_value=fake_pipeline_instance)
    fake_diffusers = MagicMock()
    fake_diffusers.LTXPipeline = fake_pipeline_class

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    from tools.video import _shared
    importlib.reload(_shared)

    _shared.load_diffusers_pipeline("LTXPipeline", "Lightricks/LTX-Video", enable_offload=False)

    fake_pipeline_instance.to.assert_called_once_with("mps")
    # Fix 2: verify MPS uses float16, not bfloat16
    fake_pipeline_class.from_pretrained.assert_called_once_with(
        "Lightricks/LTX-Video", torch_dtype="float16"
    )


def test_load_diffusers_pipeline_offload_falls_back_on_mps(monkeypatch):
    """enable_offload=True on MPS must NOT call enable_model_cpu_offload() — it's CUDA-only."""
    import importlib

    fake_torch = MagicMock()
    fake_torch.cuda.is_available.return_value = False
    fake_torch.cuda.is_bf16_supported.return_value = False
    fake_torch.backends.mps.is_available.return_value = True
    fake_torch.float16 = "float16"
    fake_torch.bfloat16 = "bfloat16"

    fake_pipeline_instance = MagicMock()
    fake_pipeline_class = MagicMock()
    fake_pipeline_class.from_pretrained = MagicMock(return_value=fake_pipeline_instance)
    fake_diffusers = MagicMock()
    fake_diffusers.LTXPipeline = fake_pipeline_class

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "diffusers", fake_diffusers)

    from tools.video import _shared
    importlib.reload(_shared)

    _shared.load_diffusers_pipeline("LTXPipeline", "Lightricks/LTX-Video", enable_offload=True)

    # Must NOT call enable_model_cpu_offload() on MPS
    fake_pipeline_instance.enable_model_cpu_offload.assert_not_called()
    # Must fall back to .to("mps")
    fake_pipeline_instance.to.assert_called_once_with("mps")


def test_upscale_install_instructions_mentions_apple_silicon():
    """install_instructions must not tell M-series users they need CUDA."""
    from tools.enhancement.upscale import Upscale
    tool = Upscale()
    inst = tool.install_instructions
    assert "MPS" in inst or "Apple" in inst or "macOS" in inst, (
        f"install_instructions is CUDA-only, misleads Apple Silicon users: {inst!r}"
    )
