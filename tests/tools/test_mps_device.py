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


def test_upscale_build_upsampler_resolves_device(monkeypatch):
    """_build_upsampler must resolve correct device and half precision properties."""
    import sys
    from unittest.mock import MagicMock
    import importlib

    # Mock torch, basicsr, realesrgan
    fake_torch = MagicMock()
    fake_torch.device = lambda x: f"device({x})"
    fake_rrdbnet = MagicMock()
    fake_realesrganer = MagicMock()
    
    # We must patch sys.modules before importing/reloading upscale
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    
    # Mock basicsr and realesrgan
    basicsr_mock = MagicMock()
    basicsr_mock.archs = MagicMock()
    basicsr_mock.archs.rrdbnet_arch = MagicMock()
    basicsr_mock.archs.rrdbnet_arch.RRDBNet = fake_rrdbnet
    monkeypatch.setitem(sys.modules, "basicsr", basicsr_mock)
    monkeypatch.setitem(sys.modules, "basicsr.archs", basicsr_mock.archs)
    monkeypatch.setitem(sys.modules, "basicsr.archs.rrdbnet_arch", basicsr_mock.archs.rrdbnet_arch)
    
    realesrgan_mock = MagicMock()
    realesrgan_mock.RealESRGANer = fake_realesrganer
    monkeypatch.setitem(sys.modules, "realesrgan", realesrgan_mock)

    # We need to mock get_torch_device inside tools.video._shared
    fake_shared = MagicMock()
    monkeypatch.setitem(sys.modules, "tools.video._shared", fake_shared)

    from tools.enhancement import upscale
    importlib.reload(upscale)

    # Case 1: Device is mps -> half should be False, device should be device(mps)
    fake_shared.get_torch_device.return_value = "mps"
    tool = upscale.Upscale()
    tool._build_upsampler(scale=4, model_name="RealESRGAN_x4plus", denoise_strength=0.5, face_enhance=False)
    fake_realesrganer.assert_called_with(
        scale=4,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        model=fake_rrdbnet(),
        dni_weight=0.5,
        half=False,
        device="device(mps)",
    )

    # Case 2: Device is cuda -> half should be True, device should be device(cuda)
    fake_realesrganer.reset_mock()
    fake_shared.get_torch_device.return_value = "cuda"
    tool._build_upsampler(scale=4, model_name="RealESRGAN_x4plus", denoise_strength=0.5, face_enhance=False)
    fake_realesrganer.assert_called_with(
        scale=4,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        model=fake_rrdbnet(),
        dni_weight=0.5,
        half=True,
        device="device(cuda)",
    )

    # Case 3: face_enhance is True -> GFPGANer must be instantiated with correct device
    fake_realesrganer.reset_mock()
    fake_gfpganer = MagicMock()
    gfpgan_mock = MagicMock()
    gfpgan_mock.GFPGANer = fake_gfpganer
    monkeypatch.setitem(sys.modules, "gfpgan", gfpgan_mock)

    fake_shared.get_torch_device.return_value = "mps"
    tool._build_upsampler(scale=4, model_name="RealESRGAN_x4plus", denoise_strength=0.5, face_enhance=True)
    fake_gfpganer.assert_called_with(
        model_path="https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth",
        upscale=4,
        arch="clean",
        channel_multiplier=2,
        bg_upsampler=fake_realesrganer(),
        device="device(mps)",
    )


@pytest.mark.parametrize("module_path,class_name", [
    ("tools.enhancement.face_restore", "FaceRestore"),
    ("tools.video.ltx_video_local", "LTXVideoLocal"),
])
def test_local_gpu_tool_mentions_apple_silicon(module_path, class_name):
    """Every LOCAL_GPU tool must tell users MPS/Apple Silicon works."""
    import importlib
    mod = importlib.import_module(module_path)
    cls = getattr(mod, class_name)
    tool = cls()
    inst = tool.install_instructions
    assert "MPS" in inst or "Apple" in inst or "macOS" in inst, (
        f"{class_name}.install_instructions has no Apple Silicon guidance: {inst!r}"
    )


def test_face_restore_build_upsampler_resolves_device(monkeypatch):
    """FaceRestore must resolve correct device and half precision properties in execute."""
    import sys
    from unittest.mock import MagicMock
    import importlib

    # Mock cv2, torch, basicsr, realesrgan, gfpgan
    fake_cv2 = MagicMock()
    fake_cv2.imread.return_value = "fake_image_data"
    fake_cv2.imwrite.return_value = True

    fake_torch = MagicMock()
    fake_torch.device = lambda x: f"device({x})"

    fake_rrdbnet = MagicMock()
    fake_realesrganer = MagicMock()
    fake_gfpganer = MagicMock()

    # Mock restorer enhance method
    fake_restorer_instance = MagicMock()
    fake_restorer_instance.enhance.return_value = (None, [1], "fake_restored_image")
    fake_gfpganer.return_value = fake_restorer_instance

    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    basicsr_mock = MagicMock()
    basicsr_mock.archs = MagicMock()
    basicsr_mock.archs.rrdbnet_arch = MagicMock()
    basicsr_mock.archs.rrdbnet_arch.RRDBNet = fake_rrdbnet
    monkeypatch.setitem(sys.modules, "basicsr", basicsr_mock)
    monkeypatch.setitem(sys.modules, "basicsr.archs", basicsr_mock.archs)
    monkeypatch.setitem(sys.modules, "basicsr.archs.rrdbnet_arch", basicsr_mock.archs.rrdbnet_arch)

    realesrgan_mock = MagicMock()
    realesrgan_mock.RealESRGANer = fake_realesrganer
    monkeypatch.setitem(sys.modules, "realesrgan", realesrgan_mock)

    gfpgan_mock = MagicMock()
    gfpgan_mock.GFPGANer = fake_gfpganer
    monkeypatch.setitem(sys.modules, "gfpgan", gfpgan_mock)

    fake_shared = MagicMock()
    monkeypatch.setitem(sys.modules, "tools.video._shared", fake_shared)

    from tools.enhancement import face_restore
    importlib.reload(face_restore)

    # Mock Path.exists to return True
    from pathlib import Path
    monkeypatch.setattr(Path, "exists", lambda self: True)
    monkeypatch.setattr(Path, "mkdir", lambda self, *args, **kwargs: None)

    # Case 1: Device is mps -> half should be False, device should be device(mps)
    fake_shared.get_torch_device.return_value = "mps"
    tool = face_restore.FaceRestore()
    
    result = tool.execute({
        "input_path": "dummy.png",
        "bg_upsampler": True,
    })
    
    assert result.success is True
    fake_realesrganer.assert_called_with(
        scale=2,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        model=fake_rrdbnet(),
        tile=400,
        tile_pad=10,
        pre_pad=0,
        half=False,
        device="device(mps)",
    )
    fake_gfpganer.assert_called_with(
        model_path="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        upscale=2,
        arch="CodeFormer",
        bg_upsampler=fake_realesrganer(),
        device="device(mps)",
    )

    # Case 2: Device is cuda -> half should be True, device should be device(cuda)
    fake_realesrganer.reset_mock()
    fake_gfpganer.reset_mock()
    fake_shared.get_torch_device.return_value = "cuda"

    result = tool.execute({
        "input_path": "dummy.png",
        "bg_upsampler": True,
    })

    assert result.success is True
    fake_realesrganer.assert_called_with(
        scale=2,
        model_path="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth",
        model=fake_rrdbnet(),
        tile=400,
        tile_pad=10,
        pre_pad=0,
        half=True,
        device="device(cuda)",
    )
    fake_gfpganer.assert_called_with(
        model_path="https://github.com/sczhou/CodeFormer/releases/download/v0.1.0/codeformer.pth",
        upscale=2,
        arch="CodeFormer",
        bg_upsampler=fake_realesrganer(),
        device="device(cuda)",
    )

