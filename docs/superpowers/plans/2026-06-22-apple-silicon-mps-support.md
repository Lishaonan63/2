# Apple Silicon MPS GPU Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make all `LOCAL_GPU` tools in OpenMontage use Apple Silicon Metal GPU (via PyTorch MPS backend) instead of failing silently or requiring CUDA.

**Architecture:** Add a single `get_torch_device()` helper in `tools/video/_shared.py` that resolves the best available device (`cuda → mps → cpu`) at runtime. Patch all call sites that currently hardcode `"cuda"` or use `torch.cuda.is_available()` to call this helper instead. Update `install_instructions` strings to remove the CUDA-only language.

**Tech Stack:** Python, PyTorch (MPS is in stock `pip install torch` on macOS ≥ 12.3), diffusers, realesrgan, gfpgan. No new dependencies required.

---

## File Map

| File | Change |
|------|--------|
| `tools/video/_shared.py` | Add `get_torch_device()` helper; patch `load_diffusers_pipeline()` to use it; fix dtype logic |
| `tools/enhancement/upscale.py` | Replace `torch.cuda.is_available()` with `get_torch_device()`; fix `install_instructions` |
| `tools/enhancement/face_restore.py` | Fix `install_instructions` to remove CUDA-only language |
| `tools/video/ltx_video_local.py` | Fix `install_instructions` (via `local_install_instructions()` in `_shared.py`) |
| `tools/video/wan_video.py` | Same (uses `local_install_instructions()`) |
| `tools/video/hunyuan_video.py` | Same |
| `tools/video/cogvideo_video.py` | Same |
| `tests/tools/test_mps_device.py` | New — unit tests for `get_torch_device()` and patched pipeline loader |

---

## Task 1: Add `get_torch_device()` helper to `_shared.py`

**Files:**
- Modify: `tools/video/_shared.py`
- Create: `tests/tools/test_mps_device.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/tools/test_mps_device.py
"""Tests for Apple Silicon MPS / device resolution helper."""

from __future__ import annotations
from unittest.mock import MagicMock, patch
import pytest


def test_get_torch_device_returns_mps_when_cuda_absent():
    """mps is used when cuda is unavailable but mps is."""
    mock_torch = MagicMock()
    mock_torch.cuda.is_available.return_value = False
    mock_torch.backends.mps.is_available.return_value = True
    with patch("tools.video._shared.torch", mock_torch):
        from tools.video import _shared
        import importlib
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
        import importlib
        importlib.reload(_shared)
        device = _shared.get_torch_device()
    assert device == "cpu"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /Users/vizionik/OpenMontage
python -m pytest tests/tools/test_mps_device.py -v
```

Expected: `ImportError: cannot import name 'get_torch_device' from 'tools.video._shared'`

- [ ] **Step 3: Add `get_torch_device()` to `tools/video/_shared.py`**

Find the function `def local_generation_status` in the file. Insert the new helper **above** it:

```python
def get_torch_device() -> str:
    """Return best available torch device: cuda > mps (Apple Silicon Metal) > cpu."""
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

- [ ] **Step 4: Run test to verify it passes**

```bash
python -m pytest tests/tools/test_mps_device.py -v
```

Expected: `2 passed`

- [ ] **Step 5: Commit**

```bash
git add tools/video/_shared.py tests/tools/test_mps_device.py
git commit -m "feat(gpu): add get_torch_device() helper — cuda > mps > cpu"
```

---

## Task 2: Patch `load_diffusers_pipeline()` to route to MPS

**Files:**
- Modify: `tools/video/_shared.py` (the `load_diffusers_pipeline` function, lines ~195–220)

Current broken code:
```python
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
pipeline = pipeline_class_obj.from_pretrained(model_id, torch_dtype=dtype)
if enable_offload:
    pipeline.enable_model_cpu_offload()
else:
    pipeline = pipeline.to("cuda")   # ← hardcoded, breaks on M5
```

- [ ] **Step 1: Write the failing test**

Add to `tests/tools/test_mps_device.py`:

```python
def test_load_diffusers_pipeline_routes_to_mps(monkeypatch):
    """load_diffusers_pipeline must call .to('mps') on Apple Silicon when offload is off."""
    import sys
    from unittest.mock import MagicMock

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
    import importlib
    importlib.reload(_shared)

    _shared.load_diffusers_pipeline("LTXPipeline", "Lightricks/LTX-Video", enable_offload=False)

    fake_pipeline_instance.to.assert_called_once_with("mps")
```

- [ ] **Step 2: Run to verify it fails**

```bash
python -m pytest tests/tools/test_mps_device.py::test_load_diffusers_pipeline_routes_to_mps -v
```

Expected: `AssertionError: Expected call .to('mps') — got .to('cuda')`

- [ ] **Step 3: Replace `load_diffusers_pipeline` body in `_shared.py`**

```python
def load_diffusers_pipeline(pipeline_class: str, model_id: str, enable_offload: bool):
    import diffusers
    import torch

    pipeline_map = {
        "WanPipeline": "WanPipeline",
        "HunyuanVideoPipeline": "HunyuanVideoPipeline",
        "LTXPipeline": "LTXPipeline",
        "CogVideoXPipeline": "CogVideoXPipeline",
    }
    pipeline_name = pipeline_map.get(pipeline_class, pipeline_class)
    pipeline_class_obj = getattr(diffusers, pipeline_name)

    device = get_torch_device()
    # bfloat16 is only reliable on CUDA; MPS and CPU must use float16
    if device == "cuda" and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    else:
        dtype = torch.float16

    pipeline = pipeline_class_obj.from_pretrained(model_id, torch_dtype=dtype)

    if enable_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline = pipeline.to(device)

    if hasattr(pipeline, "vae") and pipeline.vae is not None:
        if hasattr(pipeline.vae, "enable_tiling"):
            pipeline.vae.enable_tiling()
        if hasattr(pipeline.vae, "enable_slicing"):
            pipeline.vae.enable_slicing()
    return pipeline
```

- [ ] **Step 4: Run full test file to verify all pass**

```bash
python -m pytest tests/tools/test_mps_device.py -v
```

Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add tools/video/_shared.py tests/tools/test_mps_device.py
git commit -m "fix(gpu): route load_diffusers_pipeline to mps on Apple Silicon"
```

---

## Task 3: Patch `upscale.py` — fix half-precision and install text

**Files:**
- Modify: `tools/enhancement/upscale.py`

Problem at line ~284:
```python
half = torch.cuda.is_available()   # False on M5 → forces slower fp32
```
And `install_instructions = "pip install realesrgan  # Requires PyTorch with CUDA"` — wrong on Apple Silicon.

- [ ] **Step 1: Write the failing test**

Add to `tests/tools/test_mps_device.py`:

```python
def test_upscale_install_instructions_mentions_apple_silicon():
    """install_instructions must not tell M-series users they need CUDA."""
    from tools.enhancement.upscale import Upscale
    tool = Upscale()
    inst = tool.install_instructions
    assert "MPS" in inst or "Apple" in inst or "macOS" in inst, (
        f"install_instructions is CUDA-only, misleads Apple Silicon users: {inst!r}"
    )
```

- [ ] **Step 2: Run to verify it fails**

```bash
python -m pytest tests/tools/test_mps_device.py::test_upscale_install_instructions_mentions_apple_silicon -v
```

Expected: `AssertionError: install_instructions is CUDA-only`

- [ ] **Step 3a: Fix `install_instructions` in `upscale.py`**

```python
# Old (one-liner string):
install_instructions = "pip install realesrgan  # Requires PyTorch with CUDA"

# New:
install_instructions = (
    "pip install realesrgan torch\n"
    "Works on: CUDA (NVIDIA), MPS (Apple Silicon M-series, macOS >= 12.3), CPU fallback.\n"
    "No separate CUDA build needed on macOS — pip install torch includes MPS support."
)
```

- [ ] **Step 3b: Fix half-precision logic in `upscale.py` `execute()` method**

Locate the line:
```python
half = torch.cuda.is_available()
```

Replace with:
```python
from tools.video._shared import get_torch_device as _get_device
_device = _get_device()
half = _device == "cuda"  # fp16 only safe on CUDA; MPS/CPU use fp32 for realesrgan
```

- [ ] **Step 4: Run all tests**

```bash
python -m pytest tests/tools/test_mps_device.py -v
```

Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add tools/enhancement/upscale.py tests/tools/test_mps_device.py
git commit -m "fix(gpu): upscale — MPS-aware half-precision and correct install docs"
```

---

## Task 4: Fix `install_instructions` on `face_restore.py` and `local_install_instructions()`

**Files:**
- Modify: `tools/enhancement/face_restore.py`
- Modify: `tools/video/_shared.py` (`local_install_instructions` function)

> `wan_video.py`, `hunyuan_video.py`, `cogvideo_video.py`, and `ltx_video_local.py` all call `local_install_instructions()` — fixing that one function propagates to all four.

- [ ] **Step 1: Write failing tests**

Add to `tests/tools/test_mps_device.py`:

```python
import pytest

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
```

- [ ] **Step 2: Run to verify they fail**

```bash
python -m pytest tests/tools/test_mps_device.py::test_local_gpu_tool_mentions_apple_silicon -v
```

Expected: `2 failed` — neither tool mentions MPS or Apple.

- [ ] **Step 3: Fix `local_install_instructions()` in `_shared.py`**

Replace:
```python
def local_install_instructions() -> str:
    return (
        "Enable local video generation and install the diffusers stack:\n"
        "  set VIDEO_GEN_LOCAL_ENABLED=true\n"
        "  pip install diffusers transformers accelerate torch pillow requests\n"
        "Use a GPU with the VRAM profile listed on the selected tool."
    )
```

With:
```python
def local_install_instructions() -> str:
    return (
        "Enable local video generation and install the diffusers stack:\n"
        "  export VIDEO_GEN_LOCAL_ENABLED=true\n"
        "  pip install diffusers transformers accelerate torch pillow requests\n"
        "\n"
        "GPU support — pick what matches your hardware:\n"
        "  NVIDIA CUDA    — works out of the box with the above\n"
        "  Apple Silicon (MPS, macOS >= 12.3) — works out of the box; no extra build\n"
        "  CPU fallback   — slow but functional on any machine\n"
        "\n"
        "VRAM profile: see the selected tool's resource_profile for minimum VRAM."
    )
```

- [ ] **Step 4: Fix `face_restore.py` `install_instructions`**

```python
# Old:
install_instructions = (
    "pip install gfpgan  # Includes CodeFormer support. Requires PyTorch."
)

# New:
install_instructions = (
    "pip install gfpgan torch\n"
    "Works on: CUDA (NVIDIA), MPS (Apple Silicon M-series, macOS >= 12.3), CPU fallback.\n"
    "No CUDA build needed on macOS — pip install torch includes MPS support."
)
```

- [ ] **Step 5: Run all tests**

```bash
python -m pytest tests/tools/test_mps_device.py -v
```

Expected: all pass.

- [ ] **Step 6: Commit**

```bash
git add tools/video/_shared.py tools/enhancement/face_restore.py tests/tools/test_mps_device.py
git commit -m "docs(gpu): surface MPS support in all LOCAL_GPU tool install_instructions"
```

---

## Task 5: Verify registry surfaces MPS guidance in `setup_offers`

- [ ] **Step 1: Run the registry preflight and check setup_offers**

```bash
cd /Users/vizionik/OpenMontage
python -c "
from tools.tool_registry import registry
import json
registry.discover()
summary = registry.provider_menu_summary()
print('=== LOCAL_GPU setup_offers ===')
target_tools = {'ltx_video_local', 'wan_video', 'hunyuan_video', 'cogvideo_video', 'face_restore', 'upscale'}
for offer in summary.get('setup_offers', []):
    if offer.get('tool') in target_tools:
        print(f\"{offer['tool']}:\")
        print(f\"  {offer['install_instructions'][:150]}\")
        print()
"
```

Expected: every listed tool's `install_instructions` now mentions MPS or Apple Silicon.

- [ ] **Step 2: If any tool is missing — trace and fix**

If a tool doesn't appear in `setup_offers`, it may already show as AVAILABLE (torch installed). Run:

```bash
python -c "
from tools.tool_registry import registry
import json
registry.discover()
menu = registry.provider_menu()
for cap, data in menu.items():
    for t in data.get('unavailable', []):
        if t.get('name') in ('ltx_video_local', 'wan_video', 'hunyuan_video', 'cogvideo_video', 'face_restore', 'upscale'):
            print(t['name'], '->', t.get('install_instructions', '')[:120])
"
```

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "test(gpu): verify registry setup_offers surface Apple Silicon guidance"
```

---

## Task 6: Full regression run

- [ ] **Step 1: Run all tests**

```bash
cd /Users/vizionik/OpenMontage
python -m pytest tests/ -v --tb=short 2>&1 | tail -50
```

Expected: all previously passing tests still pass; `test_mps_device.py` suite fully green.

- [ ] **Step 2: Final preflight summary**

```bash
python -c "
from tools.tool_registry import registry
import json
registry.discover()
s = registry.provider_menu_summary()
print('Composition runtimes:', s['composition_runtimes'])
for cap in s['capabilities']:
    print(f\"  {cap['capability']}: {cap['configured']}/{cap['total']}\")
"
```

Expected: numbers match or exceed the pre-patch baseline.

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "feat(gpu): Apple Silicon MPS support complete — all LOCAL_GPU tools updated"
```

---

## Self-Review

**Spec coverage:**
- ✅ `get_torch_device()` helper — Task 1
- ✅ `load_diffusers_pipeline` device routing (ltx, wan, hunyuan, cogvideo) — Task 2
- ✅ `upscale.py` half-precision + install text — Task 3
- ✅ `face_restore.py` install text — Task 4
- ✅ `local_install_instructions()` (4 video tools in one fix) — Task 4
- ✅ Registry `setup_offers` surface check — Task 5
- ✅ Regression run — Task 6

**No placeholders:** Every step contains actual code or exact commands.

**Type consistency:** `get_torch_device()` always returns `str`; `half: bool` in upscale derives from that string via `== "cuda"`.

> **Note:** `SadTalker` and `Wav2Lip` (avatar tools) are NOT covered — they link CUDA at compile time and require a separate effort. MPS support for those is a distinct feature.
