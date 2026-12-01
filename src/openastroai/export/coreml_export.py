"""CoreML FP16 export & Apple Silicon 42MP inference benchmark."""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from openastroai.models import AstroDenoiseNAFNet

from .tiling import TiledDenoiser


class _CoreMLDenoiseWrapper(nn.Module):
    def __init__(self, model: AstroDenoiseNAFNet) -> None:
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.model.forward_tensor(image, cond)


def export_denoise_coreml(
    model: AstroDenoiseNAFNet,
    output_path: str | Path,
    *,
    tile_size: int = 512,
    channels: int = 1,
    fp16: bool = True,
    compute_units: str = "ALL",
) -> Path:
    """Trace and convert ``AstroDenoiseNAFNet`` to CoreML ``.mlpackage``."""
    import coremltools as ct

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    model_cpu = model.eval().cpu().float()
    wrapper = _CoreMLDenoiseWrapper(model_cpu).eval()
    ex_img = torch.randn(1, channels, tile_size, tile_size, dtype=torch.float32)
    ex_cond = torch.tensor([[1.0, 0.5]], dtype=torch.float32)
    traced = torch.jit.trace(wrapper, (ex_img, ex_cond))

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
    precision = ct.precision.FLOAT16 if fp16 else ct.precision.FLOAT32

    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="image", shape=(1, channels, tile_size, tile_size), dtype=np.float32),
            ct.TensorType(name="cond", shape=(1, 2), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="denoised", dtype=np.float32)],
        compute_precision=precision,
        compute_units=cu,
        minimum_deployment_target=ct.target.macOS14,
    )
    mlmodel.save(str(out_path))
    return out_path


def benchmark_coreml_42mp(
    mlpackage_path: str | Path,
    *,
    width: int = 7952,
    height: int = 5304,
    tile_size: int = 512,
    overlap: int = 32,
    channels: int = 1,
    denoise_strength: float = 1.0,
    detail_preserve: float = 0.5,
    compute_units: str = "ALL",
) -> dict[str, Any]:
    """Benchmark CoreML FP16 tiled inference over a 42MP (7952x5304) image on Apple Silicon."""
    import coremltools as ct

    cu_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    mlmodel = ct.models.MLModel(str(mlpackage_path), compute_units=cu_map[compute_units.upper()])

    cond = np.array([[denoise_strength, detail_preserve]], dtype=np.float32)
    dummy_tile = np.random.default_rng(0).uniform(0.01, 1.0, size=(1, channels, tile_size, tile_size)).astype(np.float32)
    # Warmup Neural Engine / GPU Metal shaders
    for _ in range(3):
        _ = mlmodel.predict({"image": dummy_tile, "cond": cond})

    def _run_tile(tile: np.ndarray) -> np.ndarray:
        out = mlmodel.predict({"image": tile, "cond": cond})
        return out["denoised"]

    tiled = TiledDenoiser(_run_tile, tile_size=tile_size, overlap=overlap)
    n_tiles = len(tiled._tile_starts(height)) * len(tiled._tile_starts(width))

    # Measure pure CoreML tile-execution loop & full tiled blend
    image = np.random.default_rng(1).uniform(0.01, 1.0, size=(1, channels, height, width)).astype(np.float32)

    t0 = time.perf_counter()
    for _ in range(n_tiles):
        _ = mlmodel.predict({"image": dummy_tile, "cond": cond})
    raw_predict_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    out_img = tiled.run(image)
    end_to_end_sec = time.perf_counter() - t1

    return {
        "mlpackage": str(mlpackage_path),
        "compute_units": compute_units,
        "resolution": f"{width}x{height}",
        "megapixels": round((width * height) / 1e6, 2),
        "tile_size": tile_size,
        "overlap": overlap,
        "n_tiles": n_tiles,
        "raw_coreml_sec": round(raw_predict_sec, 4),
        "end_to_end_tiled_sec": round(end_to_end_sec, 4),
        "output_shape": list(out_img.shape),
    }
