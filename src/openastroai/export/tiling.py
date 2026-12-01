"""Seamless Hann-window overlap-tile inference for large-megapixel images."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np


def _make_blend_window(tile_size: int, overlap: int) -> np.ndarray:
    """Create a 2D raised-cosine taper window summing smoothly across overlapping tiles."""
    if overlap <= 0:
        return np.ones((tile_size, tile_size), dtype=np.float32)
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(1, overlap + 1, dtype=np.float32) / (overlap + 1)))
    win1d = np.ones(tile_size, dtype=np.float32)
    win1d[:overlap] = ramp
    win1d[-overlap:] = ramp[::-1]
    return np.outer(win1d, win1d).astype(np.float32)


class TiledDenoiser:
    """Run any fixed-size ``(1, C, T, T)`` tile denoiser seamlessly over arbitrary ``(1, C, H, W)`` arrays."""

    def __init__(
        self,
        tile_fn: Callable[[np.ndarray], np.ndarray],
        *,
        tile_size: int = 512,
        overlap: int = 32,
    ) -> None:
        if overlap < 0 or overlap >= tile_size // 2:
            raise ValueError(f"overlap ({overlap}) must be in [0, tile_size // 2)")
        self.tile_fn = tile_fn
        self.tile_size = int(tile_size)
        self.overlap = int(overlap)
        self._window = _make_blend_window(self.tile_size, self.overlap)[None, None, :, :]

    def _tile_starts(self, length: int) -> list[int]:
        ts = self.tile_size
        stride = ts - self.overlap
        if length <= ts:
            return [0]
        starts = list(range(0, length - ts, stride))
        if not starts or starts[-1] != length - ts:
            starts.append(length - ts)
        return starts

    def run(self, image: np.ndarray) -> np.ndarray:
        """Process a ``(1, C, H, W)`` or ``(C, H, W)`` float32 NumPy array via overlap blending."""
        squeeze_batch = image.ndim == 3
        arr = image[None, ...] if squeeze_batch else image
        if arr.ndim != 4 or arr.shape[0] != 1:
            raise ValueError(f"Expected (C, H, W) or (1, C, H, W), got shape {arr.shape}")

        _, c, h, w = arr.shape
        ts = self.tile_size
        pad_h = max(0, ts - h)
        pad_w = max(0, ts - w)
        if pad_h > 0 or pad_w > 0:
            work = np.pad(arr, ((0, 0), (0, 0), (0, pad_h), (0, pad_w)), mode="reflect")
        else:
            work = arr
        _, _, wh, ww = work.shape

        acc = np.zeros((1, c, wh, ww), dtype=np.float32)
        wsum = np.zeros((1, 1, wh, ww), dtype=np.float32)

        ys = self._tile_starts(wh)
        xs = self._tile_starts(ww)
        win = self._window

        for y0 in ys:
            for x0 in xs:
                tile = np.ascontiguousarray(work[:, :, y0 : y0 + ts, x0 : x0 + ts], dtype=np.float32)
                out_tile = np.asarray(self.tile_fn(tile), dtype=np.float32)
                acc[:, :, y0 : y0 + ts, x0 : x0 + ts] += out_tile * win
                wsum[:, :, y0 : y0 + ts, x0 : x0 + ts] += win

        out = acc / np.maximum(wsum, 1e-8)
        out = out[:, :, :h, :w]
        return out[0] if squeeze_batch else out
