"""Invertible real-sky linear auto-normalization and dependency-free PNG preview writer."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import struct
from typing import Sequence
import zlib

import numpy as np


@dataclass(frozen=True)
class DomainCheckResult:
    """Heuristic check indicating whether input data matches unstretched 16/32-bit linear FITS flux."""

    is_likely_stretched: bool
    is_quantized_8bit: bool
    median_to_peak_ratio: float
    dynamic_snr: float
    unique_value_count: int
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class LinearNormParams:
    """Exact affine normalization parameters mapping real linear ADU <-> model training scale."""

    background: np.ndarray
    scale: np.ndarray
    target_pedestal: float = 0.05
    sky_sigma_in: np.ndarray = field(default_factory=lambda: np.zeros(1, dtype=np.float64))
    dynamic_snr: np.ndarray = field(default_factory=lambda: np.full(1, 100.0, dtype=np.float64))


def _clipped_stats(arr: np.ndarray, *, n_iter: int = 3, sigma_clip: float = 3.0) -> tuple[float, float]:
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 0.0

    for _ in range(max(1, int(n_iter))):
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        sigma = 1.4826 * mad
        if sigma <= 0.0:
            break
        keep = np.abs(vals - med) <= float(sigma_clip) * sigma
        if not np.any(keep) or int(np.sum(keep)) == vals.size:
            break
        vals = vals[keep]

    bg = float(np.median(vals))
    sigma_final = 1.4826 * float(np.median(np.abs(vals - bg)))
    if sigma_final <= 0.0:
        sigma_final = float(np.std(vals))
    return bg, sigma_final


def estimate_sky_stats(
    channel_2d: np.ndarray,
    *,
    n_iter: int = 3,
    sigma_clip: float = 3.0,
    grid_size: int = 8,
) -> tuple[float, float]:
    """Estimate dark-sky median and ``1.4826 * MAD`` sigma, resisting extended bright cores."""
    arr = np.asarray(channel_2d, dtype=np.float64)
    if arr.ndim == 2 and grid_size > 1 and min(arr.shape) >= 128:
        h, w = arr.shape
        bh = max(16, h // int(grid_size))
        bw = max(16, w // int(grid_size))
        meds: list[float] = []
        sigs: list[float] = []
        for y in range(0, h - bh + 1, bh):
            for x in range(0, w - bw + 1, bw):
                tile = arr[y : y + bh, x : x + bw]
                if not np.any(np.isfinite(tile)):
                    continue
                m, s = _clipped_stats(tile, n_iter=n_iter, sigma_clip=sigma_clip)
                meds.append(m)
                sigs.append(s)
        if meds:
            order = np.argsort(meds)
            k = max(1, len(order) // 4)
            low_meds = [meds[i] for i in order[:k]]
            low_sigs = [sigs[i] for i in order[:k]]
            sig_med = float(np.median(low_sigs))
            if sig_med > 0.0:
                return float(np.median(low_meds)), sig_med

    return _clipped_stats(arr, n_iter=n_iter, sigma_clip=sigma_clip)


def detect_input_domain(image: np.ndarray) -> DomainCheckResult:
    """Diagnose whether an astro array looks pre-stretched, 8-bit quantized, or low-SNR."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        frame = arr
    elif arr.ndim == 3:
        frame = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0)
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    finite_mask = np.isfinite(frame)
    finite_vals = frame[finite_mask]
    if finite_vals.size == 0:
        return DomainCheckResult(
            is_likely_stretched=False,
            is_quantized_8bit=False,
            median_to_peak_ratio=0.0,
            dynamic_snr=0.0,
            unique_value_count=0,
            warnings=("Input contains no finite pixels.",),
        )

    bg, sig = estimate_sky_stats(frame)
    p01, p50, p995, p999 = np.percentile(finite_vals, [1.0, 50.0, 99.5, 99.9])
    dynamic_snr = float(max(float(p995) - bg, 0.0) / max(sig, 1e-9))
    span = max(float(p999) - float(p01), 1e-6)
    median_to_peak_ratio = float((float(p50) - float(p01)) / span)
    bg_frac = float((bg - float(p01)) / span)

    stride = max(1, finite_vals.size // 65536)
    sample = finite_vals[::stride][:65536]
    unique_count = int(np.unique(sample).size)
    is_quantized_8bit = bool(finite_vals.size >= 4096 and unique_count <= 256)
    is_likely_stretched = bool(
        (median_to_peak_ratio > 0.15)
        or (bg_frac > 0.12 and float(p999) <= 1.05 and float(p01) >= -0.05)
    )

    warn_list: list[str] = []
    if is_quantized_8bit:
        warn_list.append(
            f"Input appears 8-bit quantized ({unique_count} unique levels in sample); OpenAstroAI expects 16/32-bit linear flux."
        )
    if is_likely_stretched:
        warn_list.append(
            f"Input appears pre-stretched/non-linear (median_to_peak={median_to_peak_ratio:.3f}, bg_frac={bg_frac:.3f}); "
            "results degrade vs unstretched linear FITS."
        )
    if dynamic_snr < 12.0:
        warn_list.append(
            f"Low dynamic SNR detected ({dynamic_snr:.1f} < 12.0); applying conservative noise and sharpening guardrails."
        )

    return DomainCheckResult(
        is_likely_stretched=is_likely_stretched,
        is_quantized_8bit=is_quantized_8bit,
        median_to_peak_ratio=round(median_to_peak_ratio, 6),
        dynamic_snr=round(dynamic_snr, 3),
        unique_value_count=unique_count,
        warnings=tuple(warn_list),
    )


def normalize_linear_astro(
    image: np.ndarray,
    *,
    target_pedestal: float = 0.05,
    target_p995: float = 1.0,
    max_sky_sigma: float = 0.015,
) -> tuple[np.ndarray, LinearNormParams]:
    """Map an arbitrary-unit linear ``(H, W)`` or ``(C, H, W)`` astro array into OpenAstroAI training units."""
    arr = np.asarray(image, dtype=np.float64)
    was_2d = arr.ndim == 2
    if was_2d:
        arr_chw = arr[None, ...]
    elif arr.ndim == 3:
        arr_chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    c, h, w = arr_chw.shape
    out = np.empty((c, h, w), dtype=np.float32)
    bgs = np.empty((c,), dtype=np.float64)
    scales = np.empty((c,), dtype=np.float64)
    sigmas = np.empty((c,), dtype=np.float64)
    dyn_snrs = np.empty((c,), dtype=np.float64)

    for idx in range(c):
        ch = arr_chw[idx]
        finite = np.isfinite(ch)
        if not np.all(finite):
            fill_val = float(np.median(ch[finite])) if np.any(finite) else 0.0
            ch_clean = np.where(finite, ch, fill_val)
        else:
            ch_clean = ch

        bg, sigma = estimate_sky_stats(ch_clean)
        p995 = float(np.percentile(ch_clean - bg, 99.5))
        sc = max(p995 / float(target_p995), sigma / float(max_sky_sigma), 1e-6)

        out[idx] = ((ch_clean - bg) / sc + float(target_pedestal)).astype(np.float32)
        bgs[idx] = bg
        scales[idx] = sc
        sigmas[idx] = sigma
        dyn_snrs[idx] = max(p995, 0.0) / max(sigma, 1e-9)

    params = LinearNormParams(
        background=bgs,
        scale=scales,
        target_pedestal=float(target_pedestal),
        sky_sigma_in=sigmas,
        dynamic_snr=dyn_snrs,
    )
    return (out[0] if was_2d else out), params


def denormalize_linear_astro(image: np.ndarray, params: LinearNormParams) -> np.ndarray:
    """Exact inverse of :func:`normalize_linear_astro` restoring native linear ADU units."""
    arr = np.asarray(image, dtype=np.float64)
    was_2d = arr.ndim == 2
    if was_2d:
        arr_chw = arr[None, ...]
    elif arr.ndim == 3:
        arr_chw = arr
    else:
        raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

    if arr_chw.shape[0] != params.background.shape[0]:
        raise ValueError(
            f"Channel mismatch: image has {arr_chw.shape[0]} channels, params has {params.background.shape[0]}"
        )

    c = arr_chw.shape[0]
    out = np.empty_like(arr_chw, dtype=np.float32)
    ped = float(params.target_pedestal)
    for idx in range(c):
        out[idx] = ((arr_chw[idx] - ped) * params.scale[idx] + params.background[idx]).astype(np.float32)
    return out[0] if was_2d else out


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)


def _write_grayscale_png(path: Path, gray_u8: np.ndarray) -> Path:
    h, w = gray_u8.shape
    rows = b"".join(b"\x00" + gray_u8[y].tobytes() for y in range(h))
    ihdr = struct.pack("!IIBBBBB", w, h, 8, 0, 0, 0, 0)
    idat = zlib.compress(rows, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes)
    return path


def save_asinh_preview_png(
    path: str | Path,
    panels: Sequence[np.ndarray],
    *,
    stretch_scale: float = 0.12,
    gap: int = 8,
    zero_bg_panels: Sequence[int] = (),
) -> Path:
    """Render side-by-side 2D panels to an 8-bit grayscale PNG using shared reference Asinh stretch."""
    if not panels:
        raise ValueError("Expected at least one panel to render")

    norm_panels: list[np.ndarray] = []
    for p in panels:
        arr = np.asarray(p, dtype=np.float64)
        if arr.ndim == 3:
            arr = arr[0] if arr.shape[0] == 1 else np.mean(arr, axis=0)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D or (C, H, W) panel, got shape {arr.shape}")
        finite = np.isfinite(arr)
        if not np.all(finite):
            fill_v = float(np.median(arr[finite])) if np.any(finite) else 0.0
            arr = np.where(finite, arr, fill_v)
        norm_panels.append(arr)

    ref = norm_panels[0]
    ref_bg, ref_sigma = estimate_sky_stats(ref)
    hi_995 = float(np.percentile(ref - ref_bg, 99.5))
    hi_9995 = float(np.percentile(ref - ref_bg, 99.95))
    soft = max(float(stretch_scale) * hi_995, 2.0 * ref_sigma, 1e-6)
    ceil_val = max(hi_9995, hi_995 * 1.5, soft * 2.0)
    max_asinh = float(np.arcsinh(ceil_val / soft))

    h, w = ref.shape
    gap_px = max(0, int(gap))
    total_w = sum(p.shape[1] for p in norm_panels) + gap_px * (len(norm_panels) - 1)
    canvas = np.full((h, total_w), 24, dtype=np.uint8)

    zero_set = set(int(i) for i in zero_bg_panels)
    x_cursor = 0
    for idx, panel in enumerate(norm_panels):
        if panel.shape != (h, w):
            raise ValueError(f"All panels must have identical shape {(h, w)}, got {panel.shape} at index {idx}")
        bg_i = 0.0 if idx in zero_set else ref_bg
        shifted = np.maximum(panel - bg_i, 0.0)
        stretched = np.arcsinh(shifted / soft) / max(max_asinh, 1e-8)
        u8 = np.clip(np.round(stretched * 255.0), 0.0, 255.0).astype(np.uint8)
        canvas[:, x_cursor : x_cursor + w] = u8
        x_cursor += w + gap_px

    return _write_grayscale_png(Path(path), canvas)
