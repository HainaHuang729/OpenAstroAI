"""Bright-star internal filter reflection halos (pure NumPy/CuPy)."""

from __future__ import annotations

from typing import Any

from obscu._common import resolve_dtype, to_backend


def apply_bright_star_halos(
    point_sources: Any,
    halo_strength: Any,
    halo_radius_px: Any,
    *,
    flux_threshold: float = 2.5,
    xp: Any,
    dtype: str = "float32",
) -> Any:
    """Add soft annular filter reflection halos around bright saturated/high-flux stars.

    Faint stars and galaxies below ``flux_threshold`` remain completely unperturbed.
    """
    dt = resolve_dtype(dtype, xp)
    strength = to_backend(halo_strength, xp, dtype=dt)
    if strength.ndim == 0:
        strength = strength[None]
    if float(xp.max(strength)) <= 0.0:
        return point_sources

    bright = xp.maximum(point_sources - dt(flux_threshold), dt(0.0))

    b, h, w = point_sources.shape
    radius = to_backend(halo_radius_px, xp, dtype=dt)
    if radius.ndim == 0:
        radius = xp.full((b,), radius, dtype=dt)

    # Compute unshifted radial distance grid for centered halo kernel
    ky = xp.fft.fftfreq(h).astype(dt) * dt(h)
    kx = xp.fft.fftfreq(w).astype(dt) * dt(w)
    yy, xx = xp.meshgrid(ky, kx, indexing="ij")
    rr = xp.sqrt(xx * xx + yy * yy)[None, :, :]  # (1, H, W)

    r0 = xp.maximum(radius[:, None, None], dt(3.0))
    # Soft disc + brighter outer reflection ring characteristic of narrowband/OIII filters
    soft_disc = xp.exp(-dt(0.5) * (rr / (dt(0.65) * r0)) ** 4)
    outer_ring = dt(0.6) * xp.exp(-dt(0.5) * ((rr - r0) / xp.maximum(dt(0.18) * r0, dt(1.2))) ** 2)
    kernel = soft_disc + outer_ring
    kernel = kernel / xp.maximum(xp.sum(kernel, axis=(-2, -1), keepdims=True), dt(1e-12))

    halo = xp.fft.irfft2(
        xp.fft.rfft2(bright, axes=(-2, -1)) * xp.fft.rfft2(kernel, axes=(-2, -1)),
        s=(h, w),
        axes=(-2, -1),
    )
    return point_sources + strength[:, None, None] * xp.maximum(halo, dt(0.0))
