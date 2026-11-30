"""Online GPU/CPU astrophotography pair generator with CuPy -> DLPack -> PyTorch support."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch

from obscu._common import backend_name, get_array_module, resolve_dtype, to_backend, to_numpy

from .galaxies import ObsCUGalaxyBank
from .priors import sample_degradation_params


def _resolve_compute_backend(backend: str) -> str:
    """Resolve ``'auto'`` to ``'cupy'`` when a CUDA device is available, else ``'numpy'``."""
    norm = backend.lower()
    if norm in ("numpy", "cpu"):
        return "numpy"
    if norm in ("cupy", "gpu"):
        return "cupy"
    if norm != "auto":
        raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'numpy', or 'cupy'")
    try:
        import cupy as cp

        if int(cp.cuda.runtime.getDeviceCount()) > 0:
            return "cupy"
    except Exception:  # noqa: BLE001
        pass
    return "numpy"


def _xp_rng(xp: Any, seed: int) -> Any:
    if hasattr(xp.random, "default_rng"):
        return xp.random.default_rng(seed)
    return xp.random.RandomState(seed)


def _scatter_add(xp: Any, target_flat: Any, indices: Any, values: Any) -> None:
    xp.add.at(target_flat, indices, values)


def _to_torch(arr: Any, xp: Any) -> torch.Tensor:
    """Convert CuPy (zero-copy via DLPack) or NumPy array into a contiguous PyTorch Tensor."""
    if backend_name(xp) == "cupy":
        if not arr.flags.c_contiguous:
            arr = xp.ascontiguousarray(arr)
        return torch.from_dlpack(arr)
    arr_np = np.ascontiguousarray(arr)
    return torch.from_numpy(arr_np)


def measure_psf_metrics(psf_2d: Any) -> dict[str, float]:
    """Measure second-moment FWHM (px) and ellipticity ``e = sqrt(e1^2 + e2^2)`` of a 2D PSF."""
    k = np.asarray(to_numpy(psf_2d), dtype=np.float64)
    k = np.maximum(k, 0.0)
    total = float(np.sum(k))
    if total <= 0.0:
        return {"fwhm_px": 0.0, "ellipticity": 0.0, "e1": 0.0, "e2": 0.0}
    w = k / total
    ny, nx = w.shape
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    mx = float(np.sum(w * xx))
    my = float(np.sum(w * yy))
    dx = xx - mx
    dy = yy - my
    ixx = float(np.sum(w * dx * dx))
    iyy = float(np.sum(w * dy * dy))
    ixy = float(np.sum(w * dx * dy))

    denom = max(ixx + iyy, 1e-12)
    e1 = (ixx - iyy) / denom
    e2 = (2.0 * ixy) / denom
    ell = float(math.hypot(e1, e2))
    sigma_eq = math.sqrt(0.5 * denom)
    fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_eq
    return {"fwhm_px": float(fwhm), "ellipticity": ell, "e1": float(e1), "e2": float(e2)}


def measure_snr_db(clean_or_noiseless: Any, noisy: Any) -> float:
    """Measure empirical SNR in dB between noiseless signal and noisy observation."""
    ref = np.asarray(
        clean_or_noiseless.detach().cpu().numpy()
        if isinstance(clean_or_noiseless, torch.Tensor)
        else to_numpy(clean_or_noiseless),
        dtype=np.float64,
    )
    obs = np.asarray(
        noisy.detach().cpu().numpy()
        if isinstance(noisy, torch.Tensor)
        else to_numpy(noisy),
        dtype=np.float64,
    )
    sig_power = float(np.mean((ref - np.mean(ref)) ** 2))
    noise_power = float(np.mean((obs - ref) ** 2))
    return float(10.0 * np.log10(max(sig_power, 1e-24) / max(noise_power, 1e-24)))


@dataclass(frozen=True)
class AstroDegradationConfig:
    """Configuration for online astrophotography pair synthesis."""

    image_size: int = 512
    channels: int = 1
    n_stars_per_image: int = 240
    n_galaxies_per_image: int = 14
    psf_kernel_size: int = 33
    streak_taps: int = 5
    backend: str = "auto"
    dtype: str = "float32"
    seed: int = 42
    nebula_strength: float = 0.28
    dust_strength: float = 0.25
    galaxy_flux_scale: float = 0.85
    sky_pedestal: float = 0.02
    base_photon_gain: float = 1500.0


class OnlineAstroPairGenerator:
    """Vectorized GPU/CPU online generator of ``(clean, degraded)`` astrophotography pairs."""

    def __init__(self, config: AstroDegradationConfig | None = None) -> None:
        self.config = config or AstroDegradationConfig()
        cfg = self.config
        if cfg.psf_kernel_size % 2 == 0 or cfg.psf_kernel_size < 7:
            raise ValueError(f"psf_kernel_size must be odd >= 7, got {cfg.psf_kernel_size}")
        if cfg.channels not in (1, 3):
            raise ValueError(f"channels must be 1 or 3, got {cfg.channels}")

        self.resolved_backend = _resolve_compute_backend(cfg.backend)
        self.xp = get_array_module(self.resolved_backend)
        self.dt = resolve_dtype(cfg.dtype, self.xp)
        self.rng = _xp_rng(self.xp, cfg.seed)
        self._param_seed_counter = int(cfg.seed)

        xp = self.xp
        dt = self.dt
        h = w = int(cfg.image_size)
        k = int(cfg.psf_kernel_size)
        r = k // 2

        # Precompute spatial 4-corner bilinear blending weights (1, 4, 1, H, W) or (4, H, W)
        vy = xp.linspace(0.0, 1.0, h, dtype=dt)[:, None]
        vx = xp.linspace(0.0, 1.0, w, dtype=dt)[None, :]
        self._corner_weights = xp.stack(
            [
                (1.0 - vy) * (1.0 - vx),
                (1.0 - vy) * vx,
                vy * (1.0 - vx),
                vy * vx,
            ],
            axis=0,
        )  # (4, H, W)

        # Precompute 2D frequency power-law filter for procedural nebula & dust (1, H, W)
        ky = xp.fft.fftfreq(h).astype(dt)[:, None]
        kx = xp.fft.fftfreq(w).astype(dt)[None, :]
        k_rad = xp.sqrt(kx * kx + ky * ky)
        neb_filter = xp.where(k_rad > 0, (xp.maximum(k_rad, dt(1.0 / max(h, w))) ** dt(-1.65)), dt(0.0))
        neb_filter = neb_filter / xp.maximum(xp.sqrt(xp.mean(neb_filter * neb_filter)), dt(1e-6))
        self._neb_filter = neb_filter[None, :, :]  # (1, H, W)

        # Precompute PSF local grid (1, 1, 1, K, K) and 5-tap Gauss-Legendre streak offsets
        offs = xp.arange(-r, r + 1, dtype=dt)
        ky_grid, kx_grid = xp.meshgrid(offs, offs, indexing="ij")
        self._psf_ky = ky_grid[None, None, None, :, :]
        self._psf_kx = kx_grid[None, None, None, :, :]

        gl_nodes, gl_weights = np.polynomial.legendre.leggauss(cfg.streak_taps)
        self._streak_t = to_backend(0.5 * gl_nodes, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)
        self._streak_w = to_backend(0.5 * gl_weights, xp, dtype=dt).reshape(1, 1, cfg.streak_taps, 1, 1)

        # Corner unit coordinates (4,) for radial coma direction
        self._corner_xy = (
            to_backend([-1.0, 1.0, -1.0, 1.0], xp, dtype=dt),
            to_backend([-1.0, -1.0, 1.0, 1.0], xp, dtype=dt),
        )

        # Build ObsCU mock galaxy truth stamp bank on target backend
        self.galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64,
            stamp_size=17,
            seed=cfg.seed,
            backend=self.resolved_backend,
            dtype=cfg.dtype,
        )
        sg = self.galaxy_bank.stamp_size
        half_g = sg // 2
        gy, gx = xp.meshgrid(
            xp.arange(-half_g, half_g + 1, dtype=xp.int64),
            xp.arange(-half_g, half_g + 1, dtype=xp.int64),
            indexing="ij",
        )
        self._gal_dy = gy.ravel()
        self._gal_dx = gx.ravel()

    def _sample_params_xp(
        self,
        batch_size: int,
        params: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        xp = self.xp
        dt = self.dt
        if params is None:
            self._param_seed_counter += 1
            raw_np = sample_degradation_params(batch_size, seed=self._param_seed_counter, method="lhs")
        else:
            raw_np = {
                k: np.broadcast_to(np.asarray(to_numpy(v), dtype=np.float64), (batch_size,)).copy()
                for k, v in params.items()
            }
        xp_dict = {k: to_backend(v, xp, dtype=dt) for k, v in raw_np.items()}
        return xp_dict, raw_np

    def _render_stars_and_galaxies(self, batch_size: int) -> Any:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)
        n_stars = int(cfg.n_stars_per_image)
        n_gal = int(cfg.n_galaxies_per_image)

        canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

        # 1. Dense Milky-Way star field: power-law luminosity + HDR soft-knee core
        if n_stars > 0:
            sx = self.rng.uniform(2.0, float(w - 3), size=(batch_size, n_stars)).astype(dt, copy=False)
            sy = self.rng.uniform(2.0, float(h - 3), size=(batch_size, n_stars)).astype(dt, copy=False)
            u_lum = self.rng.uniform(0.015, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
            raw_flux = dt(0.08) * (u_lum ** dt(-1.25))
            # Soft-knee HDR compression preventing unphysical float explosions in bright cores
            flux = dt(18.0) * xp.tanh(raw_flux / dt(18.0))

            ix = xp.floor(sx).astype(xp.int64)
            iy = xp.floor(sy).astype(xp.int64)
            fx = sx - ix.astype(dt)
            fy = sy - iy.astype(dt)

            base_idx = batch_offsets + iy * w + ix
            _scatter_add(xp, canvas_flat, base_idx.ravel(), (flux * (1.0 - fx) * (1.0 - fy)).ravel())
            _scatter_add(xp, canvas_flat, (base_idx + 1).ravel(), (flux * fx * (1.0 - fy)).ravel())
            _scatter_add(xp, canvas_flat, (base_idx + w).ravel(), (flux * (1.0 - fx) * fy).ravel())
            _scatter_add(xp, canvas_flat, (base_idx + w + 1).ravel(), (flux * fx * fy).ravel())

        # 2. ObsCU background galaxy stamps
        if n_gal > 0:
            sg = self.galaxy_bank.stamp_size
            half_g = sg // 2
            n_bank = int(self.galaxy_bank.stamps.shape[0])

            bank_idx = self.rng.integers(0, n_bank, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
            gx = self.rng.integers(half_g, w - half_g, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
            gy = self.rng.integers(half_g, h - half_g, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
            scale = (
                self.rng.uniform(0.5, 1.8, size=(batch_size, n_gal)).astype(dt, copy=False)
                * dt(cfg.galaxy_flux_scale)
            )

            stamps = self.galaxy_bank.stamps[bank_idx].reshape(batch_size, n_gal, sg * sg)
            stamps = stamps * scale[:, :, None]
            pix_idx = (
                batch_offsets[:, :, None]
                + (gy[:, :, None] + self._gal_dy[None, None, :]) * w
                + (gx[:, :, None] + self._gal_dx[None, None, :])
            )
            _scatter_add(xp, canvas_flat, pix_idx.ravel(), stamps.ravel())

        return canvas_flat.reshape(batch_size, h, w)

    def _render_nebula_and_dust(self, batch_size: int) -> tuple[Any, Any]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)

        # Single complex IFFT yields two independent 2D fractional Brownian fields (real=nebula, imag=dust)
        re_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        im_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        spec = (re_n + 1j * im_n) * self._neb_filter
        spatial = xp.fft.ifft2(spec)

        neb_raw = spatial.real
        dust_raw = spatial.imag

        neb_std = xp.maximum(xp.std(neb_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        neb = xp.maximum(neb_raw / neb_std + dt(0.35), dt(0.0)) * dt(cfg.nebula_strength)

        dust_std = xp.maximum(xp.std(dust_raw, axis=(-2, -1), keepdims=True), dt(1e-6))
        dust_tau = xp.maximum(dust_raw / dust_std - dt(0.25), dt(0.0)) * dt(cfg.dust_strength)
        transmission = xp.exp(-dust_tau)
        return neb, transmission

    def _build_corner_psfs(self, batch_size: int, p: Mapping[str, Any]) -> Any:
        xp = self.xp
        dt = self.dt

        # p[*] has shape (B,)
        fwhm = p["fwhm_px"][:, None, None, None, None]
        ell = xp.clip(p["ellipticity"], dt(0.0), dt(0.85))[:, None, None, None, None]
        angle = p["psf_angle_rad"][:, None, None, None, None]
        coma = p["coma_strength"][:, None, None, None, None]
        g_len = p["guide_len_px"][:, None, None, None, None]
        g_ang = p["guide_angle_rad"][:, None, None, None, None]

        # Randomized optical center per image in [-0.35, 0.35]
        oc_x = self.rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
        oc_y = self.rng.uniform(-0.35, 0.35, size=(batch_size, 1)).astype(dt, copy=False)
        cx, cy = self._corner_xy
        dx_c = cx[None, :] - oc_x  # (B, 4)
        dy_c = cy[None, :] - oc_y
        r_c = xp.sqrt(dx_c * dx_c + dy_c * dy_c)[:, :, None, None, None]
        phi_coma = xp.arctan2(dy_c, dx_c)[:, :, None, None, None]

        sigma = fwhm / dt(2.354820045)
        sig_a = sigma * xp.sqrt(dt(1.0) + ell)
        sig_b = sigma * xp.sqrt(xp.maximum(dt(1.0) - ell, dt(0.08)))

        # Streak quadrature coordinates (B, 4, T, K, K)
        sx_off = g_len * self._streak_t * xp.cos(g_ang)
        sy_off = g_len * self._streak_t * xp.sin(g_ang)
        x_s = self._psf_kx - sx_off
        y_s = self._psf_ky - sy_off

        cos_a = xp.cos(angle)
        sin_a = xp.sin(angle)
        u = cos_a * x_s + sin_a * y_s
        v = -sin_a * x_s + cos_a * y_s

        core = xp.exp(-dt(0.5) * ((u / sig_a) ** 2 + (v / sig_b) ** 2))

        # Radial coma flare shifted outward along phi_coma
        coma_shift = dt(0.85) * sigma * coma * r_c
        xc = x_s - coma_shift * xp.cos(phi_coma)
        yc = y_s - coma_shift * xp.sin(phi_coma)
        sig_c = sigma * (dt(1.35) + dt(0.45) * coma * r_c)
        coma_lobe = xp.exp(-dt(0.5) * (xc * xc + yc * yc) / (sig_c * sig_c))
        coma_weight = dt(0.25) * coma * r_c

        psf_taps = core + coma_weight * coma_lobe
        psf = xp.sum(psf_taps * self._streak_w, axis=2)  # (B, 4, K, K)
        psf = psf / xp.maximum(xp.sum(psf, axis=(-2, -1), keepdims=True), dt(1e-12))
        return psf

    def _convolve_spatially_varying(self, clean: Any, corner_psfs: Any) -> Any:
        xp = self.xp
        dt = self.dt
        b, _, k, _ = corner_psfs.shape
        _, h, w = clean.shape
        r = k // 2
        h1 = r + 1

        # Zero-pad corner PSFs directly into FFT-centered layout (index 0,0 is kernel center)
        psf_buf = xp.zeros((b, 4, h, w), dtype=dt)
        psf_buf[:, :, :h1, :h1] = corner_psfs[:, :, r:, r:]
        psf_buf[:, :, :h1, -r:] = corner_psfs[:, :, r:, :r]
        psf_buf[:, :, -r:, :h1] = corner_psfs[:, :, :r, r:]
        psf_buf[:, :, -r:, -r:] = corner_psfs[:, :, :r, :r]

        weighted_clean = clean[:, None, :, :] * self._corner_weights[None, :, :, :]  # (B, 4, H, W)
        weighted_fft = xp.fft.rfft2(weighted_clean, axes=(-2, -1))  # (B, 4, H, W//2+1)
        psf_fft = xp.fft.rfft2(psf_buf, axes=(-2, -1))  # (B, 4, H, W//2+1)
        summed_fft = xp.sum(weighted_fft * psf_fft, axis=1)  # (B, H, W//2+1)
        return xp.fft.irfft2(summed_fft, s=(h, w), axes=(-2, -1))

    def _apply_sensor_noise(self, noiseless: Any, p: Mapping[str, Any]) -> Any:
        xp = self.xp
        dt = self.dt
        b, h, w = noiseless.shape

        snr_db = p["snr_db"][:, None, None]
        read_frac = p["read_noise_frac"][:, None, None]
        band_frac = p["banding_frac"][:, None, None]

        sig_rms = xp.maximum(xp.std(noiseless, axis=(-2, -1), keepdims=True), dt(1e-5))
        target_noise_std = sig_rms * (dt(10.0) ** (-snr_db / dt(20.0)))

        shot_frac = xp.sqrt(xp.maximum(dt(1.0) - read_frac * read_frac - band_frac * band_frac, dt(0.1)))
        norm_denom = xp.sqrt(shot_frac * shot_frac + read_frac * read_frac + band_frac * band_frac)
        shot_std = target_noise_std * (shot_frac / norm_denom)
        read_std = target_noise_std * (read_frac / norm_denom)
        band_std = target_noise_std * (band_frac / norm_denom)

        # Calibrated Poisson shot noise (exact Poisson for low-photon counts, CLT normal for large lambda)
        pos_sig = xp.maximum(noiseless, dt(1e-6))
        mu_sig = xp.maximum(xp.mean(pos_sig, axis=(-2, -1), keepdims=True), dt(1e-5))
        gain = mu_sig / xp.maximum(shot_std * shot_std, dt(1e-12))
        lam = pos_sig * gain
        # Fast vectorized CLT Poisson approximation when lam is large; exact Poisson when small
        use_exact = xp.mean(lam, axis=(-2, -1), keepdims=True) < dt(500.0)
        gauss_shot = xp.sqrt(lam) * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
        exact_lam = xp.minimum(lam, dt(1e4))
        exact_shot = self.rng.poisson(exact_lam).astype(dt, copy=False) - exact_lam
        shot_noise = xp.where(use_exact, exact_shot, gauss_shot) / gain

        read_noise = read_std * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
        row_banding = band_std * self.rng.standard_normal((b, h, 1)).astype(dt, copy=False)

        return noiseless + shot_noise + read_noise + row_banding

    def generate_batch(
        self,
        batch_size: int,
        *,
        params: Mapping[str, Any] | None = None,
        return_psf: bool = False,
        return_noiseless: bool = False,
    ) -> dict[str, Any]:
        """Generate a batch of ``(clean, degraded)`` PyTorch tensors on GPU (via DLPack) or CPU."""
        xp = self.xp
        dt = self.dt
        cfg = self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)

        point_sources = self._render_stars_and_galaxies(batch_size)
        nebula, transmission = self._render_nebula_and_dust(batch_size)
        clean_2d = (point_sources + nebula) * transmission + dt(cfg.sky_pedestal)

        corner_psfs = self._build_corner_psfs(batch_size, p_xp)
        noiseless_2d = self._convolve_spatially_varying(clean_2d, corner_psfs)
        degraded_2d = self._apply_sensor_noise(noiseless_2d, p_xp)

        if cfg.channels == 1:
            clean_out = clean_2d[:, None, :, :]
            degraded_out = degraded_2d[:, None, :, :]
            noiseless_out = noiseless_2d[:, None, :, :]
        else:
            clean_out = xp.repeat(clean_2d[:, None, :, :], cfg.channels, axis=1)
            degraded_out = xp.repeat(degraded_2d[:, None, :, :], cfg.channels, axis=1)
            noiseless_out = xp.repeat(noiseless_2d[:, None, :, :], cfg.channels, axis=1)

        result: dict[str, Any] = {
            "clean": _to_torch(clean_out, xp),
            "degraded": _to_torch(degraded_out, xp),
            "params": p_np,
        }
        if return_psf:
            result["psf_kernels"] = corner_psfs
        if return_noiseless:
            result["degraded_noiseless"] = _to_torch(noiseless_out, xp)
        return result
