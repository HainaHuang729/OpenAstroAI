"""Online GPU/CPU astrophotography pair generator with CuPy -> DLPack -> PyTorch support."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np
import torch

from obscu._common import backend_name, get_array_module, resolve_dtype, to_backend, to_numpy

from openastroai.optics import WaveOpticsPSFConfig, WaveOpticsPSFGenerator, apply_bright_star_halos

from .clean_sources import ScientificPatchBank
from .galaxies import ObsCUGalaxyBank
from .priors import sample_degradation_params, sample_optics_params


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

    # Half-maximum contour equivalent diameter & Half-Flux Diameter (HFD)
    peak = float(np.max(w))
    hm_area = float(np.sum(w >= 0.5 * peak)) if peak > 0.0 else 0.0
    fwhm_hm = 2.0 * math.sqrt(hm_area / math.pi)
    rr = np.sqrt(dx * dx + dy * dy).ravel()
    order = np.argsort(rr)
    cdf = np.cumsum(w.ravel()[order])
    hfr_idx = int(np.searchsorted(cdf, 0.5))
    hfd = 2.0 * float(rr[order[min(hfr_idx, len(rr) - 1)]])
    return {
        "fwhm_px": float(fwhm),
        "fwhm_hm_px": float(fwhm_hm),
        "hfd_px": float(hfd),
        "ellipticity": ell,
        "e1": float(e1),
        "e2": float(e2),
    }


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
    psf_mode: str = "wave_optics"
    pupil_grid_size: int = 64
    pupil_oversampling: float = 1.6
    n_wavelengths: int = 3
    enable_halos: bool = False
    enable_correlated_noise: bool = True
    clean_patch_dir: str | None = None
    clean_patch_mix_prob: float = 0.5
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

    def __init__(
        self,
        config: AstroDegradationConfig | None = None,
        *,
        patch_bank: ScientificPatchBank | None = None,
    ) -> None:
        self.config = config or AstroDegradationConfig()
        cfg = self.config
        if cfg.psf_kernel_size % 2 == 0 or cfg.psf_kernel_size < 7:
            raise ValueError(f"psf_kernel_size must be odd >= 7, got {cfg.psf_kernel_size}")
        if cfg.channels not in (1, 3):
            raise ValueError(f"channels must be 1 or 3, got {cfg.channels}")
        if cfg.psf_mode not in ("wave_optics", "analytic"):
            raise ValueError(f"psf_mode must be 'wave_optics' or 'analytic', got {cfg.psf_mode!r}")

        self.resolved_backend = _resolve_compute_backend(cfg.backend)
        self.xp = get_array_module(self.resolved_backend)
        self.dt = resolve_dtype(cfg.dtype, self.xp)
        self.c_dt = self.xp.complex64 if self.dt == self.xp.float32 else self.xp.complex128
        self.rng = _xp_rng(self.xp, cfg.seed)
        self._param_seed_counter = int(cfg.seed)
        self._psf_buf_cache: dict[int, Any] = {}
        self._canvas_cache: dict[int, Any] = {}
        self._gal_canvas_cache: dict[int, Any] = {}

        self.wave_optics = (
            WaveOpticsPSFGenerator(
                WaveOpticsPSFConfig(
                    grid_size=cfg.pupil_grid_size,
                    kernel_size=cfg.psf_kernel_size,
                    oversampling=cfg.pupil_oversampling,
                    n_wavelengths=cfg.n_wavelengths,
                    backend=self.resolved_backend,
                    dtype=cfg.dtype,
                )
            )
            if cfg.psf_mode == "wave_optics"
            else None
        )
        if patch_bank is not None:
            self.patch_bank: ScientificPatchBank | None = patch_bank
        elif cfg.clean_patch_dir is not None:
            self.patch_bank = ScientificPatchBank.from_directory(cfg.clean_patch_dir)
        else:
            self.patch_bank = None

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

        sep_stamp = min(49, max(17, (int(cfg.image_size) - 12) | 1))
        self.starsep_galaxy_bank = ObsCUGalaxyBank.build(
            n_bank=64,
            stamp_size=sep_stamp,
            seed=cfg.seed + 100,
            backend=self.resolved_backend,
            dtype=cfg.dtype,
            resolved_mode=True,
        )
        half_sep = sep_stamp // 2
        gy_sep, gx_sep = xp.meshgrid(
            xp.arange(-half_sep, half_sep + 1, dtype=xp.int64),
            xp.arange(-half_sep, half_sep + 1, dtype=xp.int64),
            indexing="ij",
        )
        self._sep_gal_dy = gy_sep.ravel()
        self._sep_gal_dx = gx_sep.ravel()

    def _sample_params_xp(
        self,
        batch_size: int,
        params: Mapping[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        xp = self.xp
        dt = self.dt
        if params is None:
            self._param_seed_counter += 1
            if self.config.psf_mode == "wave_optics":
                raw_np = sample_optics_params(batch_size, seed=self._param_seed_counter, method="lhs")
            else:
                raw_np = sample_degradation_params(batch_size, seed=self._param_seed_counter, method="lhs")
        else:
            raw_np = {
                k: np.broadcast_to(np.asarray(to_numpy(v), dtype=np.float64), (batch_size,)).copy()
                for k, v in params.items()
            }
        xp_dict = {k: to_backend(v, xp, dtype=dt) for k, v in raw_np.items()}
        return xp_dict, raw_np

    def _render_stars_layer(
        self,
        batch_size: int,
        n_stars: int,
        *,
        canvas_cache: dict[int, Any] | None = None,
        raw_base: float = 0.08,
        soft_knee: float = 18.0,
    ) -> tuple[Any, np.ndarray, np.ndarray]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)
        cache = self._canvas_cache if canvas_cache is None else canvas_cache

        canvas_flat = cache.get(batch_size)
        if canvas_flat is None:
            canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
            cache[batch_size] = canvas_flat
        else:
            canvas_flat.fill(dt(0.0))
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

        if n_stars <= 0:
            return (
                canvas_flat.reshape(batch_size, h, w),
                np.empty((batch_size, 0, 2), dtype=np.float64),
                np.empty((batch_size, 0), dtype=np.float64),
            )

        sx = self.rng.uniform(4.0, float(w - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        sy = self.rng.uniform(4.0, float(h - 5), size=(batch_size, n_stars)).astype(dt, copy=False)
        u_lum = self.rng.uniform(0.015, 1.0, size=(batch_size, n_stars)).astype(dt, copy=False)
        raw_flux = dt(raw_base) * (u_lum ** dt(-1.25))
        flux = dt(soft_knee) * xp.tanh(raw_flux / dt(soft_knee))

        ix = xp.floor(sx).astype(xp.int64)
        iy = xp.floor(sy).astype(xp.int64)
        fx = sx - ix.astype(dt)
        fy = sy - iy.astype(dt)

        base_idx = batch_offsets + iy * w + ix
        _scatter_add(xp, canvas_flat, base_idx.ravel(), (flux * (1.0 - fx) * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + 1).ravel(), (flux * fx * (1.0 - fy)).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w).ravel(), (flux * (1.0 - fx) * fy).ravel())
        _scatter_add(xp, canvas_flat, (base_idx + w + 1).ravel(), (flux * fx * fy).ravel())

        coords_np = np.stack([to_numpy(sy), to_numpy(sx)], axis=-1).astype(np.float64)
        flux_np = np.asarray(to_numpy(flux), dtype=np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np, flux_np

    def _render_galaxies_layer(
        self,
        batch_size: int,
        n_gal: int,
        *,
        canvas_cache: dict[int, Any] | None = None,
        bank: ObsCUGalaxyBank | None = None,
        gal_dy: Any | None = None,
        gal_dx: Any | None = None,
    ) -> tuple[Any, np.ndarray]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        cache = self._gal_canvas_cache if canvas_cache is None else canvas_cache
        h = w = int(cfg.image_size)
        gal_bank = self.galaxy_bank if bank is None else bank
        dy = self._gal_dy if gal_dy is None else gal_dy
        dx = self._gal_dx if gal_dx is None else gal_dx

        canvas_flat = cache.get(batch_size)
        if canvas_flat is None:
            canvas_flat = xp.zeros((batch_size * h * w,), dtype=dt)
            cache[batch_size] = canvas_flat
        else:
            canvas_flat.fill(dt(0.0))
        batch_offsets = (xp.arange(batch_size, dtype=xp.int64) * (h * w))[:, None]

        if n_gal <= 0:
            return canvas_flat.reshape(batch_size, h, w), np.empty((batch_size, 0, 2), dtype=np.float64)

        sg = gal_bank.stamp_size
        half_g = sg // 2
        n_bank = int(gal_bank.stamps.shape[0])

        bank_idx = self.rng.integers(0, n_bank, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gx = self.rng.integers(half_g + 4, w - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        gy = self.rng.integers(half_g + 4, h - half_g - 4, size=(batch_size, n_gal)).astype(xp.int64, copy=False)
        scale = (
            self.rng.uniform(0.5, 1.8, size=(batch_size, n_gal)).astype(dt, copy=False)
            * dt(cfg.galaxy_flux_scale)
        )

        stamps = gal_bank.stamps[bank_idx].reshape(batch_size, n_gal, sg * sg)
        stamps = stamps * scale[:, :, None]
        pix_idx = (
            batch_offsets[:, :, None]
            + (gy[:, :, None] + dy[None, None, :]) * w
            + (gx[:, :, None] + dx[None, None, :])
        )
        _scatter_add(xp, canvas_flat, pix_idx.ravel(), stamps.ravel())
        coords_np = np.stack([to_numpy(gy), to_numpy(gx)], axis=-1).astype(np.float64)
        return canvas_flat.reshape(batch_size, h, w), coords_np

    def _render_stars_and_galaxies(self, batch_size: int) -> Any:
        cfg = self.config
        stars_2d, _, _ = self._render_stars_layer(batch_size, int(cfg.n_stars_per_image))
        gal_2d, _ = self._render_galaxies_layer(batch_size, int(cfg.n_galaxies_per_image))
        return stars_2d + gal_2d

    def _render_nebula_and_dust(self, batch_size: int) -> tuple[Any, Any]:
        xp = self.xp
        dt = self.dt
        cfg = self.config
        h = w = int(cfg.image_size)

        # Single complex IFFT yields two independent 2D fractional Brownian fields (real=nebula, imag=dust)
        re_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        im_n = self.rng.standard_normal((batch_size, h, w)).astype(dt, copy=False)
        spec = xp.empty((batch_size, h, w), dtype=self.c_dt)
        spec.real = re_n * self._neb_filter
        spec.imag = im_n * self._neb_filter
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
        psf_buf = self._psf_buf_cache.get(b)
        if psf_buf is None:
            psf_buf = xp.zeros((b, 4, h, w), dtype=dt)
            self._psf_buf_cache[b] = psf_buf
        else:
            psf_buf.fill(dt(0.0))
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
        # Fast vectorized CLT Poisson approximation when lam is large; exact Poisson only if needed
        use_exact = xp.mean(lam, axis=(-2, -1), keepdims=True) < dt(500.0)
        if bool(xp.any(use_exact)):
            gauss_shot = xp.sqrt(lam) * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
            exact_lam = xp.minimum(lam, dt(1e4))
            exact_shot = self.rng.poisson(exact_lam).astype(dt, copy=False) - exact_lam
            shot_noise = xp.where(use_exact, exact_shot, gauss_shot) / gain
        else:
            shot_noise = (xp.sqrt(lam) * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)) / gain

        read_noise = read_std * self.rng.standard_normal((b, h, w)).astype(dt, copy=False)
        if self.config.enable_correlated_noise and "corr_noise_strength" in p:
            corr_w = xp.clip(p["corr_noise_strength"], dt(0.0), dt(0.95))[:, None, None]
            # Separable 3-tap drizzle/interpolation correlation kernel along Y and X
            rn_y = dt(0.25) * xp.roll(read_noise, -1, axis=-2) + dt(0.5) * read_noise + dt(0.25) * xp.roll(read_noise, 1, axis=-2)
            rn_corr = dt(0.25) * xp.roll(rn_y, -1, axis=-1) + dt(0.5) * rn_y + dt(0.25) * xp.roll(rn_y, 1, axis=-1)
            rn_mix = (dt(1.0) - corr_w) * read_noise + corr_w * rn_corr
            rn_std_now = xp.maximum(xp.std(rn_mix, axis=(-2, -1), keepdims=True), dt(1e-12))
            read_noise = rn_mix * (read_std / rn_std_now)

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
        if cfg.enable_halos and "halo_strength" in p_xp:
            point_sources = apply_bright_star_halos(
                point_sources,
                p_xp["halo_strength"],
                p_xp.get("halo_radius_px", dt(16.0)),
                xp=xp,
                dtype=cfg.dtype,
            )

        nebula, transmission = self._render_nebula_and_dust(batch_size)
        if self.patch_bank is not None:
            self._param_seed_counter += 1
            patches = self.patch_bank.sample_batch(
                batch_size,
                cfg.image_size,
                seed=self._param_seed_counter,
                xp=xp,
                dtype=cfg.dtype,
            )
            use_patch = (
                self.rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < dt(cfg.clean_patch_mix_prob)
            )
            bg_struct = xp.where(use_patch, patches * dt(cfg.nebula_strength * 1.6), nebula)
        else:
            bg_struct = nebula

        clean_2d = (point_sources + bg_struct) * transmission + dt(cfg.sky_pedestal)

        if self.wave_optics is not None:
            corner_psfs = self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
        else:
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

    def generate_starsep_batch(
        self,
        batch_size: int,
        *,
        params: Mapping[str, Any] | None = None,
        snr_range: tuple[float, float] = (12.0, 40.0),
        n_stars_override: int | None = None,
        n_galaxies_override: int | None = None,
    ) -> dict[str, Any]:
        """Generate reversible ``(input, starless, stars)`` pairs with ``ObsCU`` galaxy cores."""
        xp = self.xp
        dt = self.dt
        cfg = self.config

        p_xp, p_np = self._sample_params_xp(batch_size, params)
        if params is None:
            snr_lo, snr_hi = float(snr_range[0]), float(snr_range[1])
            u_snr = (p_np["snr_db"] - 3.0) / 37.0
            snr_mapped = snr_lo + np.clip(u_snr, 0.0, 1.0) * (snr_hi - snr_lo)
            p_np["snr_db"] = snr_mapped
            p_xp["snr_db"] = to_backend(snr_mapped, xp, dtype=dt)
            if "seeing_fwhm_px" in p_np:
                seeing_mapped = np.clip(1.2 + (p_np["seeing_fwhm_px"] - 1.2) * (1.8 / 5.0), 1.2, 3.0)
                p_np["seeing_fwhm_px"] = seeing_mapped
                p_xp["seeing_fwhm_px"] = to_backend(seeing_mapped, xp, dtype=dt)
            for key in (
                "defocus_waves",
                "field_curvature_waves",
                "tilt_x_waves",
                "tilt_y_waves",
                "astig_field_waves",
                "coma_field_waves",
                "trefoil_waves",
                "spherical_waves",
                "chrom_defocus_waves",
            ):
                if key in p_np:
                    p_np[key] = p_np[key] * 0.40
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)
            for key in ("guide_drift_px", "guide_pe_amp_px", "guide_jitter_px", "adc_shift_px"):
                if key in p_np:
                    p_np[key] = p_np[key] * 0.30
                    p_xp[key] = to_backend(p_np[key], xp, dtype=dt)

        n_stars = int(cfg.n_stars_per_image if n_stars_override is None else n_stars_override)
        n_gal = int(cfg.n_galaxies_per_image if n_galaxies_override is None else n_galaxies_override)

        stars_clean, star_coords, star_fluxes = self._render_stars_layer(
            batch_size, n_stars, raw_base=0.45, soft_knee=28.0
        )
        if cfg.enable_halos and "halo_strength" in p_xp:
            stars_clean = apply_bright_star_halos(
                stars_clean,
                p_xp["halo_strength"],
                p_xp.get("halo_radius_px", dt(16.0)),
                xp=xp,
                dtype=cfg.dtype,
            )

        gal_clean, gal_coords = self._render_galaxies_layer(
            batch_size,
            n_gal,
            bank=self.starsep_galaxy_bank,
            gal_dy=self._sep_gal_dy,
            gal_dx=self._sep_gal_dx,
        )
        nebula, transmission = self._render_nebula_and_dust(batch_size)
        if self.patch_bank is not None:
            self._param_seed_counter += 1
            patches = self.patch_bank.sample_batch(
                batch_size,
                cfg.image_size,
                seed=self._param_seed_counter,
                xp=xp,
                dtype=cfg.dtype,
            )
            use_patch = (
                self.rng.uniform(0.0, 1.0, size=(batch_size, 1, 1)) < dt(cfg.clean_patch_mix_prob)
            )
            bg_struct = xp.where(use_patch, patches * dt(cfg.nebula_strength * 1.6), nebula)
        else:
            bg_struct = nebula

        if self.wave_optics is not None:
            corner_psfs = self.wave_optics.generate_corner_psfs(batch_size, p_xp, self.rng)
        else:
            corner_psfs = self._build_corner_psfs(batch_size, p_xp)

        stars_conv = self._convolve_spatially_varying(stars_clean * transmission, corner_psfs)
        galaxies_conv = self._convolve_spatially_varying(gal_clean * transmission, corner_psfs)
        neb_conv = self._convolve_spatially_varying(bg_struct * transmission + dt(cfg.sky_pedestal), corner_psfs)

        starless_conv = galaxies_conv + neb_conv
        total_conv = stars_conv + starless_conv
        total_noisy = self._apply_sensor_noise(total_conv, p_xp)
        target_stars = stars_conv
        target_starless = total_noisy - target_stars

        sig_rms = xp.maximum(xp.std(total_conv, axis=(-2, -1), keepdims=True), dt(1e-5))
        noise_est = sig_rms * (dt(10.0) ** (-p_xp["snr_db"][:, None, None] / dt(20.0)))
        gt_star_mask = (stars_conv > xp.maximum(dt(0.002), dt(1.0) * noise_est)).astype(dt)
        gt_galaxy_core_mask = (galaxies_conv > dt(0.004)).astype(dt)

        def _expand_c(arr: Any) -> torch.Tensor:
            out = arr[:, None, :, :] if cfg.channels == 1 else xp.repeat(arr[:, None, :, :], cfg.channels, axis=1)
            return _to_torch(out, xp)

        return {
            "input": _expand_c(total_noisy),
            "target_starless": _expand_c(target_starless),
            "target_stars": _expand_c(target_stars),
            "starless_noiseless": _expand_c(starless_conv),
            "galaxies_noiseless": _expand_c(galaxies_conv),
            "gt_star_mask": _to_torch(gt_star_mask[:, None, :, :], xp),
            "gt_galaxy_core_mask": _to_torch(gt_galaxy_core_mask[:, None, :, :], xp),
            "star_coords": star_coords,
            "star_fluxes": star_fluxes,
            "galaxy_coords": gal_coords,
            "params": p_np,
        }
