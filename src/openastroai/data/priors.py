"""Latin-Hypercube degradation priors built on ``obscu.sbi``."""

from __future__ import annotations

import math
from typing import Any

from obscu.sbi import ParameterPrior, sample_prior


def default_degradation_priors() -> tuple[ParameterPrior, ...]:
    """Return physical degradation priors covering FWHM, ellipticity, coma, guiding, and SNR."""
    return (
        ParameterPrior("fwhm_px", 1.5, 7.5, "uniform"),
        ParameterPrior("ellipticity", 0.0, 0.75, "uniform"),
        ParameterPrior("psf_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("coma_strength", 0.0, 0.45, "uniform"),
        ParameterPrior("guide_len_px", 0.0, 3.5, "uniform"),
        ParameterPrior("guide_angle_rad", 0.0, math.pi, "uniform"),
        ParameterPrior("snr_db", 3.0, 40.0, "uniform"),
        ParameterPrior("read_noise_frac", 0.05, 0.50, "uniform"),
        ParameterPrior("banding_frac", 0.0, 0.25, "uniform"),
    )


def sample_degradation_params(
    n_samples: int,
    *,
    seed: int = 0,
    method: str = "lhs",
    priors: tuple[ParameterPrior, ...] | None = None,
) -> dict[str, Any]:
    """Sample optical and sensor degradation parameters via ``obscu.sbi.sample_prior``."""
    active_priors = default_degradation_priors() if priors is None else priors
    theta = sample_prior(active_priors, n_samples, seed=seed, method=method)
    return {prior.name: theta[:, idx] for idx, prior in enumerate(active_priors)}
