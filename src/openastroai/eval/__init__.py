"""Scientific fidelity evaluation & traditional baselines."""

from .baselines import multiscale_tgv_denoise
from .photometry import (
    compute_psnr_db,
    evaluate_denoise_suite,
    generate_photometry_benchmark_batch,
    measure_aperture_fluxes,
)

__all__ = [
    "compute_psnr_db",
    "evaluate_denoise_suite",
    "generate_photometry_benchmark_batch",
    "measure_aperture_fluxes",
    "multiscale_tgv_denoise",
]
