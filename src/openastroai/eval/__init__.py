"""Scientific fidelity evaluation & traditional baselines."""

from .baselines import multiscale_tgv_denoise
from .deconv import (
    evaluate_corner_coma_stress_test,
    evaluate_deconv_low_snr_stress_test,
    evaluate_deconv_suite,
    measure_object_shape,
)
from .photometry import (
    compute_psnr_db,
    evaluate_denoise_suite,
    generate_photometry_benchmark_batch,
    measure_aperture_fluxes,
)
from .report import generate_scientific_report
from .starsep import (
    benchmark_60mp_seamless_tiling,
    evaluate_starsep_dense_halo_stress_test,
    evaluate_starsep_suite,
)

__all__ = [
    "benchmark_60mp_seamless_tiling",
    "compute_psnr_db",
    "evaluate_corner_coma_stress_test",
    "evaluate_deconv_low_snr_stress_test",
    "evaluate_deconv_suite",
    "evaluate_denoise_suite",
    "evaluate_starsep_dense_halo_stress_test",
    "evaluate_starsep_suite",
    "generate_photometry_benchmark_batch",
    "generate_scientific_report",
    "measure_aperture_fluxes",
    "measure_object_shape",
    "multiscale_tgv_denoise",
]
