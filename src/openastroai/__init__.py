"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator, ScientificPatchBank
from .eval import (
    benchmark_60mp_seamless_tiling,
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    evaluate_denoise_suite,
    evaluate_starsep_suite,
    measure_object_shape,
    multiscale_tgv_denoise,
)
from .export import TiledDenoiser, TiledStarSeparator
from .losses import (
    DeconvCompositeLoss,
    DenoiseCompositeLoss,
    StarSepCompositeLoss,
    WaveletScattering2D,
    WaveletScattering2DLoss,
)
from .models import (
    AstroDeconvConfig,
    AstroDeconvNAFNet,
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from .optics import WaveOpticsPSFConfig, WaveOpticsPSFGenerator

__version__ = "0.3.0-dev"

__all__ = [
    "__version__",
    "AstroDeconvConfig",
    "AstroDeconvNAFNet",
    "AstroDenoiseConfig",
    "AstroDenoiseNAFNet",
    "AstroStarSepConfig",
    "AstroStarSepNet",
    "DeconvCompositeLoss",
    "DenoiseCompositeLoss",
    "StarSepCompositeLoss",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
    "WaveOpticsPSFConfig",
    "WaveOpticsPSFGenerator",
    "AstroDegradationConfig",
    "OnlineAstroPairGenerator",
    "ScientificPatchBank",
    "TiledDenoiser",
    "TiledStarSeparator",
    "benchmark_60mp_seamless_tiling",
    "evaluate_corner_coma_stress_test",
    "evaluate_deconv_suite",
    "evaluate_denoise_suite",
    "evaluate_starsep_suite",
    "measure_object_shape",
    "multiscale_tgv_denoise",
]
