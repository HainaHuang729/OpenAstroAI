"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator, ScientificPatchBank
from .eval import (
    benchmark_60mp_seamless_tiling,
    evaluate_denoise_suite,
    evaluate_starsep_suite,
    multiscale_tgv_denoise,
)
from .export import TiledDenoiser, TiledStarSeparator
from .losses import (
    DenoiseCompositeLoss,
    StarSepCompositeLoss,
    WaveletScattering2D,
    WaveletScattering2DLoss,
)
from .models import (
    AstroDenoiseConfig,
    AstroDenoiseNAFNet,
    AstroStarSepConfig,
    AstroStarSepNet,
)
from .optics import WaveOpticsPSFConfig, WaveOpticsPSFGenerator

__version__ = "0.2.0-dev"

__all__ = [
    "__version__",
    "AstroDenoiseConfig",
    "AstroDenoiseNAFNet",
    "AstroStarSepConfig",
    "AstroStarSepNet",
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
    "evaluate_denoise_suite",
    "evaluate_starsep_suite",
    "multiscale_tgv_denoise",
]
