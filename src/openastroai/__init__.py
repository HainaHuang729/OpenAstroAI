"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator, ScientificPatchBank
from .eval import evaluate_denoise_suite, multiscale_tgv_denoise
from .export import TiledDenoiser
from .losses import DenoiseCompositeLoss, WaveletScattering2D, WaveletScattering2DLoss
from .models import AstroDenoiseConfig, AstroDenoiseNAFNet
from .optics import WaveOpticsPSFConfig, WaveOpticsPSFGenerator

__version__ = "0.2.0-dev"

__all__ = [
    "__version__",
    "AstroDenoiseConfig",
    "AstroDenoiseNAFNet",
    "DenoiseCompositeLoss",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
    "WaveOpticsPSFConfig",
    "WaveOpticsPSFGenerator",
    "AstroDegradationConfig",
    "OnlineAstroPairGenerator",
    "ScientificPatchBank",
    "TiledDenoiser",
    "evaluate_denoise_suite",
    "multiscale_tgv_denoise",
]
