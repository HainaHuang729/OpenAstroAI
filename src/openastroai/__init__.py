"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator, ScientificPatchBank
from .losses import WaveletScattering2D, WaveletScattering2DLoss
from .optics import WaveOpticsPSFConfig, WaveOpticsPSFGenerator

__version__ = "0.2.0-dev"

__all__ = [
    "__version__",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
    "WaveOpticsPSFConfig",
    "WaveOpticsPSFGenerator",
    "AstroDegradationConfig",
    "OnlineAstroPairGenerator",
    "ScientificPatchBank",
]
