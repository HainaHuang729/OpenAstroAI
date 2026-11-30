"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator
from .losses import WaveletScattering2D, WaveletScattering2DLoss

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
    "AstroDegradationConfig",
    "OnlineAstroPairGenerator",
]
