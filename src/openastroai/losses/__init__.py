"""Differentiable physical and perceptual losses for OpenAstroAI."""

from .denoise import DenoiseCompositeLoss
from .starsep import StarSepCompositeLoss
from .wst import WaveletScattering2D, WaveletScattering2DLoss

__all__ = [
    "DenoiseCompositeLoss",
    "StarSepCompositeLoss",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
]
