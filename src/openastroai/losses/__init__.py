"""Differentiable physical and perceptual losses for OpenAstroAI."""

from .deconv import DeconvCompositeLoss
from .denoise import DenoiseCompositeLoss
from .starsep import StarSepCompositeLoss
from .wst import WaveletScattering2D, WaveletScattering2DLoss

__all__ = [
    "DeconvCompositeLoss",
    "DenoiseCompositeLoss",
    "StarSepCompositeLoss",
    "WaveletScattering2D",
    "WaveletScattering2DLoss",
]
