"""Differentiable physical and perceptual losses for OpenAstroAI."""

from .denoise import DenoiseCompositeLoss
from .wst import WaveletScattering2D, WaveletScattering2DLoss

__all__ = ["DenoiseCompositeLoss", "WaveletScattering2D", "WaveletScattering2DLoss"]
