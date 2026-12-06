"""OpenAstroAI: Open-source astrophotography restoration AI engine."""

from .data import AstroDegradationConfig, OnlineAstroPairGenerator, ScientificPatchBank
from .eval import (
    benchmark_60mp_seamless_tiling,
    evaluate_corner_coma_stress_test,
    evaluate_deconv_suite,
    evaluate_denoise_suite,
    evaluate_starsep_suite,
    generate_scientific_report,
    measure_object_shape,
    multiscale_tgv_denoise,
)
from .export import (
    TiledDenoiser,
    TiledStarSeparator,
    build_release_manifest,
    export_coreml,
    export_onnx,
)
from .io import (
    AstroImage,
    DomainCheckResult,
    LinearNormParams,
    denormalize_linear_astro,
    detect_input_domain,
    estimate_sky_stats,
    load_astro_image,
    normalize_linear_astro,
    read_fits,
    save_asinh_preview_png,
    save_astro_image,
    write_fits,
)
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
from .runtime import AstroModelRunner, AstroPipeline

__version__ = "1.2.0"

__all__ = [
    "__version__",
    "AstroDeconvConfig",
    "AstroDeconvNAFNet",
    "AstroDenoiseConfig",
    "AstroDenoiseNAFNet",
    "AstroImage",
    "AstroModelRunner",
    "AstroPipeline",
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
    "DomainCheckResult",
    "LinearNormParams",
    "OnlineAstroPairGenerator",
    "ScientificPatchBank",
    "TiledDenoiser",
    "TiledStarSeparator",
    "benchmark_60mp_seamless_tiling",
    "build_release_manifest",
    "denormalize_linear_astro",
    "detect_input_domain",
    "estimate_sky_stats",
    "evaluate_corner_coma_stress_test",
    "evaluate_deconv_suite",
    "evaluate_denoise_suite",
    "evaluate_starsep_suite",
    "export_coreml",
    "export_onnx",
    "generate_scientific_report",
    "load_astro_image",
    "measure_object_shape",
    "multiscale_tgv_denoise",
    "normalize_linear_astro",
    "read_fits",
    "save_asinh_preview_png",
    "save_astro_image",
    "write_fits",
]
