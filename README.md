# OpenAstroAI (`openastroai`)

Pure open-source astrophotography & astronomical image restoration AI engine (MIT License), decoupled from and built atop [`ObsCU`](https://github.com/HainaHuang729/ObsCU) (`obscu`).

## Architecture & Three-Repo Boundaries

- **`ObsCU`** (`obscu >= 1.6.1`): Upstream cosmological survey forward-modeling layer (`numpy + scipy`, optional `cupy`). Untouched by `OpenAstroAI`; consumed for mock galaxy truth catalogs, photometry, LHS prior sampling, DLPack interop, and 2D wavelet scattering verification.
- **`OpenAstroAI`** (`openastroai`): Online GPU astrophotography degradation flywheel (CuPy → DLPack → PyTorch), differentiable 2D Wavelet Scattering Loss, Denoise / StarSep / Deconv models, scientific photometric & weak-lensing ellipticity validation, and ONNX / CoreML export.
- **`AstroLab`**: Open-source desktop darkroom & local inference UI loading `.mlpackage` / `.onnx` weights.

## Roadmap

- **Phase 0**: Repo scaffolding, differentiable 2D Wavelet Scattering Loss aligned with `ObsCU`, and online GPU degradation flywheel (`>= 800 pairs/sec` @ `512×512` on RTX 4090).
- **Phase 1**: `Denoise` + photometric flux conservation (`< 0.5%` median bias).
- **Phase 2**: `StarSep` star/nebula separation (`>= 97%` faint star recall).
- **Phase 3**: `Deconv` spatially adaptive PSF deconvolution (`R >= 0.96` weak-lensing ellipticity).
- **Phase 4**: HuggingFace Hub open weights + ONNX / CoreML delivery + CLI.

## Quickstart

```bash
pip install -e ../ObsCU
pip install -e ".[dev]"
pytest -v
```
