# OpenAstroAI (`openastroai`)

Pure open-source astrophotography & astronomical image restoration AI engine (MIT License), decoupled from and built atop [`ObsCU`](https://github.com/HainaHuang729/ObsCU) (`obscu`).

## Architecture & Three-Repo Boundaries

- **`ObsCU`** (`obscu >= 1.6.1`): Upstream cosmological survey forward-modeling layer (`numpy + scipy`, optional `cupy`). Untouched by `OpenAstroAI`; consumed for mock galaxy truth catalogs, photometry, LHS prior sampling, DLPack interop, and 2D wavelet scattering verification.
- **`OpenAstroAI`** (`openastroai`): Online GPU astrophotography degradation flywheel (CuPy → DLPack → PyTorch), differentiable 2D Wavelet Scattering Loss, Denoise / StarSep / Deconv models, scientific photometric & weak-lensing ellipticity validation, and ONNX / CoreML export.
- **`AstroLab`**: Open-source desktop darkroom & local inference UI loading `.mlpackage` / `.onnx` weights.

## Roadmap

- **Phase 0 (Completed)**: Repo scaffolding, differentiable 2D Wavelet Scattering Loss aligned with `ObsCU`, and online GPU degradation flywheel (verified `1,539 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090).
- **Phase 0.5 (`openastroai.optics`)**: Decoupled NumPy/CuPy-only (zero-PyTorch) GPU physical wave-optics simulation subpackage — aperture masks & spider-vane diffraction spikes (`pupil.py`), Zernike wavefront aberrations + field curvature & sensor tilt (`zernike.py`), polychromatic dispersion + Kolmogorov atmospheric OTF + 2D guiding trajectories (`psf.py`), and bright-star filter halos (`halos.py`), integrated via `psf_mode="wave_optics" | "analytic"` in `AstroDegradationConfig`. Acceptance gates: Airy first dark ring $1.22\lambda/D$, Parseval flux conservation, Zernike orthogonality, and RTX 4090 throughput `>= 1,000 pairs/sec`.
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
