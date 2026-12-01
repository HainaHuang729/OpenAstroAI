# OpenAstroAI (`openastroai`)

Pure open-source astrophotography & astronomical image restoration AI engine (MIT License), decoupled from and built atop [`ObsCU`](https://github.com/HainaHuang729/ObsCU) (`obscu`).

## Architecture & Three-Repo Boundaries

- **`ObsCU`** (`obscu >= 1.6.1`): Upstream cosmological survey forward-modeling layer (`numpy + scipy`, optional `cupy`). Untouched by `OpenAstroAI`; consumed for mock galaxy truth catalogs, photometry, LHS prior sampling, DLPack interop, and 2D wavelet scattering verification.
- **`OpenAstroAI`** (`openastroai`): Online GPU astrophotography degradation flywheel (CuPy → DLPack → PyTorch), differentiable 2D Wavelet Scattering Loss, Denoise / StarSep / Deconv models, scientific photometric & weak-lensing ellipticity validation, and ONNX / CoreML export.
- **`AstroLab`**: Open-source desktop darkroom & local inference UI loading `.mlpackage` / `.onnx` weights.

## Roadmap

- **Phase 0 (Completed)**: Repo scaffolding, differentiable 2D Wavelet Scattering Loss aligned with `ObsCU`, and online GPU degradation flywheel (verified `1,539 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090).
- **Phase 0.5 (`openastroai.optics`, Completed)**: Decoupled NumPy/CuPy-only (zero-PyTorch) GPU physical wave-optics simulation subpackage — aperture masks & spider-vane diffraction spikes (`pupil.py`), Zernike wavefront aberrations + field curvature & sensor tilt (`zernike.py`), polychromatic dispersion + Kolmogorov atmospheric OTF + 2D guiding trajectories (`psf.py`), and bright-star filter halos (`halos.py`), integrated via `psf_mode="wave_optics" | "analytic"`. Verified Airy dark ring, Parseval conservation, Zernike orthogonality, and `1,310 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090.
- **Phase 1 (`Denoise`, Completed)**: `AstroDenoiseNAFNet` (`7.13M` params, FiLM-conditioned Asinh-domain UNet) + `DenoiseCompositeLoss` + `MultiscaleTGV` baseline. On 64 held-out `512×512` `wave_optics` scenes (1,408 stars): **`+4.792 dB`** Asinh PSNR (`+2.975 dB` linear) over `MultiscaleTGV`; SNR `>= 20 dB` photometry signed bias **`-0.544%`** (vs TGV `-6.183%`), **`R^2 = 0.9941`**; CoreML FP16 42MP (`7952×5304`) on Apple M2: **`5.45s`** raw / **`5.94s`** end-to-end tiled.
- **Phase 2 (`StarSep`, Completed)**: `AstroStarSepNet` (`6.78M` params, dual-branch reversible star/nebula NAFNet with local `AvgPool2d(3,1,1)` channel attention) + `StarSepCompositeLoss` (region-balanced BCE/Tversky + hard-galaxy protection + WST). On 64 held-out `512×512` `wave_optics` scenes (5,682 local-5σ detectable stars, 1,136 isolated `ObsCU` galaxies): faint-star recall **`98.693%`** (overall **`98.997%`**), `ObsCU` galaxy-core false-removal **`0.792%`** (median loss **`0.0011%`**), `starless` / `stars` Asinh PSNR **`45.613 / 39.528 dB`**, max reversible residual **`2.384e-07`**, 60MP (`9576×6388`, 368 tiles, `overlap=96`) RTX 4090 seamless tiling **`4.129s`** with seam MAE **`3.896e-05`**; Apple M2 CoreML FP16: **`69.84 ms`** / `512×512` tile, PyTorch parity MAE **`0.000375`**, reversible residual **`0.0`**.
- **Phase 3 (`Deconv`, Completed)**: `AstroDeconvNAFNet` (`7.13M` params, `LocalFiLMNAFBlock` with `reflect` padding + local `AvgPool2d` channel attention, 3-slider decoupling `Correct Only` / `Sharpen Stars` / `Sharpen Nonstellar`) + `DeconvCompositeLoss`. On 64 held-out `512×512` `wave_optics` scenes (2,761 isolated stars, 278 `ObsCU` galaxies) + 68 extreme coma corners: corner ellipticity **`0.6418 -> 0.0478`** (`Correct Only` **`0.0664`**), stellar FWHM shrinkage **`47.071%`** (`7.5367 -> 3.1817 px`; decoupled `Correct Only` `-4.442%` vs `Sharpen Stars` `52.008%`), false-star rate **`0.0724%`** (`2 / 2,761`), `ObsCU` weak-lensing galaxy ellipticity Pearson **`R = 0.98649`** (vs input `0.91435`, RMSE `0.03928`), Asinh PSNR **`31.912 dB`**; 60MP (`9576×6388`, 425 tiles, `tile_size=640, overlap=256, guard_margin=96`) RTX 4090 seamless tiling **`4.254s`** with seam MAE **`8.838e-05`**; Apple M2 CoreML FP16: **`76.07 ms`** / `512×512` tile, PyTorch parity Asinh MAE **`0.00396`**.
- **Phase 4**: HuggingFace Hub open weights + ONNX / CoreML delivery + CLI.

## Quickstart

```bash
pip install -e ../ObsCU
pip install -e ".[dev]"
pytest -v
```
