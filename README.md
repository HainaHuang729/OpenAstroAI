# OpenAstroAI (`openastroai`)

Pure open-source astrophotography & astronomical image restoration AI engine (MIT License), decoupled from and built atop [`ObsCU`](https://github.com/HainaHuang729/ObsCU) (`obscu`).

## Architecture & Three-Repo Boundaries

- **`ObsCU`** (`obscu >= 1.6.1`): Upstream cosmological survey forward-modeling layer (`numpy + scipy`, optional `cupy`). Untouched by `OpenAstroAI`; consumed for mock galaxy truth catalogs, photometry, LHS prior sampling, DLPack interop, and 2D wavelet scattering verification.
- **`OpenAstroAI`** (`openastroai` `v1.0.0`): Online GPU astrophotography degradation flywheel (CuPy → DLPack → PyTorch), differentiable 2D Wavelet Scattering Loss, Denoise / StarSep / Deconv models, scientific photometric & weak-lensing ellipticity validation, zero-dependency FITS/NPY I/O, unified local runtime (`PyTorch` / `ONNX Runtime` / `CoreML`), CLI, and automated validation reporting.
- **`AstroLab`**: Open-source desktop darkroom & local inference UI loading `.mlpackage` / `.onnx` weights and `checkpoints/manifest.json`.

## Roadmap

- **Phase 0 (Completed)**: Repo scaffolding, differentiable 2D Wavelet Scattering Loss aligned with `ObsCU`, and online GPU degradation flywheel (verified `1,539 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090).
- **Phase 0.5 (`openastroai.optics`, Completed)**: Decoupled NumPy/CuPy-only (zero-PyTorch) GPU physical wave-optics simulation subpackage — aperture masks & spider-vane diffraction spikes (`pupil.py`), Zernike wavefront aberrations + field curvature & sensor tilt (`zernike.py`), polychromatic dispersion + Kolmogorov atmospheric OTF + 2D guiding trajectories (`psf.py`), and bright-star filter halos (`halos.py`), integrated via `psf_mode="wave_optics" | "analytic"`. Verified Airy dark ring, Parseval conservation, Zernike orthogonality, and `1,310 pairs/sec` @ `512×512`, `batch_size=64` on RTX 4090.
- **Phase 1 (`Denoise`, Completed)**: `AstroDenoiseNAFNet` (`7.13M` params, FiLM-conditioned Asinh-domain UNet) + `DenoiseCompositeLoss` + `MultiscaleTGV` baseline. On 64 held-out `512×512` `wave_optics` scenes (1,408 stars): **`+4.792 dB`** Asinh PSNR (`+2.975 dB` linear) over `MultiscaleTGV`; SNR `>= 20 dB` photometry signed bias **`-0.544%`** (vs TGV `-6.183%`), **`R^2 = 0.9941`**; CoreML FP16 42MP (`7952×5304`) on Apple M2: **`5.45s`** raw / **`5.94s`** end-to-end tiled.
- **Phase 2 (`StarSep`, Completed)**: `AstroStarSepNet` (`6.78M` params, dual-branch reversible star/nebula NAFNet with local `AvgPool2d(3,1,1)` channel attention) + `StarSepCompositeLoss` (region-balanced BCE/Tversky + hard-galaxy protection + WST). On 64 held-out `512×512` `wave_optics` scenes (5,682 local-5σ detectable stars, 1,136 isolated `ObsCU` galaxies): faint-star recall **`98.693%`** (overall **`98.997%`**), `ObsCU` galaxy-core false-removal **`0.792%`** (median loss **`0.0011%`**), `starless` / `stars` Asinh PSNR **`45.613 / 39.528 dB`**, max reversible residual **`2.384e-07`**, 60MP (`9576×6388`, 368 tiles, `overlap=96`) RTX 4090 seamless tiling **`4.129s`** with seam MAE **`3.896e-05`**; Apple M2 CoreML FP16: **`69.84 ms`** / `512×512` tile, PyTorch parity MAE **`0.000375`**, reversible residual **`0.0`**.
- **Phase 3 (`Deconv`, Completed)**: `AstroDeconvNAFNet` (`7.13M` params, `LocalFiLMNAFBlock` with `reflect` padding + local `AvgPool2d` channel attention, 3-slider decoupling `Correct Only` / `Sharpen Stars` / `Sharpen Nonstellar`) + `DeconvCompositeLoss`. On 64 held-out `512×512` `wave_optics` scenes (2,761 isolated stars, 278 `ObsCU` galaxies) + 68 extreme coma corners: corner ellipticity **`0.6418 -> 0.0478`** (`Correct Only` **`0.0664`**), stellar FWHM shrinkage **`47.071%`** (`7.5367 -> 3.1817 px`; decoupled `Correct Only` `-4.442%` vs `Sharpen Stars` `52.008%`), false-star rate **`0.0724%`** (`2 / 2,761`), `ObsCU` weak-lensing galaxy ellipticity Pearson **`R = 0.98649`** (vs input `0.91435`, RMSE `0.03928`), Asinh PSNR **`31.912 dB`**; 60MP (`9576×6388`, 425 tiles, `tile_size=640, overlap=256, guard_margin=96`) RTX 4090 seamless tiling **`4.254s`** with seam MAE **`8.838e-05`**; Apple M2 CoreML FP16: **`76.07 ms`** / `512×512` tile, PyTorch parity Asinh MAE **`0.00396`**.
- **Phase 4 (`Local Delivery, SDK, FITS CLI & Validation Report`, Completed)**: Standardized self-contained FP32 ONNX (`opset 17`, dynamic spatial axes) + Apple CoreML FP16 `.mlpackage` + local SHA-256 `manifest.json` (zero external hub lock-in; optional GitHub Releases URL field), zero-dependency pure-NumPy IEEE FITS I/O (`openastroai.io`), unified Python SDK (`AstroPipeline`, `AstroModelRunner`), `openastroai` CLI, and automated `23/23` gate validation reporter (`reports/SCIENTIFIC_VALIDATION_REPORT.md`). ONNX `onnx.checker` + CPU parity Asinh MAE: Denoise **`2.409e-07`**, StarSep **`3.645e-08`**, Deconv **`2.174e-07`**. Apple M2 CoreML FP16 end-to-end: 4K (`3840×2160`) Deconv **`2.813s`** (`2.680s` raw, 66 tiles); 42MP (`7952×5304`) 3-stage serial `Deconv -> Denoise -> StarSep` **`30.571s`** (`28.953s` raw: `14.539s + 5.709s + 10.323s`).

## Real-Sky Observatory FITS Validation (`--normalize auto`)

Raw observatory FITS frames vary by orders of magnitude in arbitrary ADU scales (e.g., nanomaggies vs. 16-bit integer counts). By default, `openastroai` CLI and `AstroPipeline` apply invertible block-based dark-sky linear normalization (`--normalize auto`, `target_pedestal=0.05`) and map outputs back into native ADU units while keeping `stars == input - starless` exact.

Verified via `python scripts/eval_real_fits.py --backend onnx` against real public observatory cutouts (`512×512` DESI Legacy Survey DR10 linear `r`-band CCD + `595×594` STScI DSS2 Red):

| Real Target | Survey / Sensor | Denoise Noise Reduction | Denoise Aperture Photometry | Deconv FWHM Shrink | StarSep Peak Removal & Reversibility |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **M74 (NGC 628)** | DESI Legacy Survey DR10 CCD | `18.77%` | ratio `0.9654`, `R = 0.99226` | `4.976 -> 3.628 px` (**`-27.08%`**) | **`78.05%`** peak removal, rel residual `5.915e-09` |
| **M51 (Whirlpool)** | DESI Legacy Survey DR10 CCD | `1.06%` (high-SNR stack) | ratio `0.9972`, `R = 0.98411` | `6.658 -> 5.192 px` (**`-22.01%`**) | `54.99%` peak removal, rel residual `4.49e-08` |
| **NGC 4565 (Needle)** | DESI Legacy Survey DR10 CCD | **`78.10%`** | ratio `0.9875`, `R = 0.99299` | `9.228 -> 8.801 px` (`-4.62%`) | Dust-disk protected, rel residual `6.897e-08` |
| **M51 (Archival Plate)** | STScI DSS2 Red Scan | **`61.47%`** | ratio `1.0054`, **`R = 0.99809`** | `7.717 -> 7.339 px` (`-4.90%`) | `0.0` ADU residual, `-0.0119%` sky shift |

## Quickstart

```bash
pip install -e ../ObsCU
pip install -e ".[dev,export]"
pytest -v
```

### Downloading Pretrained Models (`v1.0.0`)

Pretrained `.onnx` (FP32), `.mlpackage.zip` (Apple Silicon CoreML FP16), `.pt` (PyTorch), and SHA-256 `manifest.json` are attached to [GitHub Releases `v1.0.0`](https://github.com/HainaHuang729/OpenAstroAI/releases/tag/v1.0.0). Place downloaded weights in `checkpoints/` (unzip `.mlpackage.zip` into `checkpoints/` on macOS).

### CLI Usage (Zero-Dependency FITS / NPY / Optional TIFF)

```bash
# 1. Spatially adaptive PSF deconvolution (--normalize auto handles arbitrary linear FITS ADU units)
openastroai deconv input.fits -o deconv.fits --model checkpoints/AstroDeconvNAFNet_fp32.onnx \
  --correct 1.0 --sharpen-stars 0.85 --sharpen-nonstellar 0.65 --normalize auto

# 2. Asinh-domain photometric denoising
openastroai denoise deconv.fits -o denoised.fits --model checkpoints/AstroDenoiseNAFNet_fp32.onnx \
  --strength 1.0 --detail 0.5 --normalize auto

# 3. Reversible star / nebula separation (stars == input - starless in native ADU units)
openastroai starsep denoised.fits --starless starless.fits --stars stars.fits \
  --model checkpoints/AstroStarSepNet_fp32.onnx --normalize auto

# 4. Export ONNX / CoreML + SHA-256 local manifest + Scientific Validation Report
openastroai export --task all --checkpoints-dir checkpoints --out-dir checkpoints --format onnx \
  --manifest checkpoints/manifest.json --report reports/phase4_export_summary.json
openastroai report --reports-dir reports --output reports/SCIENTIFIC_VALIDATION_REPORT.md
```

### Python SDK Usage

```python
from openastroai import AstroPipeline

pipe = AstroPipeline(models_dir="checkpoints", backend="auto")
out = pipe.run_workflow(
    "input.fits",
    do_deconv=True,
    do_denoise=True,
    do_starsep=True,
    output_path="restored.fits",
    starless_path="starless.fits",
    stars_path="stars.fits",
)
```

### `AstroLab` Tensor Integration Contract

All exported ONNX (`fp32`, dynamic `(B, 1, H, W)` where `H, W % 16 == 0`) and CoreML (`fp16`, static `(1, 1, 512, 512)`) models operate in **32-bit linear flux domain** (internal Asinh stretch `asinh_scale = 0.05` is embedded inside the model graph). Multi-channel RGB FITS cubes `(3, H, W)` are tiled per channel independently by `AstroModelRunner`.

| Task | Model | Inputs | Outputs | Default Tiling (ONNX / PyTorch) | CoreML `512` Tiling |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `denoise` | `AstroDenoiseNAFNet` | `image (B,1,H,W)`, `cond (B,2)` = `[strength, detail]` | `denoised (B,1,H,W)` | `tile=512, overlap=32, guard=0` | `tile=512, overlap=32, guard=0` |
| `starsep` | `AstroStarSepNet` | `image (B,1,H,W)` | `starless (B,1,H,W)` (`stars = image - starless`) | `tile=512, overlap=96, guard=0` | `tile=512, overlap=96, guard=0` |
| `deconv` | `AstroDeconvNAFNet` | `image (B,1,H,W)`, `cond_vec (B,3)` = `[correct, stars, nonstellar]` | `deconvolved (B,1,H,W)` | `tile=640, overlap=256, guard=96` | `tile=512, overlap=160, guard=48` |
