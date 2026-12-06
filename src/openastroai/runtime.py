"""Unified local inference SDK (PyTorch / ONNX Runtime / CoreML) for OpenAstroAI and AstroLab."""

from __future__ import annotations

from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from typing import Any, Sequence
import warnings

import numpy as np
import torch

from .export.manifest import _CANONICAL_FILES
from .export.onnx_export import TASK_SPECS, load_model_from_checkpoint, wrap_for_export
from .export.tiling import TiledDenoiser, TiledStarSeparator
from .io import (
    AstroImage,
    DomainCheckResult,
    denormalize_linear_astro,
    detect_input_domain,
    load_astro_image,
    normalize_linear_astro,
    save_astro_image,
)
from .io.fits_io import _format_history_cards


def _infer_backend(model_path: Path, backend: str) -> str:
    norm = backend.lower()
    if norm != "auto":
        if norm not in ("pytorch", "onnx", "coreml"):
            raise ValueError(f"Unsupported backend {backend!r}; expected 'auto', 'pytorch', 'onnx', or 'coreml'")
        return norm
    name_low = model_path.name.lower()
    if name_low.endswith(".mlpackage") or model_path.is_dir():
        return "coreml"
    if name_low.endswith(".onnx"):
        return "onnx"
    if name_low.endswith((".pt", ".pth", ".bin")):
        return "pytorch"
    raise ValueError(f"Cannot infer model backend from path {model_path}")


def _resolve_torch_device(device: str) -> torch.device:
    norm = device.lower()
    if norm == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(norm)


def _onnx_providers(device: str) -> list[str]:
    import onnxruntime as ort

    available = set(ort.get_available_providers())
    norm = device.lower()
    if norm == "cpu":
        return ["CPUExecutionProvider"]
    priority = ["CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"]
    chosen = [p for p in priority if p in available]
    return chosen if chosen else ["CPUExecutionProvider"]


class AstroModelRunner:
    """Single-model inference runner supporting PyTorch, ONNX Runtime, and CoreML."""

    def __init__(
        self,
        task: str,
        model_path: str | Path,
        *,
        backend: str = "auto",
        device: str = "auto",
        compute_units: str = "ALL",
    ) -> None:
        task_norm = task.lower()
        if task_norm not in TASK_SPECS:
            raise ValueError(f"Unknown task {task!r}; expected one of {tuple(TASK_SPECS)}")
        self.task = task_norm
        self.spec = TASK_SPECS[task_norm]
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model artifact not found: {self.model_path}")

        self.backend = _infer_backend(self.model_path, backend)
        self.device_pref = device
        self.compute_units = compute_units
        self.static_tile_size: int | None = None
        self.last_domain_check: DomainCheckResult | None = None

        self._torch_wrapper: torch.nn.Module | None = None
        self._torch_device: torch.device | None = None
        self._ort_session: Any = None
        self._mlmodel: Any = None

        if self.backend == "pytorch":
            self._torch_device = _resolve_torch_device(device)
            model = load_model_from_checkpoint(self.task, self.model_path, device=self._torch_device)
            self._torch_wrapper = wrap_for_export(self.task, model).to(self._torch_device).eval()
        elif self.backend == "onnx":
            import onnxruntime as ort

            providers = _onnx_providers(device)
            self._ort_session = ort.InferenceSession(str(self.model_path), providers=providers)
        elif self.backend == "coreml":
            import coremltools as ct

            cu_map = {
                "ALL": ct.ComputeUnit.ALL,
                "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
                "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
                "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
            }
            cu = cu_map.get(compute_units.upper(), ct.ComputeUnit.ALL)
            self._mlmodel = ct.models.MLModel(str(self.model_path), compute_units=cu)
            spec_proto = self._mlmodel.get_spec()
            img_name = self.spec["input_names"][0]
            for inp in spec_proto.description.input:
                if inp.name == img_name and inp.type.HasField("multiArrayType"):
                    shape = list(inp.type.multiArrayType.shape)
                    if len(shape) >= 4 and int(shape[-1]) > 0:
                        self.static_tile_size = int(shape[-1])
                    break

    def resolve_tiling(
        self,
        *,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
    ) -> tuple[int, int, int]:
        """Resolve validated ``(tile_size, overlap, guard_margin)`` for this runner's backend."""
        defaults = dict(
            self.spec["coreml_tiling"] if self.backend == "coreml" else self.spec["default_tiling"]
        )
        if self.backend == "coreml" and self.static_tile_size is not None:
            ts = self.static_tile_size
            if tile_size is not None and int(tile_size) != ts:
                raise ValueError(
                    f"CoreML package {self.model_path.name} requires fixed tile_size={ts}, got {tile_size}"
                )
            if self.task == "deconv":
                if ts >= 640:
                    defaults = {"tile_size": ts, "overlap": 256, "guard_margin": 96}
                else:
                    defaults = {"tile_size": ts, "overlap": 160, "guard_margin": 48}
            else:
                defaults["tile_size"] = ts
        else:
            ts = int(tile_size) if tile_size is not None else int(defaults["tile_size"])

        ov = int(overlap) if overlap is not None else int(defaults["overlap"])
        gm = int(guard_margin) if guard_margin is not None else int(defaults["guard_margin"])
        if ts % 16 != 0:
            raise ValueError(f"tile_size ({ts}) must be a multiple of 16")
        if ov >= ts // 2:
            ov = max(0, (ts // 2 - 16) // 16 * 16)
        if gm > 0 and 2 * gm >= ov:
            gm = max(0, (ov // 2 - 16) // 16 * 16)
        return ts, ov, gm

    def run_tile(self, tile: np.ndarray, cond: Sequence[float] | None = None) -> np.ndarray:
        """Run inference on a single ``(B, 1, H, W)`` float32 tile."""
        tile_f32 = np.ascontiguousarray(tile, dtype=np.float32)
        input_names = list(self.spec["input_names"])
        output_name = self.spec["output_names"][0]
        cond_dim = int(self.spec["cond_dim"])

        cond_arr: np.ndarray | None = None
        if cond_dim > 0:
            vals = list(self.spec["default_cond"]) if cond is None else [float(v) for v in cond]
            if len(vals) != cond_dim:
                raise ValueError(f"Task {self.task!r} requires {cond_dim} conditioning values, got {len(vals)}")
            cond_arr = np.repeat(np.array([vals], dtype=np.float32), tile_f32.shape[0], axis=0)

        if self.backend == "pytorch":
            assert self._torch_wrapper is not None and self._torch_device is not None
            with torch.no_grad():
                t_img = torch.from_numpy(tile_f32).to(self._torch_device)
                if cond_arr is not None:
                    t_cond = torch.from_numpy(cond_arr).to(self._torch_device)
                    out = self._torch_wrapper(t_img, t_cond)
                else:
                    out = self._torch_wrapper(t_img)
                return np.ascontiguousarray(out.detach().cpu().numpy(), dtype=np.float32)

        if self.backend == "onnx":
            assert self._ort_session is not None
            feed = {input_names[0]: tile_f32}
            if cond_arr is not None:
                feed[input_names[1]] = cond_arr
            out = self._ort_session.run([output_name], feed)[0]
            return np.ascontiguousarray(out, dtype=np.float32)

        assert self._mlmodel is not None
        # CoreML static batch=1 wrapper: process batch items sequentially if batch > 1
        outputs: list[np.ndarray] = []
        for idx in range(tile_f32.shape[0]):
            feed = {input_names[0]: tile_f32[idx : idx + 1]}
            if cond_arr is not None:
                feed[input_names[1]] = cond_arr[idx : idx + 1]
            pred = self._mlmodel.predict(feed)[output_name]
            outputs.append(np.asarray(pred, dtype=np.float32))
        return np.ascontiguousarray(np.concatenate(outputs, axis=0), dtype=np.float32)

    def run_array(
        self,
        image: np.ndarray,
        *,
        cond: Sequence[float] | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        batch_size: int = 1,
        normalize: str = "none",
        warn_domain: bool = True,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Process a 2D ``(H, W)`` or 3D ``(C, H, W)`` linear float32 image with overlap tiling."""
        norm_mode = normalize.lower()
        if norm_mode not in ("auto", "none"):
            raise ValueError(f"Unsupported normalize mode {normalize!r}; expected 'auto' or 'none'")

        arr = np.asarray(image, dtype=np.float32)
        was_2d = arr.ndim == 2
        if was_2d:
            arr_chw = arr[None, ...]
        elif arr.ndim == 3:
            arr_chw = arr
        else:
            raise ValueError(f"Expected 2D (H, W) or 3D (C, H, W) image, got shape {arr.shape}")

        eff_cond = cond
        if norm_mode == "auto":
            self.last_domain_check = detect_input_domain(arr_chw)
            if warn_domain and self.last_domain_check.warnings:
                for msg in self.last_domain_check.warnings:
                    warnings.warn(msg, UserWarning, stacklevel=2)
            work_chw, norm_params = normalize_linear_astro(arr_chw)
            if self.task == "deconv":
                min_dyn_snr = float(np.min(norm_params.dynamic_snr))
                is_stretched = bool(self.last_domain_check is not None and self.last_domain_check.is_likely_stretched)
                base_c = list(self.spec["default_cond"]) if cond is None else [float(v) for v in cond]
                c_val, s_star, s_non = base_c[0], base_c[1], base_c[2]
                if min_dyn_snr < 15.0:
                    damp = float(np.clip((min_dyn_snr - 4.0) / 11.0, 0.0, 1.0))
                    if is_stretched:
                        damp = min(damp, 0.45)
                    c_eff = c_val * float(np.clip(min_dyn_snr / 6.0, 0.25, 1.0)) if min_dyn_snr < 6.0 else c_val
                    eff_cond = (c_eff, s_star * damp, s_non * damp)
                elif is_stretched:
                    eff_cond = (c_val, s_star * 0.45, s_non * 0.45)
        else:
            self.last_domain_check = None
            work_chw = arr_chw
            norm_params = None

        ts, ov, gm = self.resolve_tiling(
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=guard_margin,
        )

        def _tile_fn(tile: np.ndarray) -> np.ndarray:
            return self.run_tile(tile, cond=eff_cond)

        if self.task == "starsep":
            sep = TiledStarSeparator(_tile_fn, tile_size=ts, overlap=ov, batch_size=batch_size)
            starless_channels: list[np.ndarray] = []
            for ch in range(work_chw.shape[0]):
                res = sep.run_separate(work_chw[ch : ch + 1])
                starless_channels.append(res["starless"][0])
            starless_work = np.stack(starless_channels, axis=0).astype(np.float32, copy=False)
            if norm_params is not None:
                starless = denormalize_linear_astro(starless_work, norm_params)
                for idx in range(starless.shape[0]):
                    ch_in = arr_chw[idx]
                    finite = np.isfinite(ch_in)
                    if np.any(finite):
                        min_in = float(np.min(ch_in[finite]))
                        if min_in >= 0.0:
                            sig_i = float(norm_params.sky_sigma_in[idx])
                            floor_val = np.float32(max(0.0, min_in - 2.0 * sig_i))
                            starless[idx] = np.maximum(starless[idx], floor_val)
            else:
                starless = starless_work
            stars = (arr_chw - starless).astype(np.float32, copy=False)
            if was_2d:
                return {"starless": starless[0], "stars": stars[0]}
            return {"starless": starless, "stars": stars}

        tiler = TiledDenoiser(_tile_fn, tile_size=ts, overlap=ov, guard_margin=gm)
        out_channels: list[np.ndarray] = []
        for ch in range(work_chw.shape[0]):
            out_channels.append(tiler.run(work_chw[ch : ch + 1])[0])
        restored = np.stack(out_channels, axis=0).astype(np.float32, copy=False)
        if norm_params is not None:
            restored = denormalize_linear_astro(restored, norm_params)
            is_stretched = bool(self.last_domain_check is not None and self.last_domain_check.is_likely_stretched)
            if self.task == "deconv" and (float(np.min(norm_params.dynamic_snr)) < 15.0 or is_stretched):
                for idx in range(restored.shape[0]):
                    ch_in = arr_chw[idx]
                    finite = np.isfinite(ch_in)
                    max_in = float(np.max(ch_in[finite])) if np.any(finite) else 0.0
                    min_in = float(np.min(ch_in[finite])) if np.any(finite) else 0.0
                    bg_i = float(norm_params.background[idx])
                    sig_i = float(norm_params.sky_sigma_in[idx])
                    hi_cap = max_in + 0.25 * max(max_in - bg_i, 0.0)
                    lo_cap = min_in - 3.0 * sig_i
                    restored[idx] = np.clip(restored[idx], lo_cap, hi_cap)
        return restored[0] if was_2d else restored


def _resolve_model_from_dir(models_dir: Path, task: str, backend: str) -> Path | None:
    has_ct = importlib.util.find_spec("coremltools") is not None
    has_ort = importlib.util.find_spec("onnxruntime") is not None

    if backend == "auto":
        if sys.platform == "darwin" and has_ct:
            order = ("coreml", "onnx", "pytorch")
        elif has_ort:
            order = ("onnx", "pytorch", "coreml")
        else:
            order = ("pytorch", "onnx", "coreml")
    else:
        order = (backend.lower(),)  # type: ignore[assignment]

    ext_map = {"pytorch": ".pt", "onnx": ".onnx", "coreml": ".mlpackage"}
    for fmt in order:
        if fmt == "coreml" and not has_ct:
            continue
        if fmt == "onnx" and not has_ort:
            continue
        canon = models_dir / _CANONICAL_FILES[task][fmt]
        if canon.exists():
            return canon
        suffix = ext_map[fmt]
        cands = sorted(
            p for p in models_dir.iterdir()
            if p.name.lower().endswith(suffix) and task in p.name.lower()
        )
        if cands:
            return cands[0]
    return None


class AstroPipeline:
    """High-level multi-stage astrophotography restoration pipeline for Python and AstroLab."""

    def __init__(
        self,
        *,
        denoise_model: str | Path | None = None,
        starsep_model: str | Path | None = None,
        deconv_model: str | Path | None = None,
        models_dir: str | Path | None = None,
        backend: str = "auto",
        device: str = "auto",
        compute_units: str = "ALL",
    ) -> None:
        self.backend = backend
        self.device = device
        self.compute_units = compute_units
        self._runners: dict[str, AstroModelRunner] = {}

        explicit = {
            "denoise": denoise_model,
            "starsep": starsep_model,
            "deconv": deconv_model,
        }
        mdir = Path(models_dir) if models_dir is not None else None
        for task, mpath in explicit.items():
            resolved = Path(mpath) if mpath is not None else (
                _resolve_model_from_dir(mdir, task, backend) if mdir is not None and mdir.exists() else None
            )
            if resolved is not None:
                self._runners[task] = AstroModelRunner(
                    task,
                    resolved,
                    backend=backend,
                    device=device,
                    compute_units=compute_units,
                )

    def available_tasks(self) -> list[str]:
        return sorted(self._runners)

    def get_runner(self, task: str) -> AstroModelRunner:
        task_norm = task.lower()
        if task_norm not in self._runners:
            raise KeyError(f"No model loaded for task {task_norm!r}. Loaded tasks: {self.available_tasks()}")
        return self._runners[task_norm]

    def _unpack_input(self, image_or_path: np.ndarray | AstroImage | str | Path) -> tuple[np.ndarray, AstroImage | None]:
        if isinstance(image_or_path, (str, Path)):
            img = load_astro_image(image_or_path)
            arr = img.data[0] if (img.was_2d and img.data.shape[0] == 1) else img.data
            return arr, img
        if isinstance(image_or_path, AstroImage):
            arr = image_or_path.data[0] if (image_or_path.was_2d and image_or_path.data.shape[0] == 1) else image_or_path.data
            return arr, image_or_path
        return np.asarray(image_or_path, dtype=np.float32), None

    def _repack_output(self, arr: np.ndarray, template: AstroImage | None, hist_entry: str) -> np.ndarray | AstroImage:
        if template is None:
            return arr
        data_chw = arr[None, ...] if arr.ndim == 2 else arr
        hist = list(template.header.get("HISTORY", []))
        hist.append(hist_entry)
        new_header = dict(template.header)
        new_header["HISTORY"] = hist
        new_raw_cards = list(template.raw_cards) + _format_history_cards(hist_entry)
        return replace(
            template,
            data=np.ascontiguousarray(data_chw, dtype=np.float32),
            header=new_header,
            raw_cards=new_raw_cards,
        )

    def denoise(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        strength: float = 1.0,
        detail_preserve: float = 0.65,
        output_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        normalize: str = "auto",
    ) -> np.ndarray | AstroImage:
        """Run Denoise restoration and optionally write FITS/TIFF/NPY output."""
        arr, template = self._unpack_input(image_or_path)
        runner = self.get_runner("denoise")
        out_arr = runner.run_array(
            arr,
            cond=(strength, detail_preserve),
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=guard_margin,
            normalize=normalize,
        )
        assert isinstance(out_arr, np.ndarray)
        hist = f"OpenAstroAI Denoise ({runner.backend}) strength={strength:.3f} detail={detail_preserve:.3f} norm={normalize}"
        result = self._repack_output(out_arr, template, hist)
        if output_path is not None:
            save_astro_image(output_path, result, history=None if template is not None else [hist])
        return result

    def starsep(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        starless_path: str | Path | None = None,
        stars_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        batch_size: int = 1,
        normalize: str = "auto",
    ) -> dict[str, Any]:
        """Separate stars and starless background with exact float32 reversibility."""
        arr, template = self._unpack_input(image_or_path)
        runner = self.get_runner("starsep")
        out_dict = runner.run_array(
            arr,
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=0,
            batch_size=batch_size,
            normalize=normalize,
        )
        assert isinstance(out_dict, dict)
        hist_sl = f"OpenAstroAI StarSep starless ({runner.backend}) norm={normalize}"
        hist_st = f"OpenAstroAI StarSep stars ({runner.backend}) norm={normalize}"
        res_sl = self._repack_output(out_dict["starless"], template, hist_sl)
        res_st = self._repack_output(out_dict["stars"], template, hist_st)
        if starless_path is not None:
            save_astro_image(starless_path, res_sl, history=None if template is not None else [hist_sl])
        if stars_path is not None:
            save_astro_image(stars_path, res_st, history=None if template is not None else [hist_st])
        return {"starless": res_sl, "stars": res_st}

    def deconv(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        correct_strength: float = 1.0,
        sharpen_stars: float = 0.85,
        sharpen_nonstellar: float = 0.65,
        correct_only: bool = False,
        output_path: str | Path | None = None,
        tile_size: int | None = None,
        overlap: int | None = None,
        guard_margin: int | None = None,
        normalize: str = "auto",
    ) -> np.ndarray | AstroImage:
        """Run spatially adaptive PSF Deconv with decoupled aberration/star/nonstellar controls."""
        arr, template = self._unpack_input(image_or_path)
        runner = self.get_runner("deconv")
        s_star = 0.0 if correct_only else sharpen_stars
        s_non = 0.0 if correct_only else sharpen_nonstellar
        out_arr = runner.run_array(
            arr,
            cond=(correct_strength, s_star, s_non),
            tile_size=tile_size,
            overlap=overlap,
            guard_margin=guard_margin,
            normalize=normalize,
        )
        assert isinstance(out_arr, np.ndarray)
        hist = (
            f"OpenAstroAI Deconv ({runner.backend}) correct={correct_strength:.3f} "
            f"stars={s_star:.3f} nonstellar={s_non:.3f} norm={normalize}"
        )
        result = self._repack_output(out_arr, template, hist)
        if output_path is not None:
            save_astro_image(output_path, result, history=None if template is not None else [hist])
        return result

    def run_workflow(
        self,
        image_or_path: np.ndarray | AstroImage | str | Path,
        *,
        do_deconv: bool = True,
        do_denoise: bool = True,
        do_starsep: bool = False,
        deconv_params: dict[str, Any] | None = None,
        denoise_params: dict[str, Any] | None = None,
        output_path: str | Path | None = None,
        starless_path: str | Path | None = None,
        stars_path: str | Path | None = None,
        normalize: str = "auto",
    ) -> dict[str, Any]:
        """Run chained linear-domain astro workflow (Deconv -> Denoise -> optional StarSep)."""
        current: Any = image_or_path
        if isinstance(image_or_path, (str, Path)):
            current = load_astro_image(image_or_path)

        if do_deconv:
            kw = {"normalize": normalize, **(deconv_params or {})}
            current = self.deconv(current, **kw)
        if do_denoise:
            kw = {"normalize": normalize, **(denoise_params or {})}
            current = self.denoise(current, **kw)
        if output_path is not None:
            save_astro_image(output_path, current)

        out: dict[str, Any] = {"image": current}
        if do_starsep:
            sep = self.starsep(current, starless_path=starless_path, stars_path=stars_path, normalize=normalize)
            out.update(sep)
        return out
