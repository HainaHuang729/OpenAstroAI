"""Local-first artifact SHA-256 manifest builder (zero external platform lock-in)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .onnx_export import TASK_SPECS

_CANONICAL_FILES: dict[str, dict[str, str]] = {
    "denoise": {
        "pytorch": "denoise_nafnet_phase1.pt",
        "onnx": "AstroDenoiseNAFNet_fp32.onnx",
        "coreml": "AstroDenoiseNAFNet_fp16.mlpackage",
    },
    "starsep": {
        "pytorch": "starsep_nafnet_phase2.pt",
        "onnx": "AstroStarSepNet_fp32.onnx",
        "coreml": "AstroStarSepNet_fp16.mlpackage",
    },
    "deconv": {
        "pytorch": "deconv_nafnet_phase3.pt",
        "onnx": "AstroDeconvNAFNet_fp32.onnx",
        "coreml": "AstroDeconvNAFNet_fp16.mlpackage",
    },
}


def compute_sha256(path: str | Path) -> str:
    """Compute deterministic SHA-256 hex digest for a file or `.mlpackage` directory bundle."""
    target = Path(path)
    hasher = hashlib.sha256()
    if target.is_file():
        with target.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                hasher.update(chunk)
        return hasher.hexdigest()
    if target.is_dir():
        files = sorted(p for p in target.rglob("*") if p.is_file())
        for fp in files:
            rel = fp.relative_to(target).as_posix().encode("utf-8")
            hasher.update(rel)
            hasher.update(b"\0")
            with fp.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
        return hasher.hexdigest()
    raise FileNotFoundError(f"Artifact path does not exist: {target}")


def _bundle_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    if path.is_dir():
        return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return 0


def _find_task_artifact(artifacts_dir: Path, task: str, fmt: str) -> Path | None:
    canonical = artifacts_dir / _CANONICAL_FILES[task][fmt]
    if canonical.exists():
        return canonical

    ext_map = {"pytorch": ".pt", "onnx": ".onnx", "coreml": ".mlpackage"}
    suffix = ext_map[fmt]
    candidates = sorted(
        p for p in artifacts_dir.iterdir()
        if p.name.lower().endswith(suffix) and task in p.name.lower()
    )
    return candidates[0] if candidates else None


def build_release_manifest(
    artifacts_dir: str | Path,
    *,
    output_path: str | Path | None = None,
    version: str = "1.1.0",
    release_base_url: str | None = None,
) -> dict[str, Any]:
    """Build a SHA-256 verified local (or GitHub Releases) artifact manifest."""
    root = Path(artifacts_dir)
    if not root.exists():
        raise FileNotFoundError(f"Artifacts directory not found: {root}")

    models_manifest: dict[str, Any] = {}
    for task, spec in TASK_SPECS.items():
        formats: dict[str, Any] = {}
        for fmt in ("pytorch", "onnx", "coreml"):
            artifact = _find_task_artifact(root, task, fmt)
            if artifact is None:
                continue
            size_bytes = _bundle_size_bytes(artifact)
            precision = "fp16" if fmt == "coreml" else "fp32"
            entry: dict[str, Any] = {
                "path": artifact.name,
                "format": fmt,
                "precision": precision,
                "size_bytes": size_bytes,
                "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
                "sha256": compute_sha256(artifact),
                "recommended_tiling": dict(
                    spec["coreml_tiling"] if fmt == "coreml" else spec["default_tiling"]
                ),
            }
            if release_base_url:
                base = release_base_url.rstrip("/")
                entry["url"] = f"{base}/{artifact.name}"
            formats[fmt] = entry

        if formats:
            models_manifest[task] = {
                "architecture": spec["model_name"],
                "inputs": list(spec["input_names"]),
                "outputs": list(spec["output_names"]),
                "cond_dim": int(spec["cond_dim"]),
                "multiple_of": 16,
                "domain": "linear_32bit_float_asinh",
                "artifacts": formats,
            }

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "engine": "OpenAstroAI",
        "version": version,
        "distribution": "github_releases" if release_base_url else "local",
        "artifacts_dir": str(root),
        "models": models_manifest,
    }
    if release_base_url:
        manifest["release_base_url"] = release_base_url.rstrip("/")

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest
