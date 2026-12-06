"""Automated scientific validation report generator for Phase 1-4 gates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _add_check(
    checks: list[dict[str, Any]],
    *,
    phase: str,
    metric: str,
    value: float | bool,
    threshold: str,
    passed: bool,
) -> None:
    checks.append(
        {
            "phase": phase,
            "metric": metric,
            "value": value,
            "threshold": threshold,
            "passed": bool(passed),
        }
    )


def generate_scientific_report(
    reports_dir: str | Path,
    output_markdown: str | Path | None = None,
    output_json: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate Phase 1-4 evaluation JSON reports and verify every scientific gate."""
    rdir = Path(reports_dir)
    checks: list[dict[str, Any]] = []

    p1_eval = _load_json_if_exists(rdir / "phase1_denoise_eval.json")
    p1_cm = _load_json_if_exists(rdir / "phase1_coreml_42mp.json")
    p2_eval = _load_json_if_exists(rdir / "phase2_starsep_eval.json")
    p2_cm = _load_json_if_exists(rdir / "phase2_coreml.json")
    p3_eval = _load_json_if_exists(rdir / "phase3_deconv_eval.json")
    p3_cm = _load_json_if_exists(rdir / "phase3_coreml.json")
    p4_exp = _load_json_if_exists(rdir / "phase4_export_summary.json")

    if p1_eval is not None:
        s = p1_eval["suite"]
        gain = float(s["psnr_gain_asinh_db"])
        bias = float(s["cal_median_signed_phot_bias_pct"])
        r2 = float(s["cal_phot_r2"])
        _add_check(checks, phase="Phase 1 (Denoise)", metric="psnr_gain_asinh_db", value=gain, threshold=">= 2.5 dB", passed=gain >= 2.5)
        _add_check(checks, phase="Phase 1 (Denoise)", metric="cal_median_signed_phot_bias_pct", value=bias, threshold="|bias| < 1.0%", passed=abs(bias) < 1.0)
        _add_check(checks, phase="Phase 1 (Denoise)", metric="cal_phot_r2", value=r2, threshold=">= 0.99", passed=r2 >= 0.99)

    if p1_cm is not None:
        sec = float(p1_cm["end_to_end_tiled_sec"])
        mae = float(p1_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 1 (CoreML 42MP)", metric="end_to_end_tiled_sec", value=sec, threshold="<= 10.0 s", passed=sec <= 10.0)
        _add_check(checks, phase="Phase 1 (CoreML 42MP)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p2_eval is not None:
        s = p2_eval["suite"]
        t = p2_eval["tiling_60mp"]
        faint = float(s["faint_star_recall_pct"])
        gal_loss = float(s["galaxy_core_false_removal_pct"])
        rev = float(s["max_reversible_residual"])
        seam = float(t["seam_mean_abs_err"])
        _add_check(checks, phase="Phase 2 (StarSep)", metric="faint_star_recall_pct", value=faint, threshold=">= 97.0%", passed=faint >= 97.0)
        _add_check(checks, phase="Phase 2 (StarSep)", metric="galaxy_core_false_removal_pct", value=gal_loss, threshold="< 1.0%", passed=gal_loss < 1.0)
        _add_check(checks, phase="Phase 2 (StarSep)", metric="max_reversible_residual", value=rev, threshold="< 1e-5", passed=rev < 1e-5)
        _add_check(checks, phase="Phase 2 (StarSep 60MP)", metric="seam_mean_abs_err", value=seam, threshold="< 1e-4", passed=seam < 1e-4)

    if p2_cm is not None:
        mae = float(p2_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 2 (CoreML)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p3_eval is not None:
        s = p3_eval["suite"]
        c = p3_eval["corner_coma"]
        t = p3_eval["tiling_60mp"]
        c_deconv = float(c["corner_ell_deconv_median"])
        c_corr = float(c["corner_ell_correct_only_median"])
        fwhm = float(s["fwhm_shrinkage_pct"])
        false_star = float(s["false_star_rate_pct"])
        gal_r = float(s["galaxy_ellipticity_pearson_r"])
        seam = float(t["seam_mean_abs_err"])
        _add_check(checks, phase="Phase 3 (Deconv)", metric="corner_ell_deconv_median", value=c_deconv, threshold="< 0.15", passed=c_deconv < 0.15)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="corner_ell_correct_only_median", value=c_corr, threshold="< 0.15", passed=c_corr < 0.15)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="fwhm_shrinkage_pct", value=fwhm, threshold=">= 35.0%", passed=fwhm >= 35.0)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="false_star_rate_pct", value=false_star, threshold="< 0.2%", passed=false_star < 0.2)
        _add_check(checks, phase="Phase 3 (Deconv)", metric="galaxy_ellipticity_pearson_r", value=gal_r, threshold=">= 0.96", passed=gal_r >= 0.96)
        _add_check(checks, phase="Phase 3 (Deconv 60MP)", metric="seam_mean_abs_err", value=seam, threshold="< 1e-4", passed=seam < 1e-4)

    if p3_cm is not None:
        mae = float(p3_cm["pytorch_vs_coreml_asinh_mae"])
        _add_check(checks, phase="Phase 3 (CoreML)", metric="pytorch_vs_coreml_asinh_mae", value=mae, threshold="< 1e-2", passed=mae < 1e-2)

    if p4_exp is not None:
        onnx_entries = p4_exp.get("onnx", {})
        if isinstance(onnx_entries, list):
            onnx_iter = [(str(item.get("task", idx)), item) for idx, item in enumerate(onnx_entries)]
        else:
            onnx_iter = list(onnx_entries.items())
        for task_name, entry in onnx_iter:
            chk_ok = bool(entry.get("onnx_checker_passed", False))
            _add_check(
                checks,
                phase=f"Phase 4 (ONNX {task_name})",
                metric="onnx_checker_passed",
                value=chk_ok,
                threshold="True",
                passed=chk_ok,
            )
            if "pytorch_vs_onnx_asinh_mae" in entry:
                mae = float(entry["pytorch_vs_onnx_asinh_mae"])
                _add_check(
                    checks,
                    phase=f"Phase 4 (ONNX {task_name})",
                    metric="pytorch_vs_onnx_asinh_mae",
                    value=mae,
                    threshold="< 1e-4",
                    passed=mae < 1e-4,
                )

    all_passed = bool(checks) and all(c["passed"] for c in checks)
    summary: dict[str, Any] = {
        "reports_dir": str(rdir),
        "n_checks": len(checks),
        "n_passed": sum(1 for c in checks if c["passed"]),
        "all_passed": all_passed,
        "checks": checks,
    }

    lines = [
        "# OpenAstroAI Scientific Validation Report",
        "",
        f"- **Summary**: `{summary['n_passed']} / {summary['n_checks']}` gates passed — **{'PASS' if all_passed else 'FAIL'}**",
        f"- **Reports Directory**: `{rdir}`",
        "",
        "| Phase / Scope | Gate Metric | Measured | Threshold | Status |",
        "| --- | --- | ---: | --- | :---: |",
    ]
    for item in checks:
        val_str = f"`{item['value']}`"
        status_str = "PASS" if item["passed"] else "FAIL"
        lines.append(
            f"| {item['phase']} | `{item['metric']}` | {val_str} | {item['threshold']} | {status_str} |"
        )
    lines.append("")
    markdown = "\n".join(lines)
    summary["markdown"] = markdown

    if output_markdown is not None:
        out_md = Path(output_markdown)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(markdown, encoding="utf-8")

    if output_json is not None:
        out_js = Path(output_json)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        payload = {k: v for k, v in summary.items() if k != "markdown"}
        out_js.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return summary
