"""Composite Phase 3 Deconv loss: Asinh Charbonnier, gradient preservation, anti-ringing, photometry, and WST."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from openastroai.models.denoise_nafnet import asinh_stretch

from .wst import WaveletScattering2D


class DeconvCompositeLoss(nn.Module):
    """Multi-objective Phase 3 deconvolution loss preserving PSF sharpness, photometry, and weak-lensing shapes."""

    def __init__(
        self,
        *,
        asinh_scale: float = 0.05,
        w_asinh: float = 1.0,
        w_grad: float = 0.6,
        w_anti_ring: float = 1.5,
        w_phot: float = 0.4,
        w_wst: float = 0.20,
        w_low_snr_quiet: float = 0.0,
    ) -> None:
        super().__init__()
        self.asinh_scale = float(asinh_scale)
        self.w_asinh = float(w_asinh)
        self.w_grad = float(w_grad)
        self.w_anti_ring = float(w_anti_ring)
        self.w_phot = float(w_phot)
        self.w_wst = float(w_wst)
        self.w_low_snr_quiet = float(w_low_snr_quiet)

        self.wst = WaveletScattering2D(j_max=3, l_angles=4, eps=1e-12)
        triu_idx = torch.triu_indices(3, 3, offset=1)
        self.register_buffer("_triu_row", triu_idx[0], persistent=False)
        self.register_buffer("_triu_col", triu_idx[1], persistent=False)

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        star_mask: torch.Tensor,
        gal_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        p_lin = pred.float()
        t_lin = target.float()
        m_star = star_mask.float()
        m_gal = gal_mask.float()

        y_p = asinh_stretch(p_lin, self.asinh_scale)
        y_t = asinh_stretch(t_lin, self.asinh_scale)

        # 1. Weighted Asinh Charbonnier emphasizing sharp stars & resolved ObsCU galaxies
        w_pix = 1.0 + 4.0 * m_star + 5.0 * m_gal
        loss_asinh = (w_pix * torch.sqrt((y_p - y_t) ** 2 + 1e-6)).mean()

        # 2. Spatial gradient fidelity preserving PSF profiles & galaxy isophotes
        dx_p = y_p[:, :, :, 1:] - y_p[:, :, :, :-1]
        dx_t = y_t[:, :, :, 1:] - y_t[:, :, :, :-1]
        dy_p = y_p[:, :, 1:, :] - y_p[:, :, :-1, :]
        dy_t = y_t[:, :, 1:, :] - y_t[:, :, :-1, :]
        w_dx = 1.0 + 3.0 * m_star[:, :, :, 1:] + 4.0 * m_gal[:, :, :, 1:]
        w_dy = 1.0 + 3.0 * m_star[:, :, 1:, :] + 4.0 * m_gal[:, :, 1:, :]
        loss_grad = 0.5 * (
            (w_dx * (dx_p - dx_t).abs()).mean() + (w_dy * (dy_p - dy_t).abs()).mean()
        )

        # 3. Anti-ringing (no negative Gibbs undershoots + no spurious background false stars)
        m_star_dilated = F.max_pool2d(m_star, kernel_size=9, stride=1, padding=4)
        undershoot = F.relu(-p_lin).mean() + (m_star_dilated * F.relu(y_t - y_p - 0.02)).mean()
        sky = (1.0 - m_star_dilated).clamp_min(0.0) * (1.0 - m_gal).clamp_min(0.0)
        overshoot = F.relu(y_p - y_t - 0.04)
        loss_false_peak = (sky * (overshoot ** 2)).mean() + 0.5 * F.max_pool2d(
            sky * overshoot, kernel_size=15, stride=8, padding=7
        ).mean()
        loss_anti_ring = undershoot + loss_false_peak

        # 4. Aperture flux linearity in linear flux space
        ap_p = F.avg_pool2d(p_lin, kernel_size=9, stride=1, padding=4)
        ap_t = F.avg_pool2d(t_lin, kernel_size=9, stride=1, padding=4)
        loss_phot = (
            (1.0 + 3.0 * m_star + 3.0 * m_gal) * (ap_p - ap_t).abs() / (ap_t.abs() + 0.05)
        ).mean()

        # 5. Wavelet Scattering texture alignment on Asinh domain
        p_wst = self.wst(y_p)
        t_wst = self.wst(y_t)
        p_s2 = p_wst["S2"][..., self._triu_row, self._triu_col]
        t_s2 = t_wst["S2"][..., self._triu_row, self._triu_col]
        loss_wst = (
            0.25 * F.l1_loss(p_wst["S0"], t_wst["S0"])
            + F.l1_loss(p_wst["S1"], t_wst["S1"])
            + F.l1_loss(p_s2, t_s2)
        )

        total = (
            self.w_asinh * loss_asinh
            + self.w_grad * loss_grad
            + self.w_anti_ring * loss_anti_ring
            + self.w_phot * loss_phot
            + self.w_wst * loss_wst
        )
        loss_quiet_val = 0.0
        if self.w_low_snr_quiet > 0.0:
            sky_dx = sky[:, :, :, 1:] * sky[:, :, :, :-1]
            sky_dy = sky[:, :, 1:, :] * sky[:, :, :-1, :]
            sky_grad_mse = 0.5 * (
                (sky_dx * (dx_p - dx_t) ** 2).mean() + (sky_dy * (dy_p - dy_t) ** 2).mean()
            )
            speckle_pen = (sky * (F.relu(y_p - y_t - 0.015) ** 2)).mean()
            loss_quiet = speckle_pen + 0.5 * sky_grad_mse
            total = total + self.w_low_snr_quiet * loss_quiet
            loss_quiet_val = float(loss_quiet.detach().item())

        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_asinh": float(loss_asinh.detach().item()),
            "loss_grad": float(loss_grad.detach().item()),
            "loss_anti_ring": float(loss_anti_ring.detach().item()),
            "loss_phot": float(loss_phot.detach().item()),
            "loss_wst": float(loss_wst.detach().item()),
            "loss_low_snr_quiet": loss_quiet_val,
        }
        return total, metrics
