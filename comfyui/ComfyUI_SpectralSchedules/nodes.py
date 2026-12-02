"""
ComfyUI_SpectralSchedules — Custom ComfyUI Nodes
================================================
Drop-in zero-parameter, order-matched Spectral Sampling Schedulers for ComfyUI
(SDXL, SD 1.5, Flux, SD3, Wan/Video, and custom LoRAs).

Developed by Stylomo AI Technologies Private Limited (https://stylomo.com)
Author: Pranay Nitin Mane (hello@stylomo.com)
License: MIT

Works seamlessly whether `spectral-schedules` is pip-installed or copied standalone
into `ComfyUI/custom_nodes/ComfyUI_SpectralSchedules/`.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # Allows non-torch environments to inspect schemas cleanly
    torch = None

# Try importing installed `spectral_schedules`; fall back to built-in minimal copy if standalone
try:
    from spectral_schedules import (
        estimate_energy_gamma,
        estimate_spectrum_from_samples,
        get_preset_spectrum,
        list_presets,
        spectral_karras_sigmas,
        spectral_rf_timesteps,
    )
except ImportError:
    from scipy.fft import dctn

    _STANDALONE_PRESETS = {
        "sdxl_1024": (4 * 128 * 128, 0.7595, 70.062, 1.250, 0.029167, 14.614641),
        "sd15_rf_512": (4 * 64 * 64, 0.8804, 30.562, 1.250, 1e-4, None),
        "flux_1024_prior": (16 * 128 * 128, 1.000, 110.0, 1.250, 1e-4, None),
        "cifar10_32": (3 * 32 * 32, 0.5226, 14.543, 1.269, 0.002, 80.0),
        "ffhq_64": (3 * 64 * 64, 0.5189, 26.048, 1.249, 0.002, 80.0),
        "imagenet_64": (3 * 64 * 64, 0.5421, 28.451, 1.236, 0.002, 80.0),
    }

    def list_presets():
        return tuple(_STANDALONE_PRESETS.keys())

    def get_preset_spectrum(preset_name: str):
        d, sdata, slam1, gamma, smin, smax = _STANDALONE_PRESETS[preset_name]
        tr = float(d) * (sdata ** 2)
        lam1 = slam1 ** 2
        idx = np.arange(2, d + 1, dtype=np.float64)
        tail = idx ** (-gamma)
        tail *= (tr - lam1) / float(np.sum(tail))
        eigs = np.sort(np.concatenate([[lam1], tail]))[::-1]

        class _P:
            smin_floor = smin
            smax_cap = smax

        return eigs, _P()

    def estimate_spectrum_from_samples(X, use_dct_fullrank=True):
        if hasattr(X, "detach"):
            X = X.detach().cpu().numpy()
        arr = np.asarray(X, dtype=np.float64)
        K = arr.shape[0]
        if K < 4:
            raise ValueError(f"Need at least 4 samples in LATENT batch to self-calibrate, got K={K}")
        arr_c = arr - np.mean(arr, axis=0, keepdims=True)
        C = arr_c.shape[1]
        spatial_axes = tuple(range(2, arr_c.ndim))
        ch_mat = np.moveaxis(arr_c, 1, 0).reshape(C, -1)
        cov_c = (ch_mat @ ch_mat.T) / max(ch_mat.shape[1] - 1, 1)
        _, evecs_c = np.linalg.eigh(0.5 * (cov_c + cov_c.T))
        rot = np.moveaxis(np.tensordot(arr_c, evecs_c, axes=([1], [0])), -1, 1)
        freq = dctn(rot, axes=spatial_axes, norm="ortho").reshape(K, -1)
        eigvals = np.sort(np.var(freq, axis=0, ddof=1))[::-1]
        flat = arr_c.reshape(K, -1)
        s0 = float(np.linalg.svd(flat, full_matrices=False, compute_uv=False)[0])
        lam1_svd = (s0 ** 2) / (K - 1.0)
        if lam1_svd > eigvals[0]:
            eigvals[0] = lam1_svd
        eigvals = eigvals[eigvals > 1e-12]
        return eigvals, float(np.sum(eigvals)), int(flat.shape[1])

    def estimate_energy_gamma(eigvals, energy_cutoff=0.85):
        lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
        cum = np.cumsum(lams) / float(np.sum(lams))
        k_end = max(min(int(np.searchsorted(cum, energy_cutoff)) + 1, len(lams)), min(20, len(lams)))
        idx = np.arange(1, k_end + 1, dtype=np.float64)
        return float(-np.polyfit(np.log(idx), np.log(lams[:k_end]), 1)[0])

    def spectral_karras_sigmas(N, eigvals, order=2, rho=7.0, smin_floor=1e-4, smax_cap=None, descending=True, append_zero=False):
        lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
        lams = lams[lams > 1e-12]
        tr = float(np.sum(lams))
        lam1 = float(lams[0])
        w1 = lam1 / tr
        sigma_N = math.sqrt(lam1) * (2.0 / math.pi) * (w1 ** 0.25) * ((N + 1.0) ** 0.75)
        if smax_cap is not None:
            sigma_N = min(sigma_N, float(smax_cap))
        target_err = (((math.pi ** 2) / (8.0 * (N + 1.0))) ** (2 * order)) / (N + 1.0)
        lo, hi = max(1e-7, 1e-4 * math.sqrt(float(lams[-1]))), sigma_N * 0.5
        for _ in range(60):
            mid = math.sqrt(lo * hi)
            err = float(np.sum(lams * ((1.0 - np.sqrt(lams / (lams + mid ** 2))) ** 2)) / tr)
            if err < target_err:
                lo = mid
            else:
                hi = mid
        sigma_1 = max(float(smin_floor), math.sqrt(lo * hi))
        if sigma_1 >= sigma_N * 0.9:
            sigma_1 = sigma_N * 0.1
        if rho is None:
            g = estimate_energy_gamma(lams)
            rho_use = float(np.clip(((2 * order + 1) * g) / (2.0 * (g - 1.0)), 2.5, 12.0)) if g > 1.05 else 7.0
        else:
            rho_use = float(rho)
        i = np.arange(N, dtype=np.float64)
        desc = (sigma_N ** (1.0 / rho_use) + (i / (N - 1.0)) * (sigma_1 ** (1.0 / rho_use) - sigma_N ** (1.0 / rho_use))) ** rho_use
        out = desc if descending else desc[::-1]
        return np.concatenate([out, [0.0]]) if (append_zero and descending) else out

    def spectral_rf_timesteps(N, eigvals, free_step=False, rho=7.0, descending=True):
        if free_step:
            sigs = spectral_karras_sigmas(N, eigvals, order=1, rho=rho, descending=descending)
            return sigs / (1.0 + sigs)
        if N <= 1:
            return np.array([1.0], dtype=np.float64)
        if N == 2:
            lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
            tr = float(np.sum(lams))
            w1 = float(lams[0]) / tr
            sig = math.sqrt(float(lams[0])) * (2.0 / math.pi) * (w1 ** 0.25) * (2.0 ** 0.75)
            return np.array([1.0, sig / (1.0 + sig)], dtype=np.float64)
        sigs = spectral_karras_sigmas(N - 1, eigvals, order=1, rho=rho, descending=descending)
        return np.concatenate([[1.0], sigs / (1.0 + sigs)])


def _extract_model_sigma_bounds(model: Any, default_min: float, default_max: Optional[float]) -> Tuple[float, Optional[float]]:
    """Safely inspect ComfyUI ModelPatcher's `model_sampling` object for sigma_min / sigma_max."""
    if model is None:
        return default_min, default_max
    try:
        ms = model.get_model_object("model_sampling") if hasattr(model, "get_model_object") else getattr(model, "model_sampling", None)
        if ms is not None:
            smin = float(ms.sigma_min.item() if hasattr(ms.sigma_min, "item") else ms.sigma_min)
            smax = float(ms.sigma_max.item() if hasattr(ms.sigma_max, "item") else ms.sigma_max)
            if math.isfinite(smin) and math.isfinite(smax) and smax > smin > 0:
                return smin, smax
    except Exception:
        pass
    return default_min, default_max


def _to_sigmas_tensor(arr: np.ndarray):
    """Return a 1D float32 torch.Tensor (standard ComfyUI SIGMAS type) or float32 numpy fallback."""
    out = np.asarray(arr, dtype=np.float32)
    if torch is not None:
        return torch.from_numpy(out).float()
    return out


class SpectralSpectrumCalibrator:
    """
    Self-calibrate a full-rank covariance spectrum directly from a ComfyUI LATENT batch
    (zero training data, <0.1s CPU) using Channel-PCA + Spatial/Spatiotemporal DCT.
    Connect to `SpectralKarrasScheduler` or `SpectralRectifiedFlowScheduler`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
            }
        }

    RETURN_TYPES = ("SPECTRAL_SPECTRUM", "STRING")
    RETURN_NAMES = ("spectrum", "summary")
    FUNCTION = "calibrate"
    CATEGORY = "sampling/custom_sampling/sigmas"

    def calibrate(self, latent: Dict[str, Any]):
        samples = latent["samples"]
        eigvals, tr, d = estimate_spectrum_from_samples(samples, use_dct_fullrank=True)
        gamma85 = estimate_energy_gamma(eigvals)
        sdata = math.sqrt(tr / d)
        slam1 = math.sqrt(float(eigvals[0]))
        w1 = float(eigvals[0]) / tr
        summary = (
            f"Self-calibrated K={samples.shape[0]} latents (d={d}): "
            f"sigma_data={sdata:.4f}, sqrt(lam1)={slam1:.2f}, w1={w1:.3f}, gamma85={gamma85:.3f}"
        )
        return ({"eigvals": eigvals, "d": d, "sigma_data": sdata, "sqrt_lam1": slam1, "gamma85": gamma85}, summary)


class SpectralKarrasScheduler:
    """
    Zero-parameter, order-matched N-dependent Spectral Karras Scheduler for ComfyUI.
    Eliminates few-step Heun/DPM++ overshoot and outperforms Karras/AYS on SDXL & EDM models.
    Wire `SIGMAS` directly into `SamplerCustom` or `SamplerCustomAdvanced`.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "steps": ("INT", {"default": 6, "min": 2, "max": 200, "step": 1}),
                "solver_order": (["2nd-order (Heun / DPM++ 2M)", "1st-order (Euler / DDIM)"],),
                "preset": (list(list_presets()), {"default": "sdxl_1024"}),
                "rho_mode": (["Fixed 7.0 (Natural Image)", "Auto Theorem 4"],),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "spectrum": ("SPECTRAL_SPECTRUM",),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "sampling/custom_sampling/sigmas"

    def get_sigmas(
        self,
        model: Any,
        steps: int,
        solver_order: str,
        preset: str = "sdxl_1024",
        rho_mode: str = "Fixed 7.0 (Natural Image)",
        denoise: float = 1.0,
        spectrum: Optional[Dict[str, Any]] = None,
    ):
        if denoise <= 0.0:
            return (_to_sigmas_tensor(np.zeros((0,), dtype=np.float32)),)

        order = 2 if solver_order.startswith("2nd") else 1
        rho = None if rho_mode.startswith("Auto") else 7.0

        if spectrum is not None and "eigvals" in spectrum:
            eigvals = spectrum["eigvals"]
            def_min, def_max = 0.002, None
        else:
            eigvals, pr = get_preset_spectrum(preset)
            def_min, def_max = pr.smin_floor, pr.smax_cap

        smin, smax = _extract_model_sigma_bounds(model, def_min, def_max)

        # Standard ComfyUI denoise slicing for img2img / inpainting
        if denoise < 1.0:
            total_steps = max(steps, int(round(steps / denoise)))
            full = spectral_karras_sigmas(
                N=total_steps,
                eigvals=eigvals,
                order=order,
                rho=rho,
                smin_floor=smin,
                smax_cap=smax,
                descending=True,
                append_zero=True,
            )
            sigmas = full[-(steps + 1):]
        else:
            sigmas = spectral_karras_sigmas(
                N=steps,
                eigvals=eigvals,
                order=order,
                rho=rho,
                smin_floor=smin,
                smax_cap=smax,
                descending=True,
                append_zero=True,
            )

        return (_to_sigmas_tensor(sigmas),)


class SpectralRectifiedFlowScheduler:
    """
    Zero-parameter Spectral Scheduler for Rectified Flow / Flow Matching models in ComfyUI
    (Flux, SD3, AuraFlow, InstaFlow). Supports both standard tau_N = 1.0 and Theorem 1'
    1-Free-Step finite-start schedules.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "steps": ("INT", {"default": 6, "min": 1, "max": 200, "step": 1}),
                "preset": (list(list_presets()), {"default": "flux_1024_prior"}),
                "start_mode": (["Standard (tau_N = 1.0, seed-matched)", "Theorem 1' Free-Step (tau_N* < 1.0, max CLIP)"],),
                "denoise": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
            },
            "optional": {
                "spectrum": ("SPECTRAL_SPECTRUM",),
            },
        }

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "get_sigmas"
    CATEGORY = "sampling/custom_sampling/sigmas"

    def get_sigmas(
        self,
        steps: int,
        preset: str = "flux_1024_prior",
        start_mode: str = "Standard (tau_N = 1.0, seed-matched)",
        denoise: float = 1.0,
        spectrum: Optional[Dict[str, Any]] = None,
    ):
        if denoise <= 0.0:
            return (_to_sigmas_tensor(np.zeros((0,), dtype=np.float32)),)

        free_step = start_mode.startswith("Theorem 1")
        if spectrum is not None and "eigvals" in spectrum:
            eigvals = spectrum["eigvals"]
        else:
            eigvals, _ = get_preset_spectrum(preset)

        if denoise < 1.0:
            total_steps = max(steps, int(round(steps / denoise)))
            taus = spectral_rf_timesteps(total_steps, eigvals, free_step=free_step, descending=True)
            full = np.concatenate([taus, [0.0]])
            sigmas = full[-(steps + 1):]
        else:
            taus = spectral_rf_timesteps(steps, eigvals, free_step=free_step, descending=True)
            sigmas = np.concatenate([taus, [0.0]])

        return (_to_sigmas_tensor(sigmas),)


NODE_CLASS_MAPPINGS = {
    "SpectralSpectrumCalibrator": SpectralSpectrumCalibrator,
    "SpectralKarrasScheduler": SpectralKarrasScheduler,
    "SpectralRectifiedFlowScheduler": SpectralRectifiedFlowScheduler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SpectralSpectrumCalibrator": "Spectral Spectrum Calibrator (Zero-Data)",
    "SpectralKarrasScheduler": "Spectral Karras Scheduler (Diffusion)",
    "SpectralRectifiedFlowScheduler": "Spectral Rectified Flow Scheduler (Flux / SD3)",
}
