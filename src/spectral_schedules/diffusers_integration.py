"""
spectral_schedules.diffusers_integration
========================================
Lightweight drop-in adapters for Hugging Face `diffusers` schedulers
(EulerDiscreteScheduler, HeunDiscreteScheduler, DPMSolverMultistepScheduler,
and Flow Matching / Rectified Flow pipelines).

Does not require `torch` or `diffusers` at import time; works with any scheduler
exposing `.set_timesteps(..., sigmas=...)` (diffusers >= 0.27).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from numpy.typing import ArrayLike

from .core import spectral_karras_sigmas, spectral_rf_timesteps


def infer_solver_order(scheduler) -> int:
    """Infer ODE solver order (`1` vs `2`) from a `diffusers` scheduler class name."""
    name = type(scheduler).__name__.lower()
    if any(tok in name for tok in ("heun", "dpm", "kdpm2", "unipc", "deis")):
        return 2
    return 1


def infer_sigma_bounds(scheduler) -> Tuple[float, Optional[float]]:
    """Extract safe `(sigma_min, sigma_max)` bounds supported by a `diffusers` scheduler."""
    smin = 1e-4
    smax = None
    if hasattr(scheduler, "sigmas") and scheduler.sigmas is not None and len(scheduler.sigmas) > 0:
        arr = np.asarray(scheduler.sigmas.detach().cpu().numpy() if hasattr(scheduler.sigmas, "detach") else scheduler.sigmas, dtype=np.float64)
        pos = arr[arr > 0]
        if len(pos) > 0:
            smin = float(np.min(pos))
            smax = float(np.max(pos))
    elif hasattr(scheduler, "alphas_cumprod") and scheduler.alphas_cumprod is not None:
        ac = np.asarray(scheduler.alphas_cumprod.detach().cpu().numpy() if hasattr(scheduler.alphas_cumprod, "detach") else scheduler.alphas_cumprod, dtype=np.float64)
        sigs = np.sqrt((1.0 - ac) / np.clip(ac, 1e-12, 1.0))
        smin = float(np.min(sigs))
        smax = float(np.max(sigs))
    return smin, smax


def get_diffusers_sigmas(
    num_inference_steps: int,
    eigvals: ArrayLike,
    order: int = 2,
    rho: Optional[float] = 7.0,
    sigma_min_floor: float = 0.029167,
    sigma_max_cap: Optional[float] = 14.614641,
) -> List[float]:
    """
    Compute a descending Python list of `num_inference_steps` sigmas (without trailing 0)
    ready to pass directly to `pipe(..., sigmas=sigmas)` or `scheduler.set_timesteps(sigmas=sigmas)`.

    Default clamps match SDXL / SD 1.5 VP latent diffusion (`[0.0292, 14.615]`).
    Pass `sigma_min_floor=0.002, sigma_max_cap=80.0` for EDM-parameterized pixel models.
    """
    sigmas = spectral_karras_sigmas(
        N=num_inference_steps,
        eigvals=eigvals,
        order=order,
        rho=rho,
        smin_floor=sigma_min_floor,
        smax_cap=sigma_max_cap,
        descending=True,
        append_zero=False,
    )
    return [float(s) for s in sigmas]


def configure_diffusers_scheduler(
    scheduler,
    num_inference_steps: int,
    eigvals: ArrayLike,
    order: Optional[int] = None,
    rho: Optional[float] = 7.0,
    device=None,
) -> List[float]:
    """
    Configure a Hugging Face `diffusers` discrete-sigma scheduler in-place using our
    zero-parameter order-matched spectral schedule.

    Example:
        >>> from spectral_schedules import estimate_spectrum_from_samples
        >>> from spectral_schedules.diffusers_integration import configure_diffusers_scheduler
        >>> eigvals, _, _ = estimate_spectrum_from_samples(ref_latents)
        >>> sigmas = configure_diffusers_scheduler(pipe.scheduler, 6, eigvals)
        >>> image = pipe(prompt, num_inference_steps=6, sigmas=sigmas).images[0]
    """
    ord_use = infer_solver_order(scheduler) if order is None else int(order)
    smin, smax = infer_sigma_bounds(scheduler)
    sigmas = get_diffusers_sigmas(
        num_inference_steps=num_inference_steps,
        eigvals=eigvals,
        order=ord_use,
        rho=rho,
        sigma_min_floor=smin,
        sigma_max_cap=smax,
    )
    kwargs = {"sigmas": sigmas}
    if device is not None:
        kwargs["device"] = device
    scheduler.set_timesteps(**kwargs)
    return sigmas


def get_rectified_flow_timesteps(
    num_inference_steps: int,
    eigvals: ArrayLike,
    free_step: bool = False,
    scale: float = 1000.0,
    rho: Optional[float] = 7.0,
) -> List[float]:
    """
    Compute descending Rectified Flow timesteps scaled by `scale` (default `1000.0`
    for SD3 / Flux / InstaFlow conventions, or `1.0` for normalized `[0, 1]` integration).
    """
    taus = spectral_rf_timesteps(
        N=num_inference_steps,
        eigvals=eigvals,
        free_step=free_step,
        rho=rho,
        descending=True,
    )
    return [float(t * scale) for t in taus]
