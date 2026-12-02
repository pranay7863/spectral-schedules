"""
spectral_schedules.core
=======================
Zero-parameter, first-principles optimal sampling schedules for few-step diffusion
and Rectified Flow models, derived from the empirical data (or VAE latent) covariance
eigenvalue spectrum.

Copyright (c) 2026 Stylomo AI Technologies Private Limited (https://stylomo.com)
Author: Pranay Nitin Mane (hello@stylomo.com)
License: MIT
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray


def estimate_spectrum_from_samples(
    X: ArrayLike,
    use_dct_fullrank: bool = True,
) -> Tuple[NDArray[np.float64], float, int]:
    """
    Estimate full-rank empirical covariance eigenvalues from a sample batch `X` of shape:
      - `(K, C, H, W)` for 2D images or VAE latents,
      - `(K, C, T, H, W)` for spatiotemporal video tensors, or
      - `(K, d)` for generic vector data.

    For spatial/spatiotemporal tensors with `K < d` (the typical self-calibrated regime,
    e.g., `K = 32..512` generated samples in `d = 3,072..65,536` dimensions), naive sample
    SVD suffers severe Marchenko-Pastur rank truncation (zeroing out `d - K` eigenvalues).
    Applying exact `C x C` channel PCA followed by orthonormal spatial/spatiotemporal DCT
    yields an unbiased, full-rank, trace-preserving estimate of all `d` eigenvalues in
    `O(K d log d)` time (`< 0.1s` CPU), matching exact 50,000-image CIFAR-10 PCA boundaries
    to `< 1%` on `sigma_1`.

    Args:
        X: Sample batch array (or PyTorch tensor converted via `.detach().cpu().numpy()`).
        use_dct_fullrank: If True and `X` has 4 or 5 dims, use Channel-PCA + Spatial DCT.

    Returns:
        eigvals: Descending 1D float64 array of positive eigenvalues.
        total_trace: Unbiased total variance `tr(Sigma) = sum(eigvals)`.
        d: Ambient flattened dimension per sample.
    """
    if hasattr(X, "detach"):
        X = X.detach().cpu().numpy()
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim < 2:
        raise ValueError(f"Expected X with at least 2 dimensions (K, ...), got shape {arr.shape}")
    K = arr.shape[0]
    if K < 4:
        raise ValueError(f"Need at least 4 samples to estimate covariance spectrum, got K={K}")

    if use_dct_fullrank and arr.ndim in (4, 5):
        from scipy.fft import dctn

        arr_c = arr - np.mean(arr, axis=0, keepdims=True)
        C = arr_c.shape[1]
        spatial_axes = tuple(range(2, arr_c.ndim))

        # Exact C x C channel-wise decorrelation across all spatial/temporal locations
        ch_mat = np.moveaxis(arr_c, 1, 0).reshape(C, -1)
        cov_c = (ch_mat @ ch_mat.T) / max(ch_mat.shape[1] - 1, 1)
        _, evecs_c = np.linalg.eigh(0.5 * (cov_c + cov_c.T))

        # Rotate channels into orthonormal channel eigenbasis (preserves Frobenius energy)
        rot = np.tensordot(arr_c, evecs_c, axes=([1], [0]))  # (K, ..., C)
        rot = np.moveaxis(rot, -1, 1)  # (K, C, H, W[, T])

        # Exact orthonormal multidimensional DCT -> full-rank variance per eigenmode
        freq = dctn(rot, axes=spatial_axes, norm="ortho").reshape(K, -1)
        eigvals = np.sort(np.var(freq, axis=0, ddof=1))[::-1]

        # Capture any non-stationary global top mode (e.g. centered faces in FFHQ)
        flat = arr_c.reshape(K, -1)
        s0 = float(np.linalg.svd(flat, full_matrices=False, compute_uv=False)[0])
        lam1_svd = (s0 ** 2) / (K - 1.0)
        if lam1_svd > eigvals[0]:
            eigvals[0] = lam1_svd

        eigvals = eigvals[eigvals > 1e-12]
        return eigvals, float(np.sum(eigvals)), int(flat.shape[1])

    X_flat = arr.reshape(K, -1)
    d = int(X_flat.shape[1])
    Xc = X_flat - np.mean(X_flat, axis=0, keepdims=True)
    svals = np.linalg.svd(Xc, full_matrices=False, compute_uv=False)
    eigvals = (svals ** 2) / (K - 1.0)
    eigvals = eigvals[eigvals > 1e-12]
    return eigvals, float(np.sum(eigvals)), d


def estimate_energy_gamma(eigvals: ArrayLike, energy_cutoff: float = 0.85) -> float:
    """
    Estimate the power-law decay exponent `gamma` (`lambda_j ~ j^{-gamma}`) across the
    energy-bearing spectral band from `j = 1` up to `energy_cutoff` of total `W_2^2` trace.
    """
    lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
    lams = lams[lams > 1e-12]
    if len(lams) < 2:
        raise ValueError("Need at least 2 positive eigenvalues to fit spectral decay gamma.")
    cum = np.cumsum(lams) / float(np.sum(lams))
    k_end = int(np.searchsorted(cum, energy_cutoff)) + 1
    k_end = max(min(k_end, len(lams)), min(20, len(lams)))
    idx = np.arange(1, k_end + 1, dtype=np.float64)
    slope, _ = np.polyfit(np.log(idx), np.log(lams[:k_end]), 1)
    return float(-slope)


def theoretical_beta_star(order: int, metric_p: float, gamma: float) -> float:
    """
    Theorem 4 closed-form optimal continuum step-density exponent `beta*(q, p, gamma)`:
        beta*(q, p, gamma) = 1 + 2 / ((2q + 1) * gamma) - 2p / (2q + 1)

    Args:
        order: ODE solver order `q` (`1` for Euler/DDIM/RF, `2` for pure Heun).
        metric_p: Metric weight exponent (`1` for W_2^2 / FID, `0` for KL divergence).
        gamma: Spectral power-law decay exponent (`lambda_j ~ j^{-gamma}`).
    """
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return 1.0 + 2.0 / ((2.0 * order + 1.0) * gamma) - (2.0 * metric_p) / (2.0 * order + 1.0)


def theoretical_rho_star(order: int, metric_p: float, gamma: float) -> float:
    """
    Theorem 4 closed-form optimal Karras schedule exponent `rho*(q, p, gamma)`:
        rho*(q, p, gamma) = (2q + 1) * gamma / (2 * (p * gamma - 1))

    Note: For W_2^2/FID (`p = 1`, `gamma > 1`), `rho* > 0` (predicting `6.87` on CIFAR-10,
    deriving Karras et al.'s `rho = 7` from first principles). For KL (`p = 0`), `rho* < 0`.
    """
    denom = 2.0 * (metric_p * gamma - 1.0)
    if abs(denom) < 1e-12:
        return math.copysign(math.inf, (2.0 * order + 1.0) * gamma)
    return ((2.0 * order + 1.0) * gamma) / denom


def heun_transfer_factor(lam: ArrayLike, sigma_b: float, sigma_a: float) -> NDArray[np.float64]:
    """
    Theorem 2 exact trigonometric relative transfer factor for one 2nd-order EDM Heun step
    from `sigma_b` down to `sigma_a` (`sigma_b > sigma_a >= 0`) on eigenmode variance `lam`:
        rho_Heun(theta_b, theta_a) = cos(Delta)*(1 + 0.5*sin^2(Delta)) + 0.5*tan(theta_b)*sin^3(Delta)

    Computed using cancellation-free `arctan2` and exact `sigma_b / sqrt(lam)` for machine precision.
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    s_lam = np.sqrt(lam_arr)
    delta = np.arctan2(s_lam * (sigma_b - sigma_a), lam_arr + sigma_b * sigma_a)
    sin_d = np.sin(delta)
    cos_d = np.cos(delta)
    tan_b = sigma_b / s_lam
    return cos_d * (1.0 + 0.5 * sin_d ** 2) + 0.5 * tan_b * (sin_d ** 3)


def karras_grid(
    N: int,
    rho: float = 7.0,
    sigma_min: float = 0.002,
    sigma_max: float = 80.0,
    descending: bool = True,
) -> NDArray[np.float64]:
    """Standard Karras et al. (2022) Eq. 5 power-law noise schedule."""
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if N == 1:
        return np.array([float(sigma_max)], dtype=np.float64)
    i = np.arange(N, dtype=np.float64)
    desc = (
        sigma_max ** (1.0 / rho)
        + (i / (N - 1.0)) * (sigma_min ** (1.0 / rho) - sigma_max ** (1.0 / rho))
    ) ** rho
    return desc if descending else desc[::-1]


def spectral_karras_sigmas(
    N: int,
    eigvals: ArrayLike,
    order: int = 2,
    rho: Optional[float] = 7.0,
    smin_floor: float = 1e-4,
    smax_cap: Optional[float] = None,
    descending: bool = True,
    append_zero: bool = False,
    return_meta: bool = False,
) -> Union[NDArray[np.float64], Tuple[NDArray[np.float64], Dict[str, float]]]:
    """
    Zero-parameter, order-matched N-dependent Spectral Karras noise schedule.

    Computes closed-form boundaries from the empirical covariance eigenvalues `eigvals`:
        sigma_N = sqrt(lam_1) * (2 / pi) * w_1^{1/4} * (N + 1)^{3/4}
        E_tail(sigma_1) = (1 / (N + 1)) * (pi^2 / (8 * (N + 1)))^{2 * order}

    Args:
        N: Number of sampling steps (`N >= 2`).
        eigvals: 1D array of positive covariance eigenvalues (e.g. from `estimate_spectrum_from_samples`).
        order: ODE solver order `q`: `1` for Euler / DDIM / RF, `2` for EDM Heun / DPM-Solver++ 2M.
        rho: Karras exponent. Default `7.0` (derived by Theorem 4 for natural images); pass `None`
             to compute `rho*(order, 1, gamma_85)` automatically from the energy-bearing spectral band.
        smin_floor: Lower safety clamp for `sigma_1` (e.g., network's `sigma_min`).
        smax_cap: Optional upper safety clamp for `sigma_N` (e.g., network's trained `sigma_max`).
        descending: If True (default), return `[sigma_N, ..., sigma_1]` (EDM / diffusers convention);
                    if False, return ascending `[sigma_1, ..., sigma_N]`.
        append_zero: If True (and `descending=True`), append terminal `0.0` (length `N + 1`).
        return_meta: If True, return `(sigmas, metadata_dict)`.

    Returns:
        1D float64 numpy array of sigmas (and optionally metadata dict).
    """
    if N < 2:
        raise ValueError(f"spectral_karras_sigmas requires N >= 2, got N={N}")
    if order not in (1, 2):
        raise ValueError(f"order must be 1 (Euler/DDIM/RF) or 2 (Heun/DPM++ 2M), got {order}")

    lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
    lams = lams[lams > 1e-12]
    if len(lams) == 0:
        raise ValueError("eigvals must contain at least one positive value.")

    tr = float(np.sum(lams))
    lam1 = float(lams[0])
    w1 = lam1 / tr

    # 1. Zero-parameter top boundary sigma_N (balances mode-1 prior truncation)
    sigma_N = math.sqrt(lam1) * (2.0 / math.pi) * (w1 ** 0.25) * ((N + 1.0) ** 0.75)
    if smax_cap is not None:
        sigma_N = min(sigma_N, float(smax_cap))

    # 2. Zero-parameter order-matched bottom boundary sigma_1 (balances final Euler tail)
    target_err = (((math.pi ** 2) / (8.0 * (N + 1.0))) ** (2 * order)) / (N + 1.0)
    lo = max(1e-7, 1e-4 * math.sqrt(float(lams[-1])))
    hi = sigma_N * 0.5
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        err_mid = float(np.sum(lams * ((1.0 - np.sqrt(lams / (lams + mid ** 2))) ** 2)) / tr)
        if err_mid < target_err:
            lo = mid
        else:
            hi = mid
    sigma_1 = max(float(smin_floor), math.sqrt(lo * hi))
    if sigma_1 >= sigma_N * 0.9:
        sigma_1 = sigma_N * 0.1

    # 3. Interior Karras exponent rho
    if rho is None:
        gamma = estimate_energy_gamma(lams, energy_cutoff=0.85)
        if gamma > 1.05:
            rho_use = float(np.clip(theoretical_rho_star(order, 1.0, gamma), 2.5, 12.0))
        else:
            rho_use = 7.0
    else:
        rho_use = float(rho)

    sigmas = karras_grid(N, rho=rho_use, sigma_min=sigma_1, sigma_max=sigma_N, descending=descending)
    if append_zero:
        sigmas = np.concatenate([sigmas, [0.0]]) if descending else np.concatenate([[0.0], sigmas])

    if return_meta:
        meta = {
            "N": float(N),
            "order": float(order),
            "rho": rho_use,
            "sigma_1": float(sigma_1),
            "sigma_N": float(sigma_N),
            "sqrt_lam1": math.sqrt(lam1),
            "w1": w1,
            "sigma_data_est": math.sqrt(tr / len(lams)),
        }
        return sigmas, meta
    return sigmas


def spectral_rf_timesteps(
    N: int,
    eigvals: ArrayLike,
    free_step: bool = False,
    rho: Optional[float] = 7.0,
    descending: bool = True,
) -> NDArray[np.float64]:
    """
    Spectral Rectified Flow / linear Flow Matching timesteps `t` in `(0, 1]`.

    Under `x_t = (1 - t) x_0 + t z`, the effective noise-to-signal ratio is
    `sigma(t) = t / (1 - t)`, with inverse bijection `t = sigma / (1 + sigma)`.

    - `free_step=False` (default, standard `t_N = 1` trajectory):
        Returns `[1.0, t_{N-1}, ..., t_1]` matching the `t = 1` teacher ODE trajectory
        while placing the `N - 1` interior steps spectrally (beats Uniform and SD3 Shift
        at `N = 2, 4, 6`).
    - `free_step=True` (Theorem 1' 1-Free-Step finite-start schedule):
        Returns `N` positive timesteps `[t_N^*, ..., t_1^*]` with finite `t_N^* < 1`.
        Initialize `x_{t_N^*} ~ N(0, (t_N^*)^2 I)` (or standard `N(0, I)` scaled by `t_N^*`)
        to recover one full free step across all eigenmodes (highest prompt CLIP across
        all `N = 2..8` on InstaFlow 2-RF).
    """
    if N < 1:
        raise ValueError(f"N must be >= 1, got {N}")
    if free_step:
        if N == 1:
            lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
            tr = float(np.sum(lams))
            w1 = float(lams[0]) / tr
            sig = math.sqrt(float(lams[0])) * (2.0 / math.pi) * (w1 ** 0.25) * (2.0 ** 0.75)
            return np.array([sig / (1.0 + sig)], dtype=np.float64)
        sigs = spectral_karras_sigmas(N, eigvals, order=1, rho=rho, descending=descending)
        return sigs / (1.0 + sigs)

    if N == 1:
        return np.array([1.0], dtype=np.float64)
    if N == 2:
        lams = np.sort(np.asarray(eigvals, dtype=np.float64))[::-1]
        tr = float(np.sum(lams))
        w1 = float(lams[0]) / tr
        sig = math.sqrt(float(lams[0])) * (2.0 / math.pi) * (w1 ** 0.25) * (2.0 ** 0.75)
        t_in = np.array([sig / (1.0 + sig)], dtype=np.float64)
        return np.concatenate([[1.0], t_in]) if descending else np.concatenate([t_in, [1.0]])
    sigs_in = spectral_karras_sigmas(N - 1, eigvals, order=1, rho=rho, descending=descending)
    ts_in = sigs_in / (1.0 + sigs_in)
    return np.concatenate([[1.0], ts_in]) if descending else np.concatenate([ts_in, [1.0]])


def dpmpp_2m_step_edm(
    x,
    denoised_cur,
    denoised_prev,
    t_cur: float,
    t_next: float,
    t_prev: Optional[float] = None,
):
    """
    Exact DPM-Solver++ (2M) update in EDM sigma parameterization (Lu et al. 2022, Alg. 2,
    half-log-SNR `lambda = -ln(sigma)`, data-prediction parameterization).
    Works identically with NumPy arrays and PyTorch tensors.
    """
    ratio = float(t_next) / float(t_cur)
    if t_prev is None or float(t_next) == 0.0:
        return ratio * x + (1.0 - ratio) * denoised_cur
    h_cur = math.log(float(t_cur)) - math.log(float(t_next))
    h_prev = math.log(float(t_prev)) - math.log(float(t_cur))
    r_i = h_prev / max(h_cur, 1e-12)
    d_hat = (1.0 + 1.0 / (2.0 * r_i)) * denoised_cur - (1.0 / (2.0 * r_i)) * denoised_prev
    return ratio * x + (1.0 - ratio) * d_hat
