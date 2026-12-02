"""
quickstart_self_calibrated.py
=============================
Offline CPU quickstart demonstrating zero-data full-rank Channel-PCA + Spatial-DCT
self-calibration on a synthetic natural-image power-law batch (no GPU or downloads required).
"""

import time
import numpy as np
from scipy.fft import idctn

from spectral_schedules import (
    estimate_energy_gamma,
    estimate_spectrum_from_samples,
    spectral_karras_sigmas,
    spectral_rf_timesteps,
    theoretical_rho_star,
)


def make_natural_image_batch(K=128, C=3, H=32, W=32, gamma=1.28, seed=0):
    """Synthesize a power-law anisotropic image batch resembling CIFAR-10 statistics."""
    rng = np.random.default_rng(seed)
    d = C * H * W
    lams = np.arange(1, d + 1, dtype=np.float64) ** (-gamma)
    lams *= (0.5 ** 2) * d / np.sum(lams)  # normalize to EDM sigma_data = 0.5
    coeffs = rng.standard_normal((K, d)) * np.sqrt(lams)[None, :]
    imgs = idctn(coeffs.reshape(K, C, H, W), axes=(2, 3), norm="ortho")
    return imgs, lams


def main():
    imgs, true_lams = make_natural_image_batch(K=256)
    t0 = time.perf_counter()
    eigvals, tr, d = estimate_spectrum_from_samples(imgs)
    dt = (time.perf_counter() - t0) * 1000.0

    gamma_hat = estimate_energy_gamma(eigvals)
    rho_euler = theoretical_rho_star(order=1, metric_p=1.0, gamma=gamma_hat)

    print(f"Self-calibrated {imgs.shape} (d={d}) in {dt:.1f} ms")
    print(f"  sigma_data = {np.sqrt(tr / d):.4f} (true 0.5000)")
    print(f"  sqrt(lam1) = {np.sqrt(eigvals[0]):.3f} (true {np.sqrt(true_lams[0]):.3f})")
    print(f"  gamma_85   = {gamma_hat:.3f} -> Theorem 4 rho*_Euler = {rho_euler:.2f}\n")

    for N in (4, 6, 8):
        sig_heun = spectral_karras_sigmas(N, eigvals, order=2, descending=True)
        sig_euler = spectral_karras_sigmas(N, eigvals, order=1, descending=True)
        rf_t1 = spectral_rf_timesteps(N, eigvals, free_step=False)
        rf_free = spectral_rf_timesteps(N, eigvals, free_step=True)
        print(f"N = {N}:")
        print(f"  Heun  (q=2) sigmas : {np.round(sig_heun, 4)}")
        print(f"  Euler (q=1) sigmas : {np.round(sig_euler, 4)}")
        print(f"  RF    (t_N=1) taus : {np.round(rf_t1, 4)}")
        print(f"  RF (Thm 1' free)   : {np.round(rf_free, 4)}")


if __name__ == "__main__":
    main()
