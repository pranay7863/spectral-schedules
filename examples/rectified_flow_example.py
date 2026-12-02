"""
rectified_flow_example.py
=========================
Zero-parameter spectral timesteps for Rectified Flow / Flow Matching models
(e.g., InstaFlow 2-RF, SD3, Flux).

Supports both:
  - `free_step=False`: standard tau_N = 1.0 trajectory (best paired fidelity at N = 2, 4, 6)
  - `free_step=True` : Theorem 1' finite tau_N* < 1 start (recovers 1 free step; highest OpenCLIP)
"""

import numpy as np
from spectral_schedules import estimate_spectrum_from_samples, spectral_rf_timesteps


def demo_rectified_flow_schedules(ref_latents, N=4):
    eigvals, _, _ = estimate_spectrum_from_samples(ref_latents)

    # 1. Standard tau_N = 1 trajectory (seed-matched to tau=1 teacher)
    taus_t1 = spectral_rf_timesteps(N=N, eigvals=eigvals, free_step=False, descending=True)

    # 2. Theorem 1' 1-Free-Step finite start (initialize x_{tau_N*} = tau_N* * z, z ~ N(0, I))
    taus_free = spectral_rf_timesteps(N=N, eigvals=eigvals, free_step=True, descending=True)

    print(f"Rectified Flow N={N} descending timesteps (tau in (0, 1]):")
    print("  RF_Spectral_t1   :", np.round(taus_t1, 4))
    print("  RF_FreeStep_Thm1 :", np.round(taus_free, 4))
    return taus_t1, taus_free


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    dummy_latents = rng.standard_normal((32, 4, 64, 64))
    demo_rectified_flow_schedules(dummy_latents, N=4)
