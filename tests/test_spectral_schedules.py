"""
tests/test_spectral_schedules.py
================================
Unit and mathematical-identity test suite for `spectral-schedules`.
Verifies Theorems 1, 1', 2, and 4 to machine precision alongside full-rank
Channel-PCA + DCT estimation, order-matched schedules, and diffusers adapters.
"""

import math
import numpy as np
import pytest
from scipy.fft import idctn

from spectral_schedules import (
    configure_diffusers_scheduler,
    dpmpp_2m_step_edm,
    estimate_energy_gamma,
    estimate_spectrum_from_samples,
    get_diffusers_sigmas,
    get_rectified_flow_timesteps,
    heun_transfer_factor,
    karras_grid,
    spectral_karras_sigmas,
    spectral_rf_timesteps,
    theoretical_beta_star,
    theoretical_rho_star,
)


def _power_law_spectrum(d=3072, gamma=1.28, sigma_data=0.5):
    lams = np.arange(1, d + 1, dtype=np.float64) ** (-gamma)
    lams *= (sigma_data ** 2) * d / np.sum(lams)
    return lams


# -----------------------------------------------------------------------------
# 1. Exact Mathematical Theorem Identity Checks
# -----------------------------------------------------------------------------
def test_theorem_2_heun_trigonometric_identity_machine_precision():
    """Verify Theorem 2 Eq. (rho_Heun) against direct step-by-step PF-ODE Heun."""
    rng = np.random.default_rng(123)
    lams = np.exp(rng.uniform(-10.0, 6.0, size=200))
    b, a = 12.7, 1.35

    # Direct ODE Heun simulation on dx/dsigma = (sigma / (lam + sigma^2)) * x
    d1 = b / (lams + b ** 2)
    x_pred = 1.0 + (a - b) * d1
    d2 = (a / (lams + a ** 2)) * x_pred
    m_heun = 1.0 + 0.5 * (a - b) * (d1 + d2)
    m_exact = np.sqrt((lams + a ** 2) / (lams + b ** 2))
    rho_sim = m_heun / m_exact

    rho_thm = heun_transfer_factor(lams, b, a)
    rel_err = np.max(np.abs(rho_sim - rho_thm) / np.abs(rho_sim))
    assert rel_err < 1e-12
    # Must strictly overshoot (> 1) for all positive modes
    assert np.all(rho_thm > 1.0)


def test_theorem_4_cifar10_rho_derivation_and_kl_sign_flip():
    """Verify Theorem 4 predicts Karras rho~7 on CIFAR-10 gamma=1.279 and negative rho for KL."""
    rho_c10 = theoretical_rho_star(order=1, metric_p=1.0, gamma=1.279204)
    assert abs(rho_c10 - 6.8724) < 1e-3

    # Exact relation rho* = 1 / (1 - beta*)
    for q in (1, 2):
        for p in (0.0, 1.0):
            for gamma in (1.25, 1.5, 2.0, 3.0):
                b = theoretical_beta_star(q, p, gamma)
                r = theoretical_rho_star(q, p, gamma)
                assert math.isclose(r, 1.0 / (1.0 - b), rel_tol=1e-12)
                if p == 0.0:
                    assert b > 1.0 and r < 0.0
                else:
                    assert b < 1.0 and r > 0.0


def test_theorem_1_prime_ve_rf_exact_bijection():
    """Verify free_step=True RF timesteps satisfy t_k = sigma_k / (1 + sigma_k) identically."""
    lams = _power_law_spectrum()
    for N in (2, 4, 6, 8):
        sigs = spectral_karras_sigmas(N, lams, order=1, descending=True)
        taus_free = spectral_rf_timesteps(N, lams, free_step=True, descending=True)
        assert np.allclose(taus_free, sigs / (1.0 + sigs), rtol=1e-14)
        assert taus_free[0] < 1.0 and np.all(np.diff(taus_free) < 0)

        taus_t1 = spectral_rf_timesteps(N, lams, free_step=False, descending=True)
        assert taus_t1[0] == 1.0
        assert len(taus_t1) == N
        assert np.all(np.diff(taus_t1) < 0)


# -----------------------------------------------------------------------------
# 2. Full-Rank Channel-PCA + Spatial/Spatiotemporal DCT Estimator
# -----------------------------------------------------------------------------
def test_fullrank_dct_estimator_overcomes_marchenko_pastur_bias():
    """With K=256 << d=3072, Channel-PCA+DCT recovers full-rank spectrum and accurate boundaries."""
    rng = np.random.default_rng(42)
    K, C, H, W = 256, 3, 32, 32
    d = C * H * W
    true_lams = _power_law_spectrum(d=d, gamma=1.28, sigma_data=0.5)
    coeffs = rng.standard_normal((K, d)) * np.sqrt(true_lams)[None, :]
    imgs = idctn(coeffs.reshape(K, C, H, W), axes=(2, 3), norm="ortho")

    eig_dct, tr_dct, d_out = estimate_spectrum_from_samples(imgs, use_dct_fullrank=True)
    assert d_out == d
    assert len(eig_dct) == d  # Full rank (not truncated to K - 1 = 255!)
    assert abs(math.sqrt(tr_dct / d) - 0.5) < 0.03

    # Compare N=6 Heun boundaries from DCT estimate vs exact true eigenvalues
    sig_true = spectral_karras_sigmas(6, true_lams, order=2, descending=True)
    sig_dct = spectral_karras_sigmas(6, eig_dct, order=2, descending=True)
    assert abs(sig_dct[-1] - sig_true[-1]) / sig_true[-1] < 0.08  # sigma_1 within 8%
    assert abs(sig_dct[0] - sig_true[0]) / sig_true[0] < 0.15    # sigma_N within 15%


def test_fullrank_dct_5d_video_and_2d_vector_inputs():
    """Ensure 5D video tensors (K, C, T, H, W) and 2D arrays (K, d) work cleanly."""
    rng = np.random.default_rng(99)
    video = rng.standard_normal((16, 3, 4, 8, 8))
    eig_v, tr_v, d_v = estimate_spectrum_from_samples(video, use_dct_fullrank=True)
    assert d_v == 3 * 4 * 8 * 8
    assert len(eig_v) == d_v
    assert tr_v > 0

    vecs = rng.standard_normal((64, 16))
    eig_2d, _, d_2d = estimate_spectrum_from_samples(vecs)
    assert d_2d == 16 and len(eig_2d) == 16


def test_estimate_spectrum_validation_errors():
    with pytest.raises(ValueError):
        estimate_spectrum_from_samples(np.zeros((2, 3, 8, 8)))
    with pytest.raises(ValueError):
        estimate_spectrum_from_samples(np.zeros((10,)))


# -----------------------------------------------------------------------------
# 3. Order-Matched Spectral Schedule Properties & Convergence
# -----------------------------------------------------------------------------
def test_spectral_karras_properties_and_order_matching():
    lams = _power_law_spectrum(d=3072, gamma=1.28, sigma_data=0.5)

    sig_q1, meta1 = spectral_karras_sigmas(6, lams, order=1, descending=True, return_meta=True)
    sig_q2, meta2 = spectral_karras_sigmas(6, lams, order=2, descending=True, return_meta=True)

    assert len(sig_q1) == 6 and len(sig_q2) == 6
    assert np.all(np.diff(sig_q1) < 0)
    assert np.all(np.diff(sig_q2) < 0)
    # Same top boundary sigma_N, strictly tighter bottom boundary sigma_1 for order=2
    assert math.isclose(meta1["sigma_N"], meta2["sigma_N"], rel_tol=1e-12)
    assert meta2["sigma_1"] < meta1["sigma_1"] * 0.40

    # Ascending + append_zero options
    sig_asc = spectral_karras_sigmas(6, lams, order=2, descending=False)
    assert np.allclose(sig_asc, sig_q2[::-1])
    sig_z = spectral_karras_sigmas(6, lams, order=2, descending=True, append_zero=True)
    assert len(sig_z) == 7 and sig_z[-1] == 0.0

    # Auto Theorem 4 rho=None mode
    sig_auto, meta_auto = spectral_karras_sigmas(6, lams, order=1, rho=None, return_meta=True)
    assert 4.0 < meta_auto["rho"] < 10.0
    assert len(sig_auto) == 6

    # At canonical N=18, automatically approaches EDM's [0.002, 80] regime
    _, meta18 = spectral_karras_sigmas(18, lams, order=2, return_meta=True)
    assert 0.001 < meta18["sigma_1"] < 0.015
    assert 45.0 < meta18["sigma_N"] < 90.0


def test_dpmpp_2m_step_edm_exact_final_and_multistep():
    x = np.array([2.0, -3.0])
    d_cur = np.array([0.5, -0.5])
    d_prev = np.array([0.4, -0.6])

    # Final step (t_next = 0) must return denoised_cur identically
    x0 = dpmpp_2m_step_edm(x, d_cur, d_prev, t_cur=0.1, t_next=0.0, t_prev=0.3)
    assert np.allclose(x0, d_cur)

    # First step (t_prev = None) matches 1st-order DDIM/Euler
    x1 = dpmpp_2m_step_edm(x, d_cur, None, t_cur=10.0, t_next=5.0, t_prev=None)
    assert np.allclose(x1, 0.5 * x + 0.5 * d_cur)

    # Interior 2nd-order step runs cleanly and is finite
    x2 = dpmpp_2m_step_edm(x1, d_cur, d_prev, t_cur=5.0, t_next=2.0, t_prev=10.0)
    assert np.all(np.isfinite(x2))


# -----------------------------------------------------------------------------
# 4. Diffusers Adapter Integration Tests (Mock Scheduler — No Torch Needed)
# -----------------------------------------------------------------------------
class _MockHeunDiscreteScheduler:
    def __init__(self):
        self.sigmas = np.array([14.614641, 1.0, 0.029167, 0.0])
        self.received_sigmas = None

    def set_timesteps(self, sigmas=None, device=None):
        self.received_sigmas = list(sigmas)


def test_diffusers_adapters_configure_mock_scheduler():
    lams = _power_law_spectrum(d=4096, gamma=1.28, sigma_data=0.75)
    sched = _MockHeunDiscreteScheduler()
    sigmas = configure_diffusers_scheduler(sched, num_inference_steps=6, eigvals=lams)

    assert len(sigmas) == 6
    assert sched.received_sigmas == sigmas
    assert sigmas[0] <= 14.614641 + 1e-9
    assert sigmas[-1] >= 0.029167 - 1e-9
    assert all(sigmas[i] > sigmas[i + 1] for i in range(5))

    direct = get_diffusers_sigmas(6, lams, order=2)
    assert np.allclose(direct, sigmas, rtol=1e-6)

    rf_ts = get_rectified_flow_timesteps(4, lams, free_step=False, scale=1000.0)
    assert len(rf_ts) == 4 and math.isclose(rf_ts[0], 1000.0)
    assert all(rf_ts[i] > rf_ts[i + 1] > 0 for i in range(3))


# -----------------------------------------------------------------------------
# 5. Built-in Presets & CLI Tests
# -----------------------------------------------------------------------------
def test_presets_and_powerlaw_constructor():
    from spectral_schedules import (
        list_presets,
        make_powerlaw_spectrum,
        spectral_rf_from_preset,
        spectral_sigmas_from_preset,
    )

    names = list_presets()
    assert "sdxl_1024" in names and "cifar10_32" in names and "ffhq_64" in names
    for name in ("cifar10_32", "ffhq_64", "imagenet_64", "sdxl_1024"):
        sigs = spectral_sigmas_from_preset(name, N=6, order=2, append_zero=True)
        assert len(sigs) == 7 and sigs[-1] == 0.0 and np.all(np.diff(sigs) < 0)

    taus = spectral_rf_from_preset("sd15_rf_512", N=4, free_step=False)
    assert len(taus) == 4 and taus[0] == 1.0 and np.all(np.diff(taus) < 0)
    taus_free = spectral_rf_from_preset("sd15_rf_512", N=4, free_step=True)
    assert len(taus_free) == 4 and taus_free[0] < 1.0 and np.all(np.diff(taus_free) < 0)

    eigs = make_powerlaw_spectrum(d=1024, gamma=1.27, sigma_data=0.5, sqrt_lam1=10.0)
    assert len(eigs) == 1024
    assert math.isclose(math.sqrt(float(eigs[0])), 10.0, rel_tol=1e-9)
    assert math.isclose(math.sqrt(float(np.sum(eigs)) / 1024.0), 0.5, rel_tol=1e-9)


def test_cli_json_and_npy_modes(tmp_path, capsys):
    import json
    from spectral_schedules.cli import main as cli_main

    assert cli_main(["--list-presets"]) == 0
    assert "sdxl_1024" in capsys.readouterr().out

    assert cli_main(["--preset", "sdxl_1024", "--steps", "6", "--order", "2", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["steps"] == 6 and len(data["sigmas"]) == 6
    assert data["sigmas"][0] <= 14.6147 and data["sigmas"][-1] >= 0.0291

    # Self-calibrate from a temporary .npy batch
    rng = np.random.default_rng(5)
    npy_path = tmp_path / "latents.npy"
    np.save(npy_path, rng.standard_normal((12, 4, 16, 16)).astype(np.float32))
    assert cli_main(["--npy", str(npy_path), "--steps", "4", "--mode", "rf-free", "--json"]) == 0
    data2 = json.loads(capsys.readouterr().out)
    assert len(data2["taus"]) == 4 and data2["taus"][0] < 1.0


# -----------------------------------------------------------------------------
# 6. ComfyUI Custom Nodes Tests (Mock ModelPatcher & LATENT Batch)
# -----------------------------------------------------------------------------
def test_comfyui_custom_nodes_end_to_end():
    import importlib.util
    import pathlib

    nodes_path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "comfyui"
        / "ComfyUI_SpectralSchedules"
        / "nodes.py"
    )
    spec = importlib.util.spec_from_file_location("comfyui_spectral_nodes", nodes_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    assert set(mod.NODE_CLASS_MAPPINGS.keys()) == {
        "SpectralSpectrumCalibrator",
        "SpectralKarrasScheduler",
        "SpectralRectifiedFlowScheduler",
        "SpectralDynamicCFGPatcher",
    }

    # 1. Calibrate from a mock ComfyUI LATENT dict
    rng = np.random.default_rng(11)
    latent = {"samples": rng.standard_normal((8, 4, 16, 16)).astype(np.float32)}
    calibrator = mod.SpectralSpectrumCalibrator()
    spectrum, summary = calibrator.calibrate(latent)
    assert "Self-calibrated K=8" in summary
    assert len(spectrum["eigvals"]) == 4 * 16 * 16

    # 2. Mock ComfyUI ModelPatcher exposing model_sampling
    class _MockSampling:
        sigma_min = 0.029167
        sigma_max = 14.614641

    class _MockModel:
        def get_model_object(self, key):
            return _MockSampling() if key == "model_sampling" else None

    karras_node = mod.SpectralKarrasScheduler()
    (sigmas_full,) = karras_node.get_sigmas(
        model=_MockModel(),
        steps=6,
        solver_order="2nd-order (Heun / DPM++ 2M)",
        preset="sdxl_1024",
        rho_mode="Fixed 7.0 (Natural Image)",
        denoise=1.0,
        spectrum=spectrum,
    )
    arr_full = np.asarray(sigmas_full, dtype=np.float64)
    assert len(arr_full) == 7 and arr_full[-1] == 0.0
    assert arr_full[0] <= 14.615 and np.all(np.diff(arr_full) < 0)

    # Partial denoise (img2img) returns exact `steps + 1` sigmas starting below sigma_max
    (sigmas_img2img,) = karras_node.get_sigmas(
        model=_MockModel(),
        steps=6,
        solver_order="2nd-order (Heun / DPM++ 2M)",
        preset="sdxl_1024",
        rho_mode="Auto Theorem 4",
        denoise=0.5,
        spectrum=None,
    )
    arr_i2i = np.asarray(sigmas_img2img, dtype=np.float64)
    assert len(arr_i2i) == 7 and arr_i2i[-1] == 0.0 and arr_i2i[0] < 14.614

    # 3. Rectified Flow ComfyUI node (both standard & Theorem 1' Free-Step)
    rf_node = mod.SpectralRectifiedFlowScheduler()
    (rf_std,) = rf_node.get_sigmas(steps=4, preset="flux_1024_prior", start_mode="Standard (tau_N = 1.0, seed-matched)", denoise=1.0)
    (rf_free,) = rf_node.get_sigmas(steps=4, preset="flux_1024_prior", start_mode="Theorem 1' Free-Step (tau_N* < 1.0, max CLIP)", denoise=1.0)
    arr_std = np.asarray(rf_std, dtype=np.float64)
    arr_free = np.asarray(rf_free, dtype=np.float64)
    assert len(arr_std) == 5 and math.isclose(arr_std[0], 1.0) and arr_std[-1] == 0.0
    assert len(arr_free) == 5 and arr_free[0] < 1.0 and arr_free[-1] == 0.0

