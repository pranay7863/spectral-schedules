"""Tests for spectral-schedules v0.2.0 Joint Spectral CFG & ComfyUI Dynamic CFG Patcher."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

import spectral_schedules as ss
from spectral_schedules.cli import main as cli_main


def _smooth(rng, shape, sig, scale):
    return gaussian_filter(rng.standard_normal(shape), sigma=(0.0,) * (len(shape) - 2) + (sig, sig)) * scale


def test_version_and_exports():
    assert ss.__version__ == "0.2.0"
    assert "lumina2_1024" in ss.list_presets()
    for fn in (
        "estimate_paired_cfg_spectra",
        "estimate_cfg_spectrum_single_batch",
        "cfg_spectrum_from_preset",
        "spectral_cfg_weights",
        "joint_spectral_cfg_schedule",
        "spectral_cfg_from_preset",
        "euler_cfg_flip_threshold",
    ):
        assert hasattr(ss, fn)


def test_theorem2_exact_euler_flip_threshold():
    lam_c, lam_u, b, a = 1.0, 2.0, 1.5, 0.2
    w_flip = ss.euler_cfg_flip_threshold(lam_c, lam_u, b, a)
    # Exact guided Euler multiplier m_j(w) must vanish identically at w = w_flip
    A_c = b / (lam_c + b * b)
    A_u = b / (lam_u + b * b)
    m_at_flip = 1.0 - (b - a) * (w_flip * A_c + (1.0 - w_flip) * A_u)
    assert abs(m_at_flip) < 1e-14


def test_bhdfr_anova_eliminates_hf_double_hump():
    rng = np.random.default_rng(42)
    p_means = _smooth(rng, (4, 1, 4, 64, 64), 6.0, 25.0)
    Xg = p_means + _smooth(rng, (4, 4, 4, 64, 64), 3.0, 12.0) + 0.5 * rng.standard_normal((4, 4, 4, 64, 64))
    Xu = _smooth(rng, (8, 4, 64, 64), 4.0, 16.0) + 0.5 * rng.standard_normal((8, 4, 64, 64))
    sp_fdr = ss.estimate_paired_cfg_spectra(Xu, Xg, fdr_alpha=0.05)
    sp_raw = ss.estimate_paired_cfg_spectra(Xu, Xg, fdr_alpha=None)
    # BH-FDR must dramatically shrink spurious null high-frequency modes
    assert sp_fdr["n_semantic_modes"] < 0.2 * sp_raw["n_semantic_modes"]
    sigs, ws = ss.joint_spectral_cfg_schedule(6, sp_fdr, w_scale=7.5, mode="diffusion", order=2, smin_floor=0.029, smax_cap=14.61)
    assert abs(ws[0] - 1.0) < 1e-12 and abs(ws[-1] - 1.0) < 1e-12
    assert abs(np.max(ws) - 7.5) < 1e-9
    # Interior must be monotonically decreasing after the peak (no low-noise double-hump!)
    pk = int(np.argmax(ws))
    assert np.all(np.diff(ws[pk:]) <= 1e-9)


def test_presets_and_lumina2_flow_protection():
    sigs, ws_sdxl = ss.spectral_cfg_from_preset("sdxl_1024", N=6, w_scale=7.5, order=2)
    assert len(sigs) == 6 and len(ws_sdxl) == 6
    assert abs(ws_sdxl[0] - 1.0) < 1e-12 and abs(ws_sdxl[-1] - 1.0) < 1e-12

    taus, ws_l2 = ss.spectral_cfg_from_preset("lumina2_1024", N=6, w_scale=5.0, mode="rf")
    assert len(taus) == 6 and len(ws_l2) == 6
    assert abs(taus[0] - 1.0) < 1e-12
    assert abs(ws_l2[0] - 1.0) < 1e-12
    assert np.all(np.diff(taus) < 0)


def test_cli_cfg_json(capsys):
    rc = cli_main(["--preset", "lumina2_1024", "--mode", "rf", "-N", "6", "--cfg-scale", "5.0", "--json"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["taus"]) == 6
    assert len(data["cfg_weights"]) == 6
    assert abs(data["cfg_weights"][0] - 1.0) < 1e-9
    assert abs(max(data["cfg_weights"]) - 5.0) < 1e-6


def test_comfyui_dynamic_cfg_patcher_node():
    comfy_dir = Path(__file__).resolve().parents[1] / "comfyui"
    if str(comfy_dir) not in sys.path:
        sys.path.insert(0, str(comfy_dir))
    from ComfyUI_SpectralSchedules.nodes import NODE_CLASS_MAPPINGS, SpectralDynamicCFGPatcher

    assert "SpectralDynamicCFGPatcher" in NODE_CLASS_MAPPINGS

    class _MockModel:
        def __init__(self):
            self.cfg_fn = None

        def clone(self):
            return _MockModel()

        def set_model_sampler_cfg_function(self, fn):
            self.cfg_fn = fn

    sigs = ss.spectral_sigmas_from_preset("sdxl_1024", N=6, order=2, append_zero=True)
    node = SpectralDynamicCFGPatcher()
    patched, info = node.patch(
        model=_MockModel(),
        sigmas=sigs,
        peak_cfg=7.5,
        model_type="Diffusion (SDXL / SD1.5 / EDM)",
        solver_order="2nd-order (Heun / DPM++ 2M)",
        preset="sdxl_1024",
    )
    assert patched.cfg_fn is not None
    assert "Thm4 peak_sig=" in info
    # Verify dynamic closure applies w=1.0 at top step sigs[0] (Theorem 3!)
    out_top = patched.cfg_fn({"cond_denoised": np.array([2.0]), "uncond_denoised": np.array([0.0]), "sigma": sigs[0]})
    assert abs(float(out_top[0]) - 2.0) < 1e-6
    # Verify interior step applies w > 1.0
    out_mid = patched.cfg_fn({"cond_denoised": np.array([2.0]), "uncond_denoised": np.array([0.0]), "sigma": sigs[1]})
    assert float(out_mid[0]) > 4.0
