"""
spectral_schedules.cli
======================
Command-line interface (`spectral-schedules`) for inspecting and exporting
zero-parameter optimal diffusion and Rectified Flow schedules.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

import numpy as np

from .cfg import cfg_spectrum_from_preset, estimate_cfg_spectrum_single_batch, spectral_cfg_weights
from .core import (
    estimate_energy_gamma,
    estimate_spectrum_from_samples,
    spectral_karras_sigmas,
    spectral_rf_timesteps,
    theoretical_rho_star,
)
from .presets import PRESETS, get_preset_spectrum


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="spectral-schedules",
        description="Zero-parameter self-calibrated optimal schedules for Diffusion & Rectified Flow (Stylomo AI Technologies).",
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default="sdxl_1024",
        help="Built-in verified spectral preset (default: sdxl_1024).",
    )
    src.add_argument(
        "--npy",
        type=str,
        default=None,
        help="Path to a .npy file of reference samples/latents (K, C, H, W) or (K, C, T, H, W) for zero-data self-calibration.",
    )
    p.add_argument("--list-presets", action="store_true", help="List available spectral presets and exit.")
    p.add_argument("-N", "--steps", type=int, default=6, help="Number of sampling steps (default: 6).")
    p.add_argument("--order", type=int, choices=[1, 2], default=2, help="ODE solver order: 1=Euler/DDIM, 2=Heun/DPM++ 2M (default: 2).")
    p.add_argument(
        "--mode",
        choices=["diffusion", "rf", "rf-free"],
        default="diffusion",
        help="Schedule mode: diffusion sigmas, rf (tau_N=1), or rf-free (Theorem 1' finite tau_N* < 1).",
    )
    p.add_argument("--rho", type=str, default="7.0", help="Karras exponent float or 'auto' for Theorem 4 rho* (default: 7.0).")
    p.add_argument("--smin", type=float, default=None, help="Optional lower clamp for sigma_1.")
    p.add_argument("--smax", type=float, default=None, help="Optional upper clamp for sigma_N.")
    p.add_argument("--append-zero", action="store_true", help="Append terminal 0.0 to descending schedule.")
    p.add_argument("--cfg-scale", type=float, default=None, help="Optional target CFG scale (emits Theorem 1-4 per-step dynamic CFG weights).")
    p.add_argument("--cfg-norm", choices=["peak", "mean"], default="peak", help="CFG normalization mode (default: peak).")
    p.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON output.")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        for name, pr in PRESETS.items():
            tag = "verified A100" if pr.calibrated_empirically else "analytical prior"
            print(f"{name:16s} | d={pr.d:6d} | sqrt(lam1)={pr.sqrt_lam1:6.2f} | [{tag}] {pr.description}")
        return 0

    rho_val = None if args.rho.lower() == "auto" else float(args.rho)

    if args.npy is not None:
        arr = np.load(args.npy)
        eigvals, tr, d = estimate_spectrum_from_samples(arr)
        smin = 1e-4 if args.smin is None else args.smin
        smax = args.smax
        source_label = f"self-calibrated:{args.npy} (shape={tuple(arr.shape)})"
    else:
        eigvals, pr = get_preset_spectrum(args.preset)
        tr = float(np.sum(eigvals))
        d = pr.d
        smin = pr.smin_floor if args.smin is None else args.smin
        smax = pr.smax_cap if args.smax is None else args.smax
        source_label = f"preset:{args.preset}"

    gamma85 = estimate_energy_gamma(eigvals)
    rho_thm4 = theoretical_rho_star(args.order, 1.0, gamma85) if gamma85 > 1.05 else 7.0

    if args.mode == "diffusion":
        grid = spectral_karras_sigmas(
            N=args.steps,
            eigvals=eigvals,
            order=args.order,
            rho=rho_val,
            smin_floor=smin,
            smax_cap=smax,
            descending=True,
            append_zero=args.append_zero,
        )
        unit = "sigmas"
    else:
        grid = spectral_rf_timesteps(
            N=args.steps,
            eigvals=eigvals,
            free_step=(args.mode == "rf-free"),
            rho=rho_val,
            descending=True,
        )
        if args.append_zero:
            grid = np.concatenate([grid, [0.0]])
        unit = "taus"

    payload = {
        "source": source_label,
        "mode": args.mode,
        "steps": args.steps,
        "order": args.order,
        "d": d,
        "sigma_data": float(np.sqrt(tr / d)),
        "sqrt_lam1": float(np.sqrt(eigvals[0])),
        "gamma85": float(gamma85),
        "theorem4_rho_star": float(rho_thm4),
        unit: [float(x) for x in grid],
    }

    if args.cfg_scale is not None:
        spec_cfg = estimate_cfg_spectrum_single_batch(arr) if args.npy is not None else cfg_spectrum_from_preset(args.preset)
        grid_no_zero = grid[:-1] if args.append_zero else grid
        if args.mode == "diffusion":
            ve_sigs = grid_no_zero
            solver_cfg = "heun_alg1" if args.order == 2 else "euler"
            is_rf_t1 = False
        else:
            ve_sigs = np.where(grid_no_zero < 0.99999, grid_no_zero / np.maximum(1.0 - grid_no_zero, 1e-6), np.inf)
            solver_cfg = "rf"
            is_rf_t1 = bool(grid_no_zero[0] >= 0.9999)
        ws = spectral_cfg_weights(
            ve_sigs,
            spec_cfg["lam_c"],
            spec_cfg["lam_u"],
            spec_cfg["delta_sq"],
            w_scale=float(args.cfg_scale),
            solver=solver_cfg,
            normalization=args.cfg_norm,
            is_rf_t1=is_rf_t1,
        )
        payload["cfg_scale"] = float(args.cfg_scale)
        payload["cfg_norm"] = args.cfg_norm
        payload["thm4_peak_sigma"] = float(spec_cfg["thm4_peak_sigma_rho7"])
        payload["cfg_weights"] = [float(w) for w in ws]

    if args.as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(f"Source     : {payload['source']}")
        print(f"Spectrum   : d={d}, sigma_data={payload['sigma_data']:.4f}, sqrt(lam1)={payload['sqrt_lam1']:.3f}, gamma85={gamma85:.3f}")
        print(f"Mode/Order : {args.mode} | N={args.steps} | order q={args.order} | Thm 4 rho*={rho_thm4:.2f}")
        print(f"{unit.capitalize():10s} : {[round(v, 5) for v in payload[unit]]}")
        if "cfg_weights" in payload:
            print(f"CFG Peak   : Thm 4 sigma*={payload['thm4_peak_sigma']:.3f} | norm={payload['cfg_norm']} | w_scale={payload['cfg_scale']}")
            print(f"CFG ws     : {[round(v, 3) for v in payload['cfg_weights']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
