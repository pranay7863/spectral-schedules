# `spectral-schedules`

**Zero-parameter, self-calibrated optimal sampling schedules for few-step Diffusion and Rectified Flow models.**

[![CI](https://github.com/pranay7863/spectral-schedules/actions/workflows/ci.yml/badge.svg)](https://github.com/pranay7863/spectral-schedules/actions/workflows/ci.yml)
[![Paper 1 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24743545.svg)](https://doi.org/10.5281/zenodo.24743545)
[![Paper 2 DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24782468.svg)](https://doi.org/10.5281/zenodo.24782468)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Stylomo AI Technologies](https://img.shields.io/badge/Stylomo%20AI%20Technologies-Research-0072B2.svg)](https://stylomo.com)

> **Official implementation** of:
> - **Paper 1 (Sampling Schedules):** [*"Exact Finite-N Spectral Discretization Theory and Zero-Parameter Optimal Schedules for Few-Step Diffusion and Rectified Flow"*](https://doi.org/10.5281/zenodo.24743545) (DOI: [`10.5281/zenodo.24743545`](https://doi.org/10.5281/zenodo.24743545))
> - **Paper 2 (Joint Spectral CFG, `v0.2.0`):** [*"Exact Finite-N Spectral Theory of Classifier-Free Guidance and Zero-Parameter Joint Schedules for Diffusion and Rectified Flow Transformers"*](https://doi.org/10.5281/zenodo.24782468) (DOI: [`10.5281/zenodo.24782468`](https://doi.org/10.5281/zenodo.24782468))  
> **Author:** Pranay Nitin Mane - **Stylomo AI Technologies Private Limited** ([stylomo.com](https://stylomo.com) · `hello@stylomo.com`)

---

<p align="center">
  <img src="docs/assets/fig3_sdxl_and_ffhq_visuals.png" width="100%" alt="FFHQ 64x64 and SDXL 1024x1024 visual and quantitative comparison"/>
</p>

## Why `spectral-schedules`?

Standard diffusion schedules (e.g., EDM's fixed `[0.002, 80]` with empirically tuned `ρ = 7`) break down in the few-step regime (`N = 4..8`), triggering up to **683× high-frequency variance overshoot** in 2nd-order Heun solvers and wasting steps across mismatched spatial resolutions. Meanwhile, learned schedules (such as Align Your Steps) require hours of GPU optimization per checkpoint.

**`spectral-schedules`** solves this analytically with **zero training data, zero backpropagation, and zero free hyperparameters**:

1. **Zero-Data Self-Calibration (`< 0.1s` CPU):** Pass a small batch of `32–512` generated samples (or VAE latents) from *any* pretrained model. Our full-rank **Channel-PCA + Spatial/Spatiotemporal DCT** estimator avoids Marchenko–Pastur tail truncation and recovers the exact empirical covariance spectrum.
2. **Closed-Form Order-Matched `N`-Dependent Boundaries:** Automatically adapts both endpoints `(\sigma_1, \sigma_N)` to the step count `N`, ODE solver order `q ∈ {1, 2}`, and resolution (`32×32 → 64×64 → 1024×1024` latents):
   - Automatically recovers EDM's `[0.002, 80]` at `N = 18` on `32×32` images.
   - Automatically doubles `\sigma_N` when scaling to `64×64` and adapts seamlessly to `65,536D` SDXL latents.
3. **First-Principles Theory Behind the Math:**
   - Derives Karras et al.'s empirical `ρ = 7` directly from CIFAR-10's spectral decay (`γ = 1.279 → ρ* = 6.87` vs. measured `6.84 / 7.19`).
   - Explains few-step EDM Heun explosion via the exact trigonometric overshoot law (`+1/2 tan(θ_b) sin³(Δ)`).
   - Proves the **Exact Anisotropic 1-Free-Step Equivalence** between pure-prior VE diffusion and Rectified Flow (`t_N* < 1`), and proves SD3's timestep shift is exact spectral rescaling.

---

## Installation

```bash
pip install -e .
# Optional Hugging Face diffusers integration:
pip install -e ".[diffusers]"
```

---

## 5-Line Quickstarts

### 0. Instant 1-Line Verified Presets & CLI (Zero Setup)

```python
from spectral_schedules import spectral_sigmas_from_preset, spectral_rf_from_preset

# Verified A100 presets: "sdxl_1024", "cifar10_32", "ffhq_64", "imagenet_64", "sd15_rf_512", "flux_1024_prior"
sigmas_sdxl = spectral_sigmas_from_preset("sdxl_1024", N=6, order=2)   # SDXL Heun 6 steps
taus_rf     = spectral_rf_from_preset("sd15_rf_512", N=4, free_step=False)
```

Or directly from the terminal:
```bash
spectral-schedules --preset sdxl_1024 --steps 6 --order 2
spectral-schedules --npy my_lora_latents.npy --steps 6 --order 2 --json
spectral-schedules --preset sd15_rf_512 --steps 4 --mode rf-free
```

### 1. Drop-in for NVIDIA EDM / Custom PyTorch Samplers

```python
from spectral_schedules import estimate_spectrum_from_samples, spectral_karras_sigmas

# Self-calibrate ONCE from K = 256..512 generated reference samples (K, C, H, W)
eigvals, _, _ = estimate_spectrum_from_samples(ref_samples)

# Zero-parameter order-matched schedule (order=2 for Heun/DPM++, order=1 for Euler/DDIM)
sigmas = spectral_karras_sigmas(N=6, eigvals=eigvals, order=2, smin_floor=0.002, smax_cap=80.0)
```

### 2. Drop-in for Hugging Face `diffusers` (SDXL `1024×1024`)

```python
from spectral_schedules import estimate_spectrum_from_samples, configure_diffusers_scheduler

# Self-calibrate ONCE from K = 16..32 generated SDXL latents (K, 4, 128, 128)
eigvals, _, _ = estimate_spectrum_from_samples(ref_latents)

# Automatically infers solver order (Heun/DPM++ -> q=2, Euler -> q=1) and safe sigma clamps
sigmas = configure_diffusers_scheduler(pipe.scheduler, num_inference_steps=6, eigvals=eigvals)
image = pipe("a red fox in sunlit winter snow", num_inference_steps=6, sigmas=sigmas).images[0]
```

### 3. Drop-in for Rectified Flow / Flow Matching (`InstaFlow`, `SD3`, `Flux`)

```python
from spectral_schedules import estimate_spectrum_from_samples, spectral_rf_timesteps

eigvals, _, _ = estimate_spectrum_from_samples(ref_latents)

# Same tau_N = 1.0 trajectory (best paired teacher PSNR/LPIPS at N = 2, 4, 6)
taus_t1 = spectral_rf_timesteps(N=4, eigvals=eigvals, free_step=False)

# Theorem 1' 1-Free-Step finite start (tau_N* < 1; highest OpenCLIP at all N = 2..8)
# Initialize x_{tau_N*} = taus_free[0] * z, z ~ N(0, I)
taus_free = spectral_rf_timesteps(N=4, eigvals=eigvals, free_step=True)
```

### 4. ComfyUI Custom Node Pack (1-Click Drop-In)

Copy [`comfyui/ComfyUI_SpectralSchedules`](comfyui/ComfyUI_SpectralSchedules) directly into `ComfyUI/custom_nodes/` — works standalone with zero extra installs and adds three nodes under **`sampling/custom_sampling/sigmas`**:
- **`Spectral Karras Scheduler (Diffusion)`** - drop-in replacement for `KarrasScheduler` / `AlignYourStepsScheduler` (supports `2nd-order` Heun/DPM++ and `1st-order` Euler, auto-reads model `sigma_min`/`sigma_max`, and supports `denoise < 1.0`).
- **`Spectral Rectified Flow Scheduler (Flux / SD3)`** - supports both standard `tau_N = 1.0` and Theorem 1' Free-Step `tau_N* < 1.0`.
- **`Spectral Spectrum Calibrator (Zero-Data)`** - feed `4–32` generated `LATENT`s once for exact per-LoRA / custom-resolution calibration in `< 0.1s`.

---

## Verified Benchmark Results (7 Real Pretrained Models, NVIDIA A100)

All results below are **100% zero-data, zero-training, and zero-hyperparameter**.

<p align="center">
  <img src="docs/assets/fig2_cifar10_50k_and_transfer.png" width="100%" alt="Official 50k CIFAR-10 FID and 12/12 multi-model transfer"/>
</p>

### 1. Official 50,000-Sample CIFAR-10 FID (`edm-cifar10-32x32-uncond-vp.pkl`, Heun Alg 1)

| Budget | Published `EDM ρ=7` | Zero-Param `CF_q1` | Zero-Param `CF_q2` (ours) | Gain vs `EDM ρ=7` |
| :---: | :---: | :---: | :---: | :--- |
| **`N = 4` (7 NFE)** | `99.379` | **`10.999`** | `11.462` | **-88.38 FID (9.04× lower)** |
| **`N = 5` (9 NFE)** | `37.729` | `8.827` | **`5.133`** | **-32.60 FID (7.35× lower)** |
| **`N = 6` (11 NFE)** | `18.040` | `7.586` | **`3.391`** | **-14.65 FID (beats 15-NFE EDM `4.60` at 27% less compute)** |
| **`N = 8` (15 NFE)** | `4.601` | `6.085` | **`2.450`** | **Within `+0.43` of 35-NFE EDM (`2.023`) at 2.33× speedup** |

### 2. Cross-Checkpoint & `64×64` Multi-Resolution Transfer (`M = 10,000`, 12/12 Wins)

| Model | `N = 4` (`EDM` → `CF_q2`) | `N = 6` (`EDM` → `CF_q2`) | `N = 8` (`EDM` → `CF_q2`) |
| :--- | :---: | :---: | :---: |
| `cifar10_uncond_ve` (`32×32`) | `179.35 →` **`13.52`** (`13.3×`) | `17.06 →` **`5.65`** | `6.94 →` **`4.58`** |
| `cifar10_cond_vp` (`32×32`) | `105.40 →` **`12.98`** (`8.1×`) | `16.12 →` **`5.26`** | `6.12 →` **`4.29`** |
| `ffhq64_uncond_vp` (`64×64`) | `143.53 →` **`30.57`** (`4.7×`) | `30.92 →` **`9.52`** (`3.3×`) | `11.14 →` **`5.93`** |
| `imagenet64_cond` (`64×64`) | `89.74 →` **`25.52`** (`3.5×`) | `17.89 →` **`9.41`** | `8.24 →` **`6.95`** |

### 3. Modern `1024×1024` Latent Diffusion (`SDXL 1.0`, 32 Prompts)

| Solver & Budget | Baseline (`Karras` / `AYS`) | Zero-Param `CF` (ours) | Improvement |
| :--- | :---: | :---: | :--- |
| **Heun `N = 4` (7 NFE)** | LPIPS `0.754` / `10.26 dB` | **`0.691`** / **`11.89 dB`** | `+1.63 dB`, CLIP `+0.080` |
| **Heun `N = 6` (11 NFE)** | LPIPS `0.540` / `14.10 dB` | **`0.437`** / **`15.51 dB`** | `+1.41 dB`, CLIP `+0.021` |
| **Euler `N = 6` (6 NFE)** | LPIPS `0.573` / `13.30 dB` | **`0.450`** / **`15.35 dB`** | `+2.05 dB`, CLIP `+0.017` |
| **Euler `N = 10` (10 NFE)** | Karras `0.326` (`17.94 dB`) · AYS `0.507` (`13.55 dB`) | **`0.253`** / **`20.02 dB`** | Beats both Karras (`+2.07 dB`) and published AYS (`+6.47 dB`, CLIP `0.366` vs `0.354`) |

### 4. Modern Rectified Flow (`InstaFlow 2-RF SD 1.5`, 32 Prompts)

<p align="center">
  <img src="docs/assets/fig4_rectified_flow.png" width="100%" alt="Rectified Flow visual and quantitative comparison"/>
</p>

- **`RF_Spectral_t1` (`free_step=False`):** Beats both Uniform (`+1.88` to `+8.04 dB`) and SD3 Shift `s=3` (`+0.53` to `+1.78 dB`) on paired teacher PSNR/LPIPS at `N = 2, 4, 6` (SD3 Shift edges ahead at `N = 8`).
- **`RF_FreeStep_Thm1` (`free_step=True`):** Achieves the **highest OpenCLIP prompt alignment of all 4 methods at every `N ∈ {2, 4, 6, 8}`** (`0.3411–0.3450`, exceeding even the 30-step teacher `0.3401`) while launching a distinct deterministic trajectory from `τ_N* < 1`.

---

## New in `v0.2.0`: Zero-Parameter Joint Spectral Classifier-Free Guidance (CFG)

`v0.2.0` adds our **Exact Finite-$N$ Spectral CFG Scheduler `(sigma_k*, w_k*)`** for Diffusion and Frontier Flow Matching DiTs (`SDXL 1.0`, `Alpha-VLLM/Lumina-Image-2.0`, `FLUX`, `SD3.5`, `EDM`), including:
- **Resolution-adaptive bell-shaped CFG** peaking automatically at $\sigma_{\text{peak}}^* = \sqrt{\lambda_{\text{sem}} / (\rho - 1)}$ (solving the high-resolution breakdown of hardcoded windows like LIG `[0.28, 2.9]` and fixed-VP DG-CFG `arXiv:2607.19725`).
- **Automatic Theorem 1–3 stability protection & 15–35% NFE savings:** shuts off CFG (`w = 1.0`) on few-step Heun endpoints and Rectified Flow `t = 1` step-1, skipping unconditional forward passes cleanly.
- **Benjamini–Hochberg FDR ANOVA screening (`fdr_alpha=0.05`)** for zero-data paired-prompt calibration in `< 0.4s` CPU (even on `262,144D` Lumina-2 latents!).
- **New ComfyUI Node:** `SpectralDynamicCFGPatcher` (patches any ComfyUI `MODEL` via `set_model_sampler_cfg_function`).

```python
from spectral_schedules import spectral_cfg_from_preset

# Verified A100 presets: "sdxl_1024", "lumina2_1024", "cifar10_32", "imagenet_64", "flux_1024_prior"
sigmas, ws_sdxl = spectral_cfg_from_preset("sdxl_1024", N=6, w_scale=7.5, order=2)
taus, ws_lumina = spectral_cfg_from_preset("lumina2_1024", N=6, w_scale=5.0, mode="rf")
```

```bash
# CLI joint schedule + dynamic CFG weights
spectral-schedules --preset lumina2_1024 --mode rf --steps 6 --cfg-scale 5.0
spectral-schedules --preset sdxl_1024 --steps 6 --order 2 --cfg-scale 7.5 --json
```

<p align="center">
  <img src="docs/assets/fig5_cfg_edm_cifar10_m10000.png" width="100%" alt="Official EDM CIFAR-10 True CFG M=10,000 FID and visual comparison"/>
</p>

<p align="center">
  <img src="docs/assets/fig6_cfg_lumina2_flow_dit.png" width="100%" alt="Lumina-Image-2.0 2.6B Flow Matching DiT 1024x1024 benchmark"/>
</p>

| Benchmark (`A100-40GB`) | Constant CFG | LIG (`2404`) | DG-CFG (`2607`) | **OURS Spectral CFG** |
| :--- | :---: | :---: | :---: | :---: |
| **EDM CIFAR-10 (`M=10k`, Heun `N=4, w=3`)** | `415.35` (14 NFE) | `26.96` (9 NFE) | `26.49` (14 NFE) | **`12.49`** (**11 NFE**, **`33.3×` vs EDM**, **`2.12×` vs DG**) |
| **EDM CIFAR-10 (`M=10k`, Heun `N=4, w=5`)** | `665.82` (16/16 NaN) | `92.85` (2/16 NaN) | `110.23` (fried) | **`23.42`** (**11 NFE**, **16/16 crisp**, **`4.71×` vs DG**) |
| **EDM CIFAR-10 (`M=10k`, Heun `N=6, w=5`)** | `422.01` (22 NFE) | `11.73` (13 NFE) | `16.09` (22 NFE) | **`9.85`** (**19 NFE**, **`42.8×` vs EDM**, **#1 overall**) |
| **Lumina-Image-2.0 (`2.6B`, `N=6, w=5`)** | `11.26 dB`, `18.9%` clip | `15.48 dB` (misses 5/6) | `15.69 dB` (peaks last) | **`17.24 dB`** (`+6.0 dB`), **`0.75%` clip (`25×` lower!)** |
| **Lumina-Image-2.0 (`2.6B`, `N=8, w=9`)** | `10.13 dB`, `25.0%` clip | `15.33 dB`, LPIPS `0.507` | `15.75 dB`, LPIPS `0.466` | **`16.65 dB`, LPIPS `0.368`, CLIP `0.3806` (#1 ALL 3!)** |

---

## Honest Limitations

- **Learned per-checkpoint schedules vs. zero-parameter theory:** On 10-NFE CIFAR-10 `DPM-Solver++ 2M` (`4.64` vs `2.98` FID) and 10-NFE `VE Euler` (`13.67` vs `10.73` FID), our zero-parameter formula outperforms both `EDM` (`5.72` / `19.36`) and `LogLinear` (`6.46` / `20.13`), while hours of neural KLUB optimization (AYS) can capture nonlinear score curvature beyond second-order covariance.
- **Rectified Flow trajectory choice:** Use `free_step=False` when exact seed-matched alignment to a `t = 1` teacher trajectory is required; use `free_step=True` for maximum few-step sharpness and CLIP alignment.

---

## Running Tests & Offline Quickstart

```bash
pytest
python examples/quickstart_self_calibrated.py
```

## Citation

If you find this theory or library helpful in your research or production pipelines, please cite:

```bibtex
@misc{mane2026spectral,
  title     = {Exact Finite-N Spectral Discretization Theory and Zero-Parameter Optimal Schedules for Few-Step Diffusion and Rectified Flow},
  author    = {Mane, Pranay Nitin},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24743545},
  url       = {https://doi.org/10.5281/zenodo.24743545},
  note      = {Stylomo AI Technologies Private Limited. Code: https://github.com/pranay7863/spectral-schedules}
}

@misc{mane2026spectralcfg,
  title     = {Exact Finite-N Spectral Theory of Classifier-Free Guidance and Zero-Parameter Joint Schedules for Diffusion and Rectified Flow Transformers},
  author    = {Mane, Pranay Nitin},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24782468},
  url       = {https://doi.org/10.5281/zenodo.24782468},
  note      = {Stylomo AI Technologies Private Limited. Code: https://github.com/pranay7863/spectral-schedules}
}
```

## License

Released under the [MIT License](LICENSE) by **Stylomo AI Technologies Private Limited** ([https://stylomo.com](https://stylomo.com)).
