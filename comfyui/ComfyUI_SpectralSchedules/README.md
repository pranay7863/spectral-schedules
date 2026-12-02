# ComfyUI_SpectralSchedules

Drop-in **zero-parameter, order-matched Spectral Sampling Schedulers** for **ComfyUI** (SDXL, SD 1.5, Flux, SD3, custom LoRAs, and video diffusion) by **Stylomo AI Technologies Private Limited** ([stylomo.com](https://stylomo.com)).

## 1-Minute Installation

Copy this folder into your ComfyUI `custom_nodes` directory:

```bash
cp -r ComfyUI_SpectralSchedules /path/to/ComfyUI/custom_nodes/
```

No extra pip dependencies are required beyond ComfyUI's standard `torch` + `numpy` + `scipy` environment (automatically uses `spectral-schedules` if installed, or its embedded zero-dependency core otherwise).

## Included Nodes (`sampling/custom_sampling/sigmas`)

1. **`Spectral Karras Scheduler (Diffusion)`**
   - Drop-in replacement for `KarrasScheduler` / `AlignYourStepsScheduler` — wire directly into `SamplerCustom` or `SamplerCustomAdvanced`.
   - Select **`2nd-order (Heun / DPM++ 2M)`** for `heun`, `heunpp2`, `dpmpp_2m`, `dpmpp_2s_ancestral`, `uni_pc`, or **`1st-order (Euler / DDIM)`** for `euler` / `ddim`.
   - Automatically reads your loaded checkpoint's `sigma_min` / `sigma_max` and supports `denoise < 1.0` for img2img / inpainting.
2. **`Spectral Rectified Flow Scheduler (Flux / SD3)`**
   - Drop-in `SIGMAS` scheduler for Flow Matching models (`FLUX.1-dev`, `SD3`, `SD3.5`, `AuraFlow`, `InstaFlow`).
   - Toggle between **`Standard (tau_N = 1.0)`** (exact seed-matched fidelity) and **`Theorem 1' Free-Step (tau_N* < 1.0)`** (recovers 1 free step for maximum few-step sharpness & prompt alignment).
3. **`Spectral Spectrum Calibrator (Zero-Data)`** *(optional, for exact per-LoRA / custom-resolution calibration)*
   - Feed any `LATENT` batch of `4–32` generated latents once → computes the exact full-rank Channel-PCA + Spatial-DCT covariance spectrum in `< 0.1s` CPU and feeds it directly into either scheduler node!
