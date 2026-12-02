"""
sdxl_diffusers_example.py
=========================
Drop-in zero-data self-calibrated spectral schedule for SDXL 1024x1024 with Hugging Face diffusers.

Requires: `pip install "spectral-schedules[diffusers]" transformers accelerate`
"""

import torch
from diffusers import HeunDiscreteScheduler, StableDiffusionXLPipeline

from spectral_schedules import (
    configure_diffusers_scheduler,
    estimate_spectrum_from_samples,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32

    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        torch_dtype=dtype,
        use_safetensors=True,
    ).to(device)
    pipe.scheduler = HeunDiscreteScheduler.from_config(pipe.scheduler.config)

    # 1. Self-calibrate ONCE from a small batch of generated latents (zero training data!)
    calib_prompts = [
        "a cinematic portrait of a red fox in winter snow",
        "an antique brass telescope on a wooden desk",
        "neon rain reflections on a Tokyo street at night",
        "a sailboat crossing dramatic ocean waves at sunset",
    ] * 4  # K = 16..32 latents is sufficient for 65,536D SDXL latents
    latents = []
    with torch.no_grad():
        for i, p in enumerate(calib_prompts):
            gen = torch.Generator(device=device).manual_seed(100 + i)
            out = pipe(p, num_inference_steps=20, output_type="latent", generator=gen)
            latents.append(out.images.float().cpu())
    ref_latents = torch.cat(latents, dim=0)  # (K, 4, 128, 128)

    eigvals, _, _ = estimate_spectrum_from_samples(ref_latents)

    # 2. Generate in just N = 6 Heun steps (11 NFE) with our zero-parameter CF_q2 schedule
    sigmas = configure_diffusers_scheduler(pipe.scheduler, num_inference_steps=6, eigvals=eigvals, order=2)
    print("Self-calibrated SDXL Heun N=6 sigmas:", [round(s, 4) for s in sigmas])

    gen = torch.Generator(device=device).manual_seed(42)
    img = pipe(
        "a red fox sitting in sunlit winter snow, ultra detailed wildlife photography",
        num_inference_steps=6,
        sigmas=sigmas,
        generator=gen,
    ).images[0]
    img.save("sdxl_heun_N6_spectral.png")
    print("Saved sdxl_heun_N6_spectral.png")


if __name__ == "__main__":
    main()
