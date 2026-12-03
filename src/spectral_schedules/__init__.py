"""
spectral-schedules
==================
Zero-parameter, self-calibrated optimal sampling schedules for few-step diffusion
and Rectified Flow models.

Developed by Stylomo AI Technologies Private Limited (https://stylomo.com).
"""

from .cfg import (
    cfg_spectrum_from_preset,
    estimate_cfg_spectrum_single_batch,
    estimate_paired_cfg_spectra,
    euler_cfg_flip_threshold,
    joint_spectral_cfg_schedule,
    spectral_cfg_from_preset,
    spectral_cfg_weights,
)
from .core import (
    dpmpp_2m_step_edm,
    estimate_energy_gamma,
    estimate_spectrum_from_samples,
    heun_transfer_factor,
    karras_grid,
    spectral_karras_sigmas,
    spectral_rf_timesteps,
    theoretical_beta_star,
    theoretical_rho_star,
)
from .diffusers_integration import (
    configure_diffusers_scheduler,
    get_diffusers_sigmas,
    get_rectified_flow_timesteps,
)
from .presets import (
    PRESETS,
    SpectralPreset,
    get_preset_spectrum,
    list_presets,
    make_powerlaw_spectrum,
    spectral_rf_from_preset,
    spectral_sigmas_from_preset,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "estimate_spectrum_from_samples",
    "estimate_energy_gamma",
    "theoretical_beta_star",
    "theoretical_rho_star",
    "heun_transfer_factor",
    "karras_grid",
    "spectral_karras_sigmas",
    "spectral_rf_timesteps",
    "dpmpp_2m_step_edm",
    "euler_cfg_flip_threshold",
    "estimate_paired_cfg_spectra",
    "estimate_cfg_spectrum_single_batch",
    "cfg_spectrum_from_preset",
    "spectral_cfg_weights",
    "joint_spectral_cfg_schedule",
    "spectral_cfg_from_preset",
    "get_diffusers_sigmas",
    "configure_diffusers_scheduler",
    "get_rectified_flow_timesteps",
    "PRESETS",
    "SpectralPreset",
    "list_presets",
    "make_powerlaw_spectrum",
    "get_preset_spectrum",
    "spectral_sigmas_from_preset",
    "spectral_rf_from_preset",
]
