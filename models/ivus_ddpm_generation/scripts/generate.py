# Copyright (c) 2026 Amazon.com, Inc. or its affiliates
# SPDX-License-Identifier: MIT
"""Batched sampling loop that writes synthetic IVUS frames to PNG files."""

from __future__ import annotations

import json
import os

import numpy as np
import torch
from PIL import Image


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """Map model space [-1, 1] -> uint8 [0, 255]; returns [B, H, W]."""
    x = ((x.float().clamp(-1.0, 1.0) + 1.0) / 2.0).cpu().numpy()[:, 0]
    return np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)


def rescale_zero_terminal_snr(betas: torch.Tensor) -> torch.Tensor:
    """Rescale a beta schedule so the last timestep is pure noise (zero terminal SNR).

    Algorithm 1 of Lin et al., "Common Diffusion Noise Schedules and Sample Steps are Flawed" (2024): shift and
    scale ``sqrt(alpha_bar)`` so that it ends at exactly 0 while keeping its first value. This is the same
    computation as ``diffusers.DDPMScheduler(rescale_betas_zero_snr=True)``, which the weights were trained with.
    """
    alphas_bar_sqrt = torch.cumprod(1.0 - betas, dim=0).sqrt()
    first, last = alphas_bar_sqrt[0].clone(), alphas_bar_sqrt[-1].clone()
    alphas_bar_sqrt = (alphas_bar_sqrt - last) * (first / (first - last))
    alphas_bar = alphas_bar_sqrt**2
    alphas = torch.cat([alphas_bar[0:1], alphas_bar[1:] / alphas_bar[:-1]])
    return 1.0 - alphas


def apply_zero_terminal_snr(scheduler) -> None:
    """Replace a MONAI scheduler's noise schedule with its zero-terminal-SNR version, in place.

    MONAI's schedulers have no such option, but their ``step()`` only reads ``alphas_cumprod``, so overwriting it
    reproduces the training schedule. After this call ``scheduler.alphas_cumprod[-1] == 0``. Use it only with
    ``prediction_type: v_prediction`` (epsilon prediction is undefined at SNR 0) and ``clip_sample: false``.
    """
    betas = rescale_zero_terminal_snr(scheduler.betas.double()).to(scheduler.betas.dtype)
    scheduler.betas = betas
    scheduler.alphas = 1.0 - betas
    scheduler.alphas_cumprod = torch.cumprod(scheduler.alphas, dim=0)


def set_timesteps(scheduler, num_inference_steps: int, timestep_spacing: str = "leading") -> None:
    """Set the sampling timesteps independently of the installed MONAI version.

    ``"leading"`` gives ``[T - T//n, ..., T//n, 0]`` (e.g. ``[900, 800, ..., 0]`` for T=1000, n=10): the spacing
    an epsilon-prediction model was trained and evaluated with, identical to diffusers' default and to MONAI < 1.6.
    ``"trailing"`` gives ``[T-1, T-1-T//n, ..., T//n - 1]`` (e.g. ``[999, 899, ..., 99]``): it always visits the
    final, noisiest timestep, which a zero-terminal-SNR model needs. MONAI >= 1.6 changed
    ``DDIMScheduler.set_timesteps`` to ``linspace(T-1, 0, n)``; ``"monai"`` keeps whatever the installed scheduler
    produces. MONAI's DDIM ``step()`` always moves back by ``T // n``, which matches ``"leading"`` and
    ``"trailing"`` when ``n`` divides ``T``.
    """
    scheduler.set_timesteps(num_inference_steps)
    if timestep_spacing in ("leading", "trailing"):
        train_steps = scheduler.num_train_timesteps
        if train_steps % num_inference_steps:
            raise ValueError(f"num_inference_steps must divide {train_steps} for {timestep_spacing!r} spacing")
        ratio = train_steps // num_inference_steps
        if timestep_spacing == "leading":
            offset = int(getattr(scheduler, "steps_offset", 0))
            ts = torch.arange(0, num_inference_steps, dtype=torch.long).flip(0) * ratio + offset
        else:
            ts = torch.arange(train_steps - 1, -1, -ratio, dtype=torch.long)
        scheduler.timesteps = ts.to(scheduler.timesteps.device)
    elif timestep_spacing != "monai":
        raise ValueError(f"timestep_spacing must be 'leading', 'trailing' or 'monai', got {timestep_spacing!r}")


@torch.no_grad()
def generate(
    network: torch.nn.Module,
    inferer,
    scheduler,
    output_dir: str,
    num_samples: int = 16,
    batch_size: int = 16,
    image_size: int = 256,
    num_inference_steps: int = 100,
    seed: int = 0,
    device: torch.device | str = "cpu",
    verbose: bool = False,
    timestep_spacing: str = "leading",
    zero_terminal_snr: bool = False,
) -> list[str]:
    """Sample ``num_samples`` frames and save them as 8-bit grayscale PNGs.

    Noise for each batch is drawn on the CPU from ``torch.Generator().manual_seed(seed + i)`` (``i`` = index of
    the batch's first sample), so outputs are reproducible across CPU/CUDA/MPS up to floating-point drift.
    """
    if num_samples < 1 or batch_size < 1:
        raise ValueError("num_samples and batch_size must be >= 1")
    if zero_terminal_snr:
        if timestep_spacing == "leading":
            raise ValueError("zero_terminal_snr needs timestep_spacing 'trailing': 'leading' never visits t = T-1")
        apply_zero_terminal_snr(scheduler)
    os.makedirs(output_dir, exist_ok=True)
    network.eval()
    set_timesteps(scheduler, num_inference_steps, timestep_spacing)
    paths = []
    for i in range(0, num_samples, batch_size):
        b = min(batch_size, num_samples - i)
        g = torch.Generator(device="cpu").manual_seed(seed + i)
        noise = torch.randn((b, 1, image_size, image_size), generator=g).to(device)
        x = inferer.sample(input_noise=noise, diffusion_model=network, scheduler=scheduler, verbose=verbose)
        for k, im in enumerate(to_uint8(x)):
            p = os.path.join(output_dir, f"synthetic_{seed}_{i + k:05d}.png")
            Image.fromarray(im, mode="L").save(p)
            paths.append(p)
    with open(os.path.join(output_dir, "generation.json"), "w") as fh:
        json.dump(
            {
                "num_samples": num_samples,
                "batch_size": batch_size,
                "num_inference_steps": num_inference_steps,
                "seed": seed,
                "scheduler": type(scheduler).__name__,
                "timestep_spacing": timestep_spacing,
                "zero_terminal_snr": zero_terminal_snr,
                "timesteps": scheduler.timesteps.tolist(),
                "notice": "Synthetic IVUS images for research use only; not for clinical use.",
            },
            fh,
            indent=2,
        )
    return paths
