# Copyright (c) 2026 Amazon.com, Inc. or its affiliates
# SPDX-License-Identifier: MIT
"""Small helpers that let ``configs/train.yaml`` follow the recipe the released weights were trained with.

MONAI's ``SupervisedTrainer`` covers the loop, but not the v-prediction target, the learning-rate schedule, gradient
clipping, or an exponential moving average (EMA) of the weights, so those four pieces live here.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable

import torch
from ignite.engine import Events
from monai.engines import DiffusionPrepareBatch, IterationEvents
from torch import nn


class VelocityPrepareBatch(DiffusionPrepareBatch):
    """``DiffusionPrepareBatch`` whose loss target depends on the scheduler's ``prediction_type``.

    ``"epsilon"`` gives the added noise, as in ``DiffusionPrepareBatch``. ``"v_prediction"`` gives the velocity
    ``v = sqrt(alpha_bar_t) * noise - sqrt(1 - alpha_bar_t) * x_0`` (Salimans & Ho 2022), computed by the scheduler, so it
    follows the zero-terminal-SNR schedule once that has been applied to the scheduler.
    """

    def __init__(self, num_train_timesteps: int, scheduler, condition_name: str | None = None) -> None:
        super().__init__(num_train_timesteps=num_train_timesteps, condition_name=condition_name)
        self.scheduler = scheduler

    def get_target(self, images: torch.Tensor, noise: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        if str(self.scheduler.prediction_type) in ("v_prediction", "DDPMPredictionType.V_PREDICTION"):
            return self.scheduler.get_velocity(images, noise, timesteps)
        return noise


def cosine_with_warmup(warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    """Learning-rate multiplier: linear warmup for ``warmup_steps``, then half-cosine decay to 0 at ``total_steps``.

    Same schedule as ``diffusers.optimization.get_cosine_schedule_with_warmup``. Use with ``LambdaLR``.
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


class GradientClip:
    """Ignite handler: clip the gradient norm after backward and before the optimizer step.

    Needs ``amp: false``. With mixed precision the gradients are still scaled at this point, so the threshold would be wrong.
    """

    def __init__(self, network: nn.Module, max_norm: float = 1.0) -> None:
        self.network = network
        self.max_norm = max_norm

    def attach(self, engine) -> None:
        engine.add_event_handler(IterationEvents.BACKWARD_COMPLETED, self)

    def __call__(self, engine) -> None:
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_norm)


class EMA:
    """Ignite handler keeping an exponential moving average of the network weights.

    The decay warms up as ``1 - (1 + n) ** -power`` and is capped at ``decay``, like ``diffusers.training_utils.EMAModel``
    (with ``use_ema_warmup=True``). The released weights are this average, not the raw training weights. ``self.model`` is
    the averaged copy; save it with ``CheckpointSaver`` and use it for sampling.
    """

    def __init__(self, network: nn.Module, decay: float = 0.9999, power: float = 0.75) -> None:
        self.network = network
        self.model = copy.deepcopy(network).eval().requires_grad_(False)
        self.decay = decay
        self.power = power
        self.steps = 0

    def attach(self, engine) -> None:
        engine.add_event_handler(Events.ITERATION_COMPLETED, self)

    @torch.no_grad()
    def __call__(self, engine) -> None:
        self.steps += 1
        n = self.steps - 1
        decay = 0.0 if n <= 0 else min(self.decay, 1.0 - (1.0 + n) ** -self.power)
        for ema_p, p in zip(self.model.parameters(), self.network.parameters()):
            ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)
        for ema_b, b in zip(self.model.buffers(), self.network.buffers()):
            ema_b.copy_(b)
