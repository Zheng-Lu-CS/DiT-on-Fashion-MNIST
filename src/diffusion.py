from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0.0001, 0.9999)


def extract(values: torch.Tensor, t: torch.Tensor, x_shape: tuple[int, ...]) -> torch.Tensor:
    out = values.gather(0, t).float()
    return out.reshape(t.shape[0], *((1,) * (len(x_shape) - 1)))


class GaussianDiffusion:
    def __init__(self, timesteps: int = 1000, device: torch.device | str = "cpu") -> None:
        self.timesteps = timesteps
        betas = cosine_beta_schedule(timesteps).to(device)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        self.betas = betas
        self.alphas = alphas
        self.alphas_cumprod = alphas_cumprod
        self.alphas_cumprod_prev = alphas_cumprod_prev
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)
        self.sqrt_recip_alphas = torch.sqrt(1.0 / alphas)
        self.posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)

    def q_sample(self, x_start: torch.Tensor, t: torch.Tensor, noise: torch.Tensor | None = None) -> torch.Tensor:
        if noise is None:
            noise = torch.randn_like(x_start)
        return extract(self.sqrt_alphas_cumprod, t, x_start.shape) * x_start + extract(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape
        ) * noise

    def training_losses(self, model: torch.nn.Module, x_start: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        t = torch.randint(0, self.timesteps, (x_start.shape[0],), device=x_start.device).long()
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        pred = model(x_noisy, t, labels)
        return F.mse_loss(pred, noise)

    @torch.no_grad()
    def p_sample(self, model_fn: Callable, x: torch.Tensor, t: torch.Tensor, labels: torch.Tensor, cfg_scale: float) -> torch.Tensor:
        betas_t = extract(self.betas, t, x.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)
        sqrt_recip_alphas_t = extract(self.sqrt_recip_alphas, t, x.shape)
        pred_noise = model_fn(x, t, labels, cfg_scale)
        model_mean = sqrt_recip_alphas_t * (x - betas_t * pred_noise / sqrt_one_minus_alphas_cumprod_t)
        posterior_variance_t = extract(self.posterior_variance, t, x.shape)
        noise = torch.randn_like(x)
        nonzero_mask = (t != 0).float().reshape(x.shape[0], *((1,) * (len(x.shape) - 1)))
        return model_mean + nonzero_mask * torch.sqrt(posterior_variance_t) * noise

    @torch.no_grad()
    def sample_ddpm(self, model: torch.nn.Module, shape: tuple[int, ...], labels: torch.Tensor, cfg_scale: float = 1.0) -> tuple[torch.Tensor, list[torch.Tensor]]:
        device = labels.device
        x = torch.randn(shape, device=device)
        history = []
        for i in reversed(range(self.timesteps)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            x = self.p_sample(model.forward_with_cfg, x, t, labels, cfg_scale)
            history.append(x.detach().cpu())
        return x, history

    @torch.no_grad()
    def sample_ddim(
        self,
        model: torch.nn.Module,
        shape: tuple[int, ...],
        labels: torch.Tensor,
        sampling_steps: int = 100,
        eta: float = 0.0,
        cfg_scale: float = 1.0,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        device = labels.device
        times = torch.linspace(self.timesteps - 1, 0, sampling_steps, device=device).long()
        x = torch.randn(shape, device=device)
        history = []
        for idx, time in enumerate(times):
            t = torch.full((shape[0],), int(time.item()), device=device, dtype=torch.long)
            eps = model.forward_with_cfg(x, t, labels, cfg_scale)
            alpha = extract(self.alphas_cumprod, t, x.shape)
            x0 = (x - torch.sqrt(1 - alpha) * eps) / torch.sqrt(alpha)
            if idx == len(times) - 1:
                x = x0
            else:
                next_t = torch.full((shape[0],), int(times[idx + 1].item()), device=device, dtype=torch.long)
                alpha_next = extract(self.alphas_cumprod, next_t, x.shape)
                sigma = eta * torch.sqrt((1 - alpha_next) / (1 - alpha) * (1 - alpha / alpha_next))
                direction = torch.sqrt(torch.clamp(1 - alpha_next - sigma**2, min=0.0)) * eps
                x = torch.sqrt(alpha_next) * x0 + direction
                if eta > 0:
                    x = x + sigma * torch.randn_like(x)
            history.append(x.detach().cpu())
        return x, history
