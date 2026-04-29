from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.GroupNorm(8, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ConvVAE(nn.Module):
    def __init__(self, latent_channels: int = 4, base_channels: int = 64) -> None:
        super().__init__()
        c = base_channels
        self.latent_channels = latent_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(1, c, 3, padding=1),
            ResBlock(c),
            nn.Conv2d(c, c * 2, 4, stride=2, padding=1),
            ResBlock(c * 2),
            nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1),
            ResBlock(c * 4),
            nn.GroupNorm(8, c * 4),
            nn.SiLU(),
        )
        self.to_mu = nn.Conv2d(c * 4, latent_channels, 3, padding=1)
        self.to_logvar = nn.Conv2d(c * 4, latent_channels, 3, padding=1)
        self.from_latent = nn.Conv2d(latent_channels, c * 4, 3, padding=1)
        self.decoder = nn.Sequential(
            ResBlock(c * 4),
            nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1),
            ResBlock(c * 2),
            nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1),
            ResBlock(c),
            nn.GroupNorm(8, c),
            nn.SiLU(),
            nn.Conv2d(c, 1, 3, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.to_mu(h), self.to_logvar(h).clamp(-12, 8)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.from_latent(z))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar, z


def vae_loss(recon: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, beta_kl: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    recon_loss = F.mse_loss(recon, x)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta_kl * kl, recon_loss, kl
