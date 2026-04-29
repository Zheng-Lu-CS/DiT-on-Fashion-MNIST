from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from torchvision.utils import make_grid, save_image

from src.data import FASHION_MNIST_CLASSES, denormalize


@torch.no_grad()
def save_final_samples(vae, samples: torch.Tensor, path: Path, nrow: int = 8) -> None:
    images = vae.decode(samples).detach().cpu()
    save_image(denormalize(images), path, nrow=nrow)


@torch.no_grad()
def save_denoise_grid(vae, history: list[torch.Tensor], path: Path, rows: int, steps_to_show: int) -> None:
    if not history:
        return
    device = next(vae.parameters()).device
    rows = min(rows, history[0].shape[0])
    indices = np.linspace(0, len(history) - 1, steps_to_show, dtype=int).tolist()
    frames = []
    for sample_idx in range(rows):
        latents = torch.cat([history[i][sample_idx : sample_idx + 1] for i in indices], dim=0).to(device)
        frames.append(denormalize(vae.decode(latents)))
    grid = make_grid(torch.cat(frames, dim=0), nrow=steps_to_show, padding=2)
    save_image(grid, path)


@torch.no_grad()
def save_latent_interpolation(vae, loader, device: torch.device, path: Path, steps: int = 12) -> None:
    batch = next(iter(loader))
    x, y = batch[0].to(device), batch[1].to(device)
    first = 0
    second = int((y != y[first]).nonzero(as_tuple=False)[0].item()) if (y != y[first]).any() else 1
    mu, _ = vae.encode(x[[first, second]])
    alphas = torch.linspace(0, 1, steps, device=device)
    z = torch.stack([(1 - a) * mu[0] + a * mu[1] for a in alphas], dim=0)
    decoded = denormalize(vae.decode(z).cpu())
    save_image(decoded, path, nrow=steps)


@torch.no_grad()
def save_latent_heatmap(vae, loader, device: torch.device, path: Path, max_batches: int = 32) -> None:
    latents = []
    labels = []
    for i, (x, y) in enumerate(loader):
        if i >= max_batches:
            break
        x = x.to(device)
        mu, _ = vae.encode(x)
        latents.append(mu.cpu())
        labels.append(y)
    z = torch.cat(latents, dim=0)
    labels_t = torch.cat(labels, dim=0)
    mean_abs = z.abs().mean(dim=0).numpy()
    variance = z.var(dim=0).numpy()
    class_norms = []
    for cls in range(10):
        mask = labels_t == cls
        if mask.any():
            class_norms.append(z[mask].pow(2).mean(dim=(1, 2, 3)).sqrt().mean().item())
        else:
            class_norms.append(0.0)

    fig, axes = plt.subplots(2, max(4, z.shape[1]), figsize=(3 * max(4, z.shape[1]), 7))
    for c in range(z.shape[1]):
        sns.heatmap(mean_abs[c], ax=axes[0, c], cmap="mako", cbar=False)
        axes[0, c].set_title(f"|z| mean ch {c}")
        axes[0, c].axis("off")
        sns.heatmap(variance[c], ax=axes[1, c], cmap="rocket", cbar=False)
        axes[1, c].set_title(f"var ch {c}")
        axes[1, c].axis("off")
    for c in range(z.shape[1], axes.shape[1]):
        axes[0, c].axis("off")
        axes[1, c].axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)

    class_path = path.with_name(path.stem + "_class_norms.png")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(FASHION_MNIST_CLASSES, class_norms, color="#4c78a8")
    ax.set_ylabel("mean latent norm")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    fig.savefig(class_path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def save_attention_focus(model, vae, loader, diffusion, device: torch.device, path: Path) -> None:
    x, y = next(iter(loader))
    x = x[:1].to(device)
    y = y[:1].to(device)
    mu, _ = vae.encode(x)
    t = torch.full((1,), diffusion.timesteps // 2, device=device, dtype=torch.long)
    noisy = diffusion.q_sample(mu, t)
    _ = model(noisy, t, y, capture_attn=True)
    attn = None
    for block in reversed(model.blocks):
        if block.attn.last_attn is not None:
            attn = block.attn.last_attn
            break
    if attn is None:
        raise RuntimeError("No attention map was captured.")
    focus = attn.mean(dim=1).mean(dim=1)[0].reshape(model.latent_size, model.latent_size).cpu().numpy()
    recon = denormalize(vae.decode(mu).cpu())[0, 0].numpy()

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    axes[0].imshow(denormalize(x.cpu())[0, 0], cmap="gray")
    axes[0].set_title("input")
    axes[1].imshow(recon, cmap="gray")
    axes[1].set_title("VAE recon")
    sns.heatmap(focus, ax=axes[2], cmap="viridis", cbar=True)
    axes[2].set_title("DiT attention focus")
    for ax in axes[:2]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


@torch.no_grad()
def sample_and_save(model, vae, diffusion, cfg: dict[str, Any], device: torch.device, dirs: dict[str, Path]) -> None:
    vis_cfg = cfg["visualization"]
    diff_cfg = cfg["diffusion"]
    count = int(vis_cfg.get("num_samples", 64))
    labels = torch.arange(count, device=device) % 10
    shape = (count, vae.latent_channels, model.latent_size, model.latent_size)
    if diff_cfg.get("sampler", "ddim") == "ddpm":
        samples, history = diffusion.sample_ddpm(model, shape, labels, float(diff_cfg.get("cfg_scale", 1.0)))
    else:
        samples, history = diffusion.sample_ddim(
            model,
            shape,
            labels,
            sampling_steps=int(diff_cfg.get("sampling_steps", 100)),
            eta=float(diff_cfg.get("eta", 0.0)),
            cfg_scale=float(diff_cfg.get("cfg_scale", 1.0)),
        )
    save_final_samples(vae, samples, dirs["samples"] / "final_samples.png", nrow=8)
    save_denoise_grid(
        vae,
        history,
        dirs["samples"] / "denoise_grid.png",
        rows=int(vis_cfg.get("denoise_rows", 8)),
        steps_to_show=int(vis_cfg.get("denoise_steps_to_show", 8)),
    )
