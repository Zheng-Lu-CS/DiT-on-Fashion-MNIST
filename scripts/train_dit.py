from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data import build_dataloaders
from src.diffusion import GaussianDiffusion
from src.dit import DiT
from src.train_utils import (
    EMA,
    EarlyStopper,
    WarmupCosineLR,
    autocast_context,
    ensure_dirs,
    find_checkpoint,
    load_checkpoint,
    load_config,
    make_grad_scaler,
    parse_args,
    resolve_device,
    save_checkpoint,
    set_seed,
)
from src.vae import ConvVAE


@torch.no_grad()
def encode_mu(vae, x):
    mu, _ = vae.encode(x)
    return mu


def evaluate(model, vae, diffusion, loader, device, cfg):
    model.eval()
    total = count = 0.0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            z = encode_mu(vae, x)
            with autocast_context(device, cfg):
                loss = diffusion.training_losses(model, z, y)
            total += loss.item() * x.shape[0]
            count += x.shape[0]
    return total / count


def main() -> Path:
    args = parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(cfg)
    train_loader, val_loader, _ = build_dataloaders(cfg)

    vae = ConvVAE(
        latent_channels=int(cfg["vae"]["latent_channels"]),
        base_channels=int(cfg["vae"]["base_channels"]),
    ).to(device)
    vae_ckpt = dirs["checkpoints"] / "best_vae.pt"
    if not vae_ckpt.exists():
        vae_ckpt = dirs["checkpoints"] / "latest_vae.pt"
    if not vae_ckpt.exists():
        raise FileNotFoundError("No VAE checkpoint found. Run scripts/train_vae.py first.")
    load_checkpoint(vae_ckpt, vae, map_location=device)
    vae.eval().requires_grad_(False)

    model = DiT(
        latent_channels=int(cfg["vae"]["latent_channels"]),
        latent_size=7,
        hidden_size=int(cfg["dit"]["hidden_size"]),
        depth=int(cfg["dit"]["depth"]),
        num_heads=int(cfg["dit"]["num_heads"]),
        mlp_ratio=float(cfg["dit"]["mlp_ratio"]),
        class_dropout_prob=float(cfg["dit"]["class_dropout_prob"]),
    ).to(device)
    if cfg["runtime"].get("compile", False) and hasattr(torch, "compile"):
        model = torch.compile(model)

    diffusion = GaussianDiffusion(int(cfg["diffusion"]["timesteps"]), device=device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["dit"]["lr"]),
        weight_decay=float(cfg["dit"]["weight_decay"]),
    )
    total_steps = len(train_loader) * int(cfg["dit"]["epochs"])
    warmup_steps = len(train_loader) * int(cfg["dit"]["warmup_epochs"])
    min_lr_ratio = float(cfg["dit"]["min_lr"]) / float(cfg["dit"]["lr"])
    scheduler = WarmupCosineLR(optimizer, warmup_steps, total_steps, min_lr_ratio)
    scaler = make_grad_scaler(device, cfg)
    stopper = EarlyStopper(patience=int(cfg["dit"]["patience"]))
    ema = EMA(model, decay=float(cfg["dit"]["ema_decay"]))
    writer = SummaryWriter(dirs["logs"] / "dit")

    start_epoch = 0
    best = float("inf")
    ckpt_path = find_checkpoint(dirs["checkpoints"], "dit", args.resume)
    if ckpt_path and ckpt_path.exists():
        checkpoint = load_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, stopper, ema, map_location=device)
        start_epoch = int(checkpoint["epoch"]) + 1
        best = float(checkpoint.get("best_metric", best))
        print(f"Resumed DiT from {ckpt_path} at epoch {start_epoch}.")

    global_step = scheduler.last_epoch + 1
    for epoch in range(start_epoch, int(cfg["dit"]["epochs"])):
        model.train()
        pbar = tqdm(train_loader, desc=f"DiT epoch {epoch + 1}")
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                z = encode_mu(vae, x)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, cfg):
                loss = diffusion.training_losses(model, z, y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["dit"]["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            ema.update(model)
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            if global_step % int(cfg["runtime"]["log_every"]) == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/lr", lr, global_step)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
            global_step += 1

        with ema.average_parameters(model):
            val_loss = evaluate(model, vae, diffusion, val_loader, device, cfg)
        writer.add_scalar("val/loss", val_loss, epoch)
        print(f"DiT val noise MSE={val_loss:.5f}")

        should_stop = stopper.step(val_loss)
        latest = dirs["checkpoints"] / "latest_dit.pt"
        save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch, min(best, val_loss), cfg, stopper, ema)
        if val_loss < best:
            best = val_loss
            save_checkpoint(dirs["checkpoints"] / "best_dit.pt", model, optimizer, scheduler, scaler, epoch, best, cfg, stopper, ema)
        if (epoch + 1) % int(cfg["runtime"]["save_every_epochs"]) == 0:
            save_checkpoint(dirs["checkpoints"] / f"dit_epoch_{epoch + 1}.pt", model, optimizer, scheduler, scaler, epoch, best, cfg, stopper, ema)
        if should_stop:
            print("DiT early stopping triggered.")
            break

    writer.close()
    return dirs["checkpoints"] / "best_dit.pt"


if __name__ == "__main__":
    main()
