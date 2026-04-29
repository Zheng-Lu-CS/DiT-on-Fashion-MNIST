from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data import build_dataloaders, denormalize
from src.train_utils import (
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
from src.vae import ConvVAE, vae_loss


def evaluate(model, loader, device, cfg):
    model.eval()
    total = total_recon = total_kl = count = 0.0
    beta = float(cfg["vae"]["beta_kl"])
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            with autocast_context(device, cfg):
                recon, mu, logvar, _ = model(x)
                loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, beta)
            bs = x.shape[0]
            total += loss.item() * bs
            total_recon += recon_loss.item() * bs
            total_kl += kl.item() * bs
            count += bs
    return total / count, total_recon / count, total_kl / count


def main() -> Path:
    args = parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(cfg)
    train_loader, val_loader, _ = build_dataloaders(cfg)

    model = ConvVAE(
        latent_channels=int(cfg["vae"]["latent_channels"]),
        base_channels=int(cfg["vae"]["base_channels"]),
    ).to(device)
    if cfg["runtime"].get("compile", False) and hasattr(torch, "compile"):
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["vae"]["lr"]),
        weight_decay=float(cfg["vae"]["weight_decay"]),
    )
    total_steps = len(train_loader) * int(cfg["vae"]["epochs"])
    warmup_steps = len(train_loader) * int(cfg["vae"]["warmup_epochs"])
    min_lr_ratio = float(cfg["vae"]["min_lr"]) / float(cfg["vae"]["lr"])
    scheduler = WarmupCosineLR(optimizer, warmup_steps, total_steps, min_lr_ratio)
    scaler = make_grad_scaler(device, cfg)
    stopper = EarlyStopper(patience=int(cfg["vae"]["patience"]))
    writer = SummaryWriter(dirs["logs"] / "vae")

    start_epoch = 0
    best = float("inf")
    ckpt_path = find_checkpoint(dirs["checkpoints"], "vae", args.resume)
    if ckpt_path and ckpt_path.exists():
        checkpoint = load_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, stopper, map_location=device)
        start_epoch = int(checkpoint["epoch"]) + 1
        best = float(checkpoint.get("best_metric", best))
        print(f"Resumed VAE from {ckpt_path} at epoch {start_epoch}.")

    global_step = scheduler.last_epoch + 1
    for epoch in range(start_epoch, int(cfg["vae"]["epochs"])):
        model.train()
        pbar = tqdm(train_loader, desc=f"VAE epoch {epoch + 1}")
        for x, _ in pbar:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, cfg):
                recon, mu, logvar, _ = model(x)
                loss, recon_loss, kl = vae_loss(recon, x, mu, logvar, float(cfg["vae"]["beta_kl"]))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["vae"]["grad_clip"]))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            lr = scheduler.get_last_lr()[0]
            if global_step % int(cfg["runtime"]["log_every"]) == 0:
                writer.add_scalar("train/loss", loss.item(), global_step)
                writer.add_scalar("train/recon", recon_loss.item(), global_step)
                writer.add_scalar("train/kl", kl.item(), global_step)
                writer.add_scalar("train/lr", lr, global_step)
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.2e}")
            global_step += 1

        val_loss, val_recon, val_kl = evaluate(model, val_loader, device, cfg)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/recon", val_recon, epoch)
        writer.add_scalar("val/kl", val_kl, epoch)
        print(f"VAE val loss={val_loss:.5f} recon={val_recon:.5f} kl={val_kl:.5f}")

        should_stop = stopper.step(val_loss)
        latest = dirs["checkpoints"] / "latest_vae.pt"
        save_checkpoint(latest, model, optimizer, scheduler, scaler, epoch, min(best, val_loss), cfg, stopper)
        if val_loss < best:
            best = val_loss
            save_checkpoint(dirs["checkpoints"] / "best_vae.pt", model, optimizer, scheduler, scaler, epoch, best, cfg, stopper)
            with torch.no_grad():
                sample_x, _ = next(iter(val_loader))
                sample_x = sample_x[:16].to(device)
                sample_recon, _, _, _ = model(sample_x)
                writer.add_images("val/recon", denormalize(sample_recon), epoch)
        if (epoch + 1) % int(cfg["runtime"]["save_every_epochs"]) == 0:
            save_checkpoint(dirs["checkpoints"] / f"vae_epoch_{epoch + 1}.pt", model, optimizer, scheduler, scaler, epoch, best, cfg, stopper)
        if should_stop:
            print("VAE early stopping triggered.")
            break

    writer.close()
    return dirs["checkpoints"] / "best_vae.pt"


if __name__ == "__main__":
    main()
