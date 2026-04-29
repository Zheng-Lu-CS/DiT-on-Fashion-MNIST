from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from src.diffusion import GaussianDiffusion
from src.dit import DiT
from src.train_utils import EMA, ensure_dirs, load_checkpoint, load_config, parse_args, resolve_device, set_seed
from src.vae import ConvVAE
from src.visualize import sample_and_save


def load_models(cfg, dirs, device, checkpoint_arg=""):
    vae = ConvVAE(
        latent_channels=int(cfg["vae"]["latent_channels"]),
        base_channels=int(cfg["vae"]["base_channels"]),
    ).to(device)
    vae_path = dirs["checkpoints"] / "best_vae.pt"
    if not vae_path.exists():
        vae_path = dirs["checkpoints"] / "latest_vae.pt"
    load_checkpoint(vae_path, vae, map_location=device)
    vae.eval().requires_grad_(False)

    model = DiT(
        latent_channels=int(cfg["vae"]["latent_channels"]),
        latent_size=7,
        hidden_size=int(cfg["dit"]["hidden_size"]),
        depth=int(cfg["dit"]["depth"]),
        num_heads=int(cfg["dit"]["num_heads"]),
        mlp_ratio=float(cfg["dit"]["mlp_ratio"]),
        class_dropout_prob=0.0,
    ).to(device)
    dit_path = Path(checkpoint_arg) if checkpoint_arg else dirs["checkpoints"] / "best_dit.pt"
    if not dit_path.exists():
        dit_path = dirs["checkpoints"] / "latest_dit.pt"
    checkpoint = load_checkpoint(dit_path, model, map_location=device)
    if "ema" in checkpoint:
        ema = EMA(model, decay=float(cfg["dit"]["ema_decay"]))
        ema.load_state_dict(checkpoint["ema"])
        ema.copy_to(model)
    model.eval()
    return model, vae


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(cfg)
    model, vae = load_models(cfg, dirs, device, args.checkpoint)
    diffusion = GaussianDiffusion(int(cfg["diffusion"]["timesteps"]), device=device)
    sample_and_save(model, vae, diffusion, cfg, device, dirs)
    print(f"Saved samples to {dirs['samples']}.")


if __name__ == "__main__":
    main()
