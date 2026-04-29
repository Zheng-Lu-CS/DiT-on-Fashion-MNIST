from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import build_dataloaders
from src.diffusion import GaussianDiffusion
from src.train_utils import ensure_dirs, load_config, parse_args, resolve_device, set_seed
from src.visualize import save_attention_focus, save_latent_heatmap, save_latent_interpolation, sample_and_save
from scripts.sample import load_models


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    dirs = ensure_dirs(cfg)
    set_seed(int(cfg["project"]["seed"]))
    device = resolve_device(cfg)
    _, _, test_loader = build_dataloaders(cfg)
    model, vae = load_models(cfg, dirs, device, args.checkpoint)
    diffusion = GaussianDiffusion(int(cfg["diffusion"]["timesteps"]), device=device)

    sample_and_save(model, vae, diffusion, cfg, device, dirs)
    save_attention_focus(model, vae, test_loader, diffusion, device, dirs["analysis"] / "attention_focus.png")
    save_latent_heatmap(vae, test_loader, device, dirs["analysis"] / "latent_heatmap.png")
    save_latent_interpolation(
        vae,
        test_loader,
        device,
        dirs["analysis"] / "latent_interpolation.png",
        steps=int(cfg["visualization"]["interpolation_steps"]),
    )
    print(f"Saved visualizations to {dirs['samples']} and {dirs['analysis']}.")


if __name__ == "__main__":
    main()
