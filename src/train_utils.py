from __future__ import annotations

import argparse
import copy
import glob
import math
import os
import random
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/full.yaml")
    parser.add_argument("--resume", type=str, default="", help="'auto' or a checkpoint path")
    parser.add_argument("--checkpoint", type=str, default="", help="checkpoint path for sampling/visualization")
    parser.add_argument("--skip-vae", action="store_true")
    parser.add_argument("--skip-dit", action="store_true")
    parser.add_argument("--skip-visualize", action="store_true")
    return parser.parse_args()


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_config_path"] = str(path)
    return cfg


def ensure_dirs(cfg: dict[str, Any]) -> dict[str, Path]:
    out = Path(cfg["project"]["output_dir"])
    dirs = {
        "output": out,
        "checkpoints": out / "checkpoints",
        "samples": out / "samples",
        "analysis": out / "analysis",
        "logs": out / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def resolve_device(cfg: dict[str, Any]) -> torch.device:
    requested = cfg.get("runtime", {}).get("device", "cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        print("CUDA was requested but is not available; falling back to CPU.")
        requested = "cpu"
    device = torch.device(requested)
    if device.type == "cuda":
        name = torch.cuda.get_device_name(device)
        print(f"Using CUDA device: {name}")
    else:
        print("Using CPU.")
    print(f"PyTorch: {torch.__version__}")
    return device


def amp_dtype(cfg: dict[str, Any]) -> torch.dtype:
    dtype = cfg.get("runtime", {}).get("amp_dtype", "bf16").lower()
    return torch.bfloat16 if dtype == "bf16" else torch.float16


def autocast_context(device: torch.device, cfg: dict[str, Any]):
    enabled = bool(cfg.get("runtime", {}).get("amp", True)) and device.type == "cuda"
    return torch.autocast(device_type=device.type, dtype=amp_dtype(cfg), enabled=enabled)


def make_grad_scaler(device: torch.device, cfg: dict[str, Any]) -> torch.amp.GradScaler:
    enabled = (
        bool(cfg.get("runtime", {}).get("amp", True))
        and device.type == "cuda"
        and amp_dtype(cfg) == torch.float16
    )
    return torch.amp.GradScaler("cuda", enabled=enabled)


class WarmupCosineLR(torch.optim.lr_scheduler.LambdaLR):
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: int,
        min_lr_ratio: float,
        last_epoch: int = -1,
    ) -> None:
        self.warmup_steps = max(1, warmup_steps)
        self.total_steps = max(self.warmup_steps + 1, total_steps)
        self.min_lr_ratio = min_lr_ratio

        def lr_lambda(step: int) -> float:
            if step < self.warmup_steps:
                return float(step + 1) / float(self.warmup_steps)
            progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
            cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
            return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine

        super().__init__(optimizer, lr_lambda, last_epoch=last_epoch)


@dataclass
class EarlyStopper:
    patience: int
    min_delta: float = 0.0
    best: float = float("inf")
    count: int = 0

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.count = 0
            return False
        self.count += 1
        return self.count >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {"patience": self.patience, "min_delta": self.min_delta, "best": self.best, "count": self.count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best = state.get("best", self.best)
        self.count = state.get("count", self.count)


class EMA:
    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = {
            name: param.detach().clone()
            for name, param in model.named_parameters()
            if param.requires_grad
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            self.shadow[name].mul_(self.decay).add_(param.detach(), alpha=1.0 - self.decay)

    def state_dict(self) -> dict[str, Any]:
        return {"decay": self.decay, "shadow": self.shadow}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.decay = state.get("decay", self.decay)
        self.shadow = state["shadow"]

    def copy_to(self, model: torch.nn.Module) -> None:
        with torch.no_grad():
            for name, param in model.named_parameters():
                if name in self.shadow:
                    param.copy_(self.shadow[name].to(param.device, dtype=param.dtype))

    @contextmanager
    def average_parameters(self, model: torch.nn.Module):
        backup = {name: p.detach().clone() for name, p in model.named_parameters() if name in self.shadow}
        self.copy_to(model)
        try:
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])


def find_checkpoint(checkpoint_dir: Path, prefix: str, resume: str) -> Path | None:
    if not resume:
        return None
    if resume != "auto":
        return Path(resume)
    latest = checkpoint_dir / f"latest_{prefix}.pt"
    if latest.exists():
        return latest
    matches = sorted(glob.glob(str(checkpoint_dir / f"{prefix}_epoch_*.pt")))
    return Path(matches[-1]) if matches else None


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metric: float,
    cfg: dict[str, Any],
    early_stopper: EarlyStopper | None = None,
    ema: EMA | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "best_metric": best_metric,
        "config": cfg,
    }
    if early_stopper is not None:
        payload["early_stopper"] = early_stopper.state_dict()
    if ema is not None:
        payload["ema"] = ema.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    scaler: torch.amp.GradScaler | None = None,
    early_stopper: EarlyStopper | None = None,
    ema: EMA | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    try:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    if early_stopper is not None and "early_stopper" in checkpoint:
        early_stopper.load_state_dict(checkpoint["early_stopper"])
    if ema is not None and "ema" in checkpoint:
        ema.load_state_dict(checkpoint["ema"])
    return checkpoint


def copy_model(model: torch.nn.Module) -> torch.nn.Module:
    return copy.deepcopy(model).eval()
