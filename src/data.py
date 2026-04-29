from __future__ import annotations

from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset, random_split
from torchvision import datasets, transforms

FASHION_MNIST_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


def _limit_subset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None:
        return dataset
    return Subset(dataset, list(range(min(limit, len(dataset)))))


def make_transforms(augment: bool) -> tuple[transforms.Compose, transforms.Compose]:
    base = [
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ]
    if augment:
        train_tf = transforms.Compose(
            [
                transforms.RandomAffine(degrees=8, translate=(0.08, 0.08), scale=(0.92, 1.08)),
                transforms.RandomHorizontalFlip(p=0.3),
                transforms.ToTensor(),
                transforms.Normalize((0.5,), (0.5,)),
                transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), ratio=(0.5, 2.0), value=0.0),
            ]
        )
    else:
        train_tf = transforms.Compose(base)
    eval_tf = transforms.Compose(base)
    return train_tf, eval_tf


def build_dataloaders(cfg: dict[str, Any]) -> tuple[DataLoader, DataLoader, DataLoader]:
    data_cfg = cfg["data"]
    train_tf, eval_tf = make_transforms(bool(data_cfg.get("augment", True)))
    root = data_cfg.get("root", "data")
    full_train = datasets.FashionMNIST(root=root, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.FashionMNIST(root=root, train=True, download=True, transform=eval_tf)
    test = datasets.FashionMNIST(root=root, train=False, download=True, transform=eval_tf)

    val_fraction = float(data_cfg.get("val_fraction", 0.1))
    val_len = int(len(full_train) * val_fraction)
    train_len = len(full_train) - val_len
    generator = torch.Generator().manual_seed(int(cfg["project"].get("seed", 42)))
    indices = torch.randperm(len(full_train), generator=generator).tolist()
    train_indices = indices[:train_len]
    val_indices = indices[train_len:]
    train_aug = Subset(full_train, train_indices)
    val_eval = Subset(full_train_eval, val_indices)

    train_aug = _limit_subset(train_aug, data_cfg.get("train_subset"))
    val_eval = _limit_subset(val_eval, data_cfg.get("val_subset"))
    test = _limit_subset(test, data_cfg.get("test_subset"))

    kwargs = {
        "batch_size": int(data_cfg.get("batch_size", 256)),
        "num_workers": int(data_cfg.get("num_workers", 4)),
        "pin_memory": bool(data_cfg.get("pin_memory", True)),
        "persistent_workers": int(data_cfg.get("num_workers", 4)) > 0,
    }
    train_loader = DataLoader(train_aug, shuffle=True, drop_last=True, **kwargs)
    val_loader = DataLoader(val_eval, shuffle=False, drop_last=False, **kwargs)
    test_loader = DataLoader(test, shuffle=False, drop_last=False, **kwargs)
    return train_loader, val_loader, test_loader


def denormalize(x: torch.Tensor) -> torch.Tensor:
    return (x.clamp(-1, 1) + 1.0) * 0.5
