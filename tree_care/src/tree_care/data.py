"""iNaturalist dataset wiring shared by every script.

Replaces the 6-line boilerplate that was copy-pasted across 4 notebooks:
loads the iNat dataset, derives `class_map` from a precomputed `inds` pickle
of tree-genus samples, and returns train/val datasets using the canonical
80/20 stride split (`inds[::5]` for val, `inds[i::5] for i in 1..4` for train).
"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Callable, Sequence

import torch
import torchvision

from tree_care.transforms import (
    make_classification_eval_transform,
    make_classification_train_transform,
)


class IndexSubsetDataset:
    """Subset of an underlying dataset by a list of indices, with optional transform."""

    def __init__(self, ds, inds: Sequence[int], transform: Callable | None = None):
        self.ds = ds
        self.inds = inds
        self.transform = transform

    def __getitem__(self, i, index: bool = False):
        x, y = self.ds[self.inds[i]]
        if self.transform is not None:
            x = self.transform(x)
        if index:
            return x, self.inds[i]
        return x, y

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __len__(self):
        return len(self.inds)


def stride_split(inds: Sequence[int], val_stride: int = 5) -> tuple[list[int], list[int]]:
    """Return `(train_inds, val_inds)` using the canonical stride split.

    `val_stride=5` gives an 80/20 split: every 5th sample is val.
    """
    val = list(inds[::val_stride])
    train = sum([list(inds[i::val_stride]) for i in range(1, val_stride)], [])
    return train, val


def build_class_map(ds, inds: Sequence[int], target_level: str = "genus") -> dict[str, int]:
    """Map every taxonomy label present under `inds` to a dense `[0, N)` index."""
    labels = sorted({ds.categories_map[ds.index[i][0]][target_level] for i in inds})
    return {label: i for i, label in enumerate(labels)}


def load_tree_dataset(
    inat_root: str | Path,
    indices_path: str | Path,
    target_level: str = "genus",
    train_transform=None,
    val_transform=None,
):
    """Build train/val `IndexSubsetDataset`s + class_map from an indices pickle."""
    ds = torchvision.datasets.INaturalist(str(inat_root), target_type=target_level)
    with open(indices_path, "rb") as fp:
        inds: list[int] = pickle.load(fp)

    class_map = build_class_map(ds, inds, target_level=target_level)
    ds.target_transform = lambda c: class_map[ds.categories_map[c][target_level]]

    if train_transform is None:
        train_transform = make_classification_train_transform()
    if val_transform is None:
        val_transform = make_classification_eval_transform()

    train_inds, val_inds = stride_split(inds)
    ds_train = IndexSubsetDataset(ds, train_inds, transform=train_transform)
    ds_val = IndexSubsetDataset(ds, val_inds, transform=val_transform)
    return ds_train, ds_val, class_map, ds


def class_names_in_order(class_map: dict[str, int]) -> list[str]:
    return [name for name, _ in sorted(class_map.items(), key=lambda kv: kv[1])]


def make_loaders(ds_train, ds_val, batch_size: int = 512, num_workers: int = 16):
    train_loader = torch.utils.data.DataLoader(
        ds_train, num_workers=num_workers, batch_size=batch_size, shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        ds_val, num_workers=num_workers, batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader
