"""Extract image embeddings for an indices pickle and save train/val splits.

Replaces Retrieval_Example.ipynb, SigLIP2_Retrieval.ipynb, and DINOv3_Retrieval-Copy1.ipynb.

Example:
    python scripts/extract_embeddings.py \
        --backbone dinov2_vitb14 \
        --indices norman_tree_indicies.pkl \
        --out-dir embeds/
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import torch

from tree_care.data import IndexSubsetDataset, stride_split
from tree_care.embed import BACKBONES, extract_embeddings, load_backbone


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inat-root", default=os.environ.get("INAT_ROOT"), help="iNaturalist root (env: INAT_ROOT)")
    p.add_argument("--indices", required=True, type=Path, help="Pickle of dataset indices (output of build_indices.py)")
    p.add_argument("--backbone", required=True, choices=BACKBONES)
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--target-level", default="genus")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.inat_root:
        raise SystemExit("--inat-root or INAT_ROOT is required")

    import torchvision

    ds = torchvision.datasets.INaturalist(args.inat_root, target_type=args.target_level)
    with open(args.indices, "rb") as fp:
        inds = pickle.load(fp)
    train_inds, val_inds = stride_split(inds)

    model, preprocess = load_backbone(args.backbone)

    ds_train = IndexSubsetDataset(ds, train_inds, transform=preprocess)
    ds_val = IndexSubsetDataset(ds, val_inds, transform=preprocess)
    train_loader = torch.utils.data.DataLoader(ds_train, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)
    val_loader = torch.utils.data.DataLoader(ds_val, num_workers=args.num_workers, batch_size=args.batch_size, shuffle=False)

    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"extracting train embeddings ({len(ds_train)} samples)...")
    train_embeds, train_labels = extract_embeddings(train_loader, model)
    train_path = args.out_dir / f"{args.backbone}_train_embeds.pkl"
    with open(train_path, "wb") as fp:
        pickle.dump((train_embeds, train_labels), fp)
    print(f"  wrote {train_path} (shape={tuple(train_embeds.shape)})")

    print(f"extracting val embeddings ({len(ds_val)} samples)...")
    val_embeds, val_labels = extract_embeddings(val_loader, model)
    val_path = args.out_dir / f"{args.backbone}_val_embeds.pkl"
    with open(val_path, "wb") as fp:
        pickle.dump((val_embeds, val_labels), fp)
    print(f"  wrote {val_path} (shape={tuple(val_embeds.shape)})")


if __name__ == "__main__":
    main()
