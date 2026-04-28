"""Train a classification head on top of a frozen vision backbone.

Replaces Classification_Example.ipynb.

Example:
    python scripts/train_classifier.py \
        --backbone dinov2_vitb14 \
        --indices norman_tree_indicies.pkl \
        --epochs 100 --lr 1e-4 --accumulate 2
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import torch

from tree_care.data import build_class_map, IndexSubsetDataset, make_loaders, stride_split
from tree_care.embed import BACKBONES, load_backbone
from tree_care.schedulers import get_cosine_schedule_with_warmup
from tree_care.train import model_run


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inat-root", default=os.environ.get("INAT_ROOT"))
    p.add_argument("--indices", required=True, type=Path)
    p.add_argument("--backbone", default="dinov2_vitb14", choices=BACKBONES)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=16)
    p.add_argument("--accumulate", type=int, default=2)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--hidden-dim", type=int, default=512)
    p.add_argument("--out", type=Path, default=Path("outputs/classifier.pt"))
    p.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "TREE_CARE"))
    p.add_argument("--no-wandb", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.inat_root:
        raise SystemExit("--inat-root or INAT_ROOT is required")

    import torchvision

    ds = torchvision.datasets.INaturalist(args.inat_root, target_type="genus")
    with open(args.indices, "rb") as fp:
        inds = pickle.load(fp)
    class_map = build_class_map(ds, inds, target_level="genus")
    num_classes = len(class_map)
    ds.target_transform = lambda c: class_map[ds.categories_map[c]["genus"]]

    train_inds, val_inds = stride_split(inds)
    backbone, preprocess = load_backbone(args.backbone)
    for p in backbone.parameters():
        p.requires_grad = False

    sample = ds[train_inds[0]][0]
    feat_dim = backbone(preprocess(sample).unsqueeze(0).to(next(backbone.parameters()).device)).shape[-1]

    ds_train = IndexSubsetDataset(ds, train_inds, transform=preprocess)
    ds_val = IndexSubsetDataset(ds, val_inds, transform=preprocess)
    train_loader, val_loader = make_loaders(ds_train, ds_val, batch_size=args.batch_size, num_workers=args.num_workers)

    model = torch.nn.Sequential(
        backbone,
        torch.nn.Linear(feat_dim, args.hidden_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(args.hidden_dim, num_classes),
    )
    if torch.cuda.is_available():
        model = model.to(torch.cuda.current_device())

    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=args.lr)
    steps_per_epoch = max(1, len(train_loader) // args.accumulate)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=args.epochs * steps_per_epoch)

    log_fn = None
    if not args.no_wandb:
        try:
            import wandb

            wandb.init(project=args.wandb_project, config=vars(args), name=f"{args.backbone}-cls")
            log_fn = wandb.log
        except Exception as e:
            print(f"[warn] wandb disabled: {e}")

    best_state, best_acc = model_run(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        accumulate=args.accumulate,
        train_loader=train_loader,
        val_loader=val_loader,
        patience=args.patience,
        loss_fn=torch.nn.CrossEntropyLoss(),
        num_classes=num_classes,
        log_fn=log_fn,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "class_map": class_map, "backbone": args.backbone}, args.out)
    print(f"best val acc={best_acc:.4f}; checkpoint -> {args.out}")


if __name__ == "__main__":
    main()
