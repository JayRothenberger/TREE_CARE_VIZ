"""Evaluate a model against the val split and write a confusion-matrix PNG.

Two modes:
- `--mode knn` consumes a pair of `*_train_embeds.pkl` / `*_val_embeds.pkl` (from
  extract_embeddings.py) and runs cosine-similarity kNN classification.
- `--mode classifier` consumes a checkpoint from train_classifier.py.

Replaces Embed_Classification_Example.ipynb (and -Copy1).
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import torch

from tree_care.data import class_names_in_order
from tree_care.retrieval import top_k_accuracy
from tree_care.viz import plot_confusion_matrix


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("knn", "classifier"), required=True)
    p.add_argument("--embeds-train", type=Path, help="Required for --mode knn")
    p.add_argument("--embeds-val", type=Path, help="Required for --mode knn")
    p.add_argument("--ckpt", type=Path, help="Required for --mode classifier")
    p.add_argument("--inat-root", default=os.environ.get("INAT_ROOT"), help="Required for --mode classifier")
    p.add_argument("--indices", type=Path, help="Required for --mode classifier")
    p.add_argument("--k", type=int, default=9)
    p.add_argument("--out", type=Path, default=Path("outputs/confusion_matrix.png"))
    p.add_argument("--tag", default="", help="Optional suffix for the output filename")
    return p.parse_args()


def evaluate_knn(args, out_path: Path) -> None:
    if not (args.embeds_train and args.embeds_val):
        raise SystemExit("--embeds-train and --embeds-val are required for --mode knn")
    with open(args.embeds_train, "rb") as fp:
        v_embeds, v_labels = pickle.load(fp)
    with open(args.embeds_val, "rb") as fp:
        q_embeds, q_labels = pickle.load(fp)

    preds, labels = top_k_accuracy(q_embeds, q_labels, v_embeds, v_labels, k=args.k)
    n = int(max(v_labels.max().item(), q_labels.max().item())) + 1
    class_names = [str(i) for i in range(n)]
    acc = (preds == labels).float().mean().item()
    plot_confusion_matrix(preds, labels, class_names, out_path, title=f"kNN (k={args.k})  acc={acc:.3f}")
    print(f"kNN top-{args.k} accuracy={acc:.4f}; figure -> {out_path}")


def evaluate_classifier(args, out_path: Path) -> None:
    if not (args.ckpt and args.inat_root and args.indices):
        raise SystemExit("--ckpt, --inat-root, --indices are required for --mode classifier")

    import torchvision

    from tree_care.data import IndexSubsetDataset, stride_split, make_loaders
    from tree_care.embed import load_backbone

    ckpt = torch.load(args.ckpt, map_location="cpu")
    class_map = ckpt["class_map"]
    backbone_name = ckpt["backbone"]
    num_classes = len(class_map)

    ds = torchvision.datasets.INaturalist(args.inat_root, target_type="genus")
    ds.target_transform = lambda c: class_map[ds.categories_map[c]["genus"]]
    with open(args.indices, "rb") as fp:
        inds = pickle.load(fp)
    _, val_inds = stride_split(inds)

    backbone, preprocess = load_backbone(backbone_name)
    sample = ds[val_inds[0]][0]
    feat_dim = backbone(preprocess(sample).unsqueeze(0).to(next(backbone.parameters()).device)).shape[-1]
    model = torch.nn.Sequential(
        backbone,
        torch.nn.Linear(feat_dim, 512),
        torch.nn.ReLU(),
        torch.nn.Linear(512, num_classes),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    if torch.cuda.is_available():
        model = model.to(torch.cuda.current_device())

    ds_val = IndexSubsetDataset(ds, val_inds, transform=preprocess)
    _, val_loader = make_loaders(ds_val, ds_val, batch_size=128, num_workers=8)

    preds, labels = [], []
    device = next(model.parameters()).device
    with torch.no_grad():
        for x, y in val_loader:
            preds.append(model(x.to(device)).argmax(-1).cpu())
            labels.append(y)
    preds = torch.cat(preds)
    labels = torch.cat(labels)
    class_names = class_names_in_order(class_map)
    acc = (preds == labels).float().mean().item()
    plot_confusion_matrix(preds, labels, class_names, out_path, title=f"classifier acc={acc:.3f}")
    print(f"classifier accuracy={acc:.4f}; figure -> {out_path}")


def main() -> None:
    args = parse_args()
    out = args.out
    if args.tag:
        out = out.with_name(f"{out.stem}_{args.tag}{out.suffix}")
    if args.mode == "knn":
        evaluate_knn(args, out)
    else:
        evaluate_classifier(args, out)


if __name__ == "__main__":
    main()
