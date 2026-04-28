"""Render a UMAP scatter and a few top-k retrieval grids from precomputed embeddings.

Replaces UMAP_Retrieval.ipynb (and adds the previously-unsaved retrieval grid).

Example:
    python scripts/visualize.py \
        --embeds-train embeds/dinov2_vitb14_train_embeds.pkl \
        --embeds-val embeds/dinov2_vitb14_val_embeds.pkl \
        --indices norman_tree_indicies.pkl \
        --inat-root /path/to/iNat \
        --out-dir outputs/
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
from pathlib import Path

from tree_care.retrieval import top_k_neighbors


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--embeds-train", required=True, type=Path)
    p.add_argument("--embeds-val", required=True, type=Path)
    p.add_argument("--indices", type=Path, help="Required to render retrieval image grids")
    p.add_argument("--inat-root", default=os.environ.get("INAT_ROOT"))
    p.add_argument("--out-dir", required=True, type=Path)
    p.add_argument("--num-queries", type=int, default=4)
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    with open(args.embeds_train, "rb") as fp:
        v_embeds, v_labels = pickle.load(fp)
    with open(args.embeds_val, "rb") as fp:
        q_embeds, q_labels = pickle.load(fp)

    # UMAP scatter on the train (value) set
    n = int(max(v_labels.max().item(), q_labels.max().item())) + 1
    class_names = [str(i) for i in range(n)]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    from tree_care.viz import plot_umap_scatter, plot_topk_retrieval_grid

    umap_path = args.out_dir / f"umap_{args.embeds_train.stem}.png"
    plot_umap_scatter(v_embeds, v_labels, class_names, umap_path)
    print(f"wrote UMAP scatter -> {umap_path}")

    # Retrieval grids — only if we have iNat + indices to fetch images
    if args.indices and args.inat_root:
        import torchvision

        from tree_care.data import stride_split, IndexSubsetDataset

        ds = torchvision.datasets.INaturalist(args.inat_root, target_type="genus")
        with open(args.indices, "rb") as fp:
            inds = pickle.load(fp)
        train_inds, val_inds = stride_split(inds)

        idx, _ = top_k_neighbors(q_embeds, v_embeds, k=args.k)
        ds_train_imgs = IndexSubsetDataset(ds, train_inds)
        ds_val_imgs = IndexSubsetDataset(ds, val_inds)

        sampled = random.sample(range(len(ds_val_imgs)), k=min(args.num_queries, len(ds_val_imgs)))
        for i in sampled:
            query_img, q_label = ds_val_imgs[i]
            neighbor_imgs = []
            neighbor_labels = []
            for j in idx[i].tolist():
                img, lbl = ds_train_imgs[j]
                neighbor_imgs.append(img)
                neighbor_labels.append(str(int(lbl)))
            out = args.out_dir / f"retrieval_grid_{i:05d}.png"
            plot_topk_retrieval_grid(query_img, neighbor_imgs, neighbor_labels, out, query_label=str(int(q_label)))
            print(f"wrote retrieval grid -> {out}")
    else:
        print("[note] skip retrieval grids (need both --indices and --inat-root)")


if __name__ == "__main__":
    main()
