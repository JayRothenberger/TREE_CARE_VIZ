"""Plotting helpers — every function writes to disk so visualizations survive notebooks."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def _ensure_parent(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def plot_confusion_matrix(
    preds: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    *,
    normalize: bool = True,
    title: str | None = None,
):
    """Save a confusion-matrix heatmap to `out_path` (PNG)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    p = _ensure_parent(out_path)
    preds = np.asarray(preds.cpu() if torch.is_tensor(preds) else preds)
    labels = np.asarray(labels.cpu() if torch.is_tensor(labels) else labels)
    n = len(class_names)
    cm = confusion_matrix(labels, preds, labels=list(range(n)))
    if normalize:
        rs = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, rs, out=np.zeros_like(cm, dtype=float), where=rs != 0)

    fig, ax = plt.subplots(figsize=(max(8, n * 0.25), max(8, n * 0.25)))
    im = ax.imshow(cm, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=90, fontsize=6)
    ax.set_yticklabels(class_names, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    if title:
        ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_umap_scatter(
    embeds: torch.Tensor | np.ndarray,
    labels: torch.Tensor | np.ndarray,
    class_names: Sequence[str],
    out_path: str | Path,
    *,
    n_neighbors: int = 15,
    min_dist: float = 0.1,
    seed: int = 0,
    max_legend: int = 25,
):
    """Project `embeds` to 2D with UMAP and save a scatter plot colored by `labels`."""
    import matplotlib.pyplot as plt
    import umap

    p = _ensure_parent(out_path)
    x = embeds.cpu().numpy() if torch.is_tensor(embeds) else np.asarray(embeds)
    y = labels.cpu().numpy() if torch.is_tensor(labels) else np.asarray(labels)
    reducer = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=seed)
    xy = reducer.fit_transform(x)

    fig, ax = plt.subplots(figsize=(10, 8))
    classes = np.unique(y)
    cmap = plt.get_cmap("tab20")
    for i, c in enumerate(classes):
        m = y == c
        ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.6, color=cmap(i % cmap.N), label=class_names[c] if c < len(class_names) else str(c))
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    if len(classes) <= max_legend:
        ax.legend(fontsize=6, markerscale=2, loc="best")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_topk_retrieval_grid(
    query_img,
    neighbor_imgs: Sequence,
    neighbor_labels: Sequence[str],
    out_path: str | Path,
    *,
    query_label: str | None = None,
):
    """Render `query_img | neighbor_imgs[0] | neighbor_imgs[1] | …` as a single PNG."""
    import matplotlib.pyplot as plt

    p = _ensure_parent(out_path)
    cols = 1 + len(neighbor_imgs)
    fig, axes = plt.subplots(1, cols, figsize=(2.2 * cols, 2.6))
    axes[0].imshow(query_img)
    axes[0].set_title(f"query\n{query_label or ''}", fontsize=8)
    axes[0].axis("off")
    for ax, img, lbl in zip(axes[1:], neighbor_imgs, neighbor_labels):
        ax.imshow(img)
        ax.set_title(lbl, fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def overlay_bbox_and_sam_masks(
    img,
    boxes: Sequence,
    masks: Sequence,
    out_path: str | Path | None = None,
    *,
    box_labels: Sequence[str] | None = None,
    title: str | None = None,
):
    """Render an image with Grounding-DINO boxes and SAM masks side-by-side and overlaid.

    Layout: [original | bboxes | masks | overlaid].
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches

    arr = np.asarray(img)
    fig, axes = plt.subplots(1, 4, figsize=(16, 5))
    for ax in axes:
        ax.axis("off")

    axes[0].imshow(arr)
    axes[0].set_title("original")

    axes[1].imshow(arr)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2)
        axes[1].add_patch(rect)
        if box_labels is not None and i < len(box_labels):
            axes[1].text(x1, max(y1 - 4, 0), box_labels[i], color="lime", fontsize=8)
    axes[1].set_title("Grounding DINO bboxes")

    if len(masks):
        composite = np.zeros(arr.shape[:2], dtype=float)
        for m in masks:
            mm = m.cpu().numpy() if torch.is_tensor(m) else np.asarray(m)
            mm = mm.astype(bool)
            composite = np.maximum(composite, mm.astype(float))
    else:
        composite = np.zeros(arr.shape[:2], dtype=float)
    axes[2].imshow(composite, cmap="magma")
    axes[2].set_title("SAM masks")

    axes[3].imshow(arr)
    if composite.any():
        rgba = np.zeros(arr.shape[:2] + (4,))
        rgba[..., 0] = 1.0
        rgba[..., 3] = composite * 0.45
        axes[3].imshow(rgba)
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        rect = patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="lime", linewidth=2)
        axes[3].add_patch(rect)
    axes[3].set_title("bboxes + masks")

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if out_path is not None:
        p = _ensure_parent(out_path)
        fig.savefig(p, dpi=150)
        plt.close(fig)
        return p
    plt.show()
    return None
