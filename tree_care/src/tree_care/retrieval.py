"""Cosine-similarity nearest-neighbor retrieval over precomputed embeddings."""

from __future__ import annotations

import torch


def _normalize(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, dim=-1)


def top_k_neighbors(
    queries: torch.Tensor,
    values: torch.Tensor,
    k: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(indices, similarities)` for each query's top-`k` nearest values.

    Both tensors have shape `(num_queries, k)`. `values` rows are the candidate pool.
    """
    q = _normalize(queries)
    v = _normalize(values)
    sims = q @ v.T
    top_sims, top_idx = sims.topk(k, dim=-1)
    return top_idx, top_sims


def top_k_accuracy(
    q_embeds: torch.Tensor,
    q_labels: torch.Tensor,
    v_embeds: torch.Tensor,
    v_labels: torch.Tensor,
    k: int = 9,
) -> tuple[torch.Tensor, torch.Tensor]:
    """kNN classifier via mode of the top-`k` retrieved labels.

    Returns `(predicted_labels, q_labels)`.
    """
    idx, _ = top_k_neighbors(q_embeds, v_embeds, k=k)
    neighbor_labels = v_labels[idx]
    pred, _ = torch.mode(neighbor_labels, dim=-1)
    return pred, q_labels
