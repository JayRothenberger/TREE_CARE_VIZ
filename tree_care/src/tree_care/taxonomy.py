"""iNaturalist taxonomy helpers.

iNat category strings have the shape `<idx>_<kingdom>_<phylum>_<class>_<order>_<family>_<genus>_<species>`.
The functions here build a nested dict keyed on each level and let you find
all dataset class indices under a taxonomic node.
"""

from __future__ import annotations

import random
from typing import Iterable

from tqdm import tqdm

LEVELS = ["kingdom", "phylum", "class", "order", "family", "genus", "species"]


def build_taxonomy_tree(ds) -> dict:
    tree: dict = {}
    for cat in ds.all_categories:
        parts = cat.split("_")
        idx = int(parts[0])
        labels = parts[1:]

        ptr = tree
        for level, label in zip(LEVELS, labels[:-1]):
            ptr = ptr.setdefault(label, {})
        ptr[labels[-1]] = idx
    return tree


def flatten_roots(tree: dict) -> dict | None:
    flat: dict = {}
    for label in tree:
        if not isinstance(tree[label], dict):
            return None
        flat.update(tree[label])
    return flat


def find_subtree(label: str, tree: dict | None):
    if tree is None:
        return None
    if label in tree:
        return tree[label]
    return find_subtree(label, flatten_roots(tree))


def class_inds(tree) -> list[int]:
    if isinstance(tree, dict):
        return sum([class_inds(v) for v in tree.values()], [])
    if tree is None:
        return []
    return [tree]


def query_dataset(ds, inds: Iterable[int]) -> list[int]:
    inds = set(inds)
    return [i for i in tqdm(range(len(ds.index))) if ds.index[i][0] in inds]


def show_k_images(ds, queried_images, k: int = 5):
    import matplotlib.pyplot as plt
    imgs = []
    for i in random.choices(queried_images, k=k):
        imgs.append(ds[i][0])
        plt.imshow(ds[i][0])
        plt.show()
    return imgs


def return_k_images(ds, queried_images, k: int = 5):
    return [ds[i][0] for i in random.choices(queried_images, k=k)]
