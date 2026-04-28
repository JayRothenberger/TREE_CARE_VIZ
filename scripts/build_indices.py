"""Build a pickle of iNat dataset indices selecting samples under given taxonomic nodes.

Replaces TREE_EDA.ipynb. Output is a list[int] of dataset positions, suitable
as input to extract_embeddings.py and train_classifier.py.

Example:
    python scripts/build_indices.py --genera Acer Pinus Quercus --out norman_tree_indicies.pkl
"""

from __future__ import annotations

import argparse
import os
import pickle
from pathlib import Path

import torchvision

from tree_care.taxonomy import build_taxonomy_tree, class_inds, find_subtree, query_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inat-root", default=os.environ.get("INAT_ROOT"), help="iNaturalist dataset root (env: INAT_ROOT)")
    p.add_argument("--genera", nargs="+", required=True, help="Genera (or families) to include")
    p.add_argument("--out", required=True, type=Path, help="Output pickle path")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.inat_root:
        raise SystemExit("--inat-root or INAT_ROOT is required")

    ds = torchvision.datasets.INaturalist(args.inat_root)
    tree = build_taxonomy_tree(ds)

    cat_ids: set[int] = set()
    found: list[str] = []
    for g in args.genera:
        sub = find_subtree(g, tree)
        if sub is None:
            print(f"  [skip] no taxonomic node named {g!r}")
            continue
        cat_ids.update(class_inds(sub))
        found.append(g)

    if not cat_ids:
        raise SystemExit("no matching genera found in the dataset")

    inds = query_dataset(ds, cat_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fp:
        pickle.dump(inds, fp)

    print(f"matched {len(found)} taxa: {', '.join(found)}")
    print(f"wrote {len(inds)} indices to {args.out}")


if __name__ == "__main__":
    main()
