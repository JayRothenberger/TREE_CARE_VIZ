# TREE_CARE_VIZ

Tree-genus classification, retrieval, and visualization over the iNaturalist
dataset, built for the TREE CARE grant. The repo packages the shared utilities
in `tree_care/`, a small set of CLI scripts in `scripts/` for the end-to-end
pipeline, and a single demo notebook in `notebooks/` showing Grounding DINO
bounding boxes alongside SAM3 segmentation masks.

## Install

```sh
pip install -e .[all]            # everything, including viz / wandb / SAM3 hooks
# or pick subsets:
pip install -e .[embed,train]    # transformers + wandb only
```

`tree_care` requires a CUDA-enabled `torch`; install the right wheel for your
platform from <https://pytorch.org> first.

## Required environment variables

| Variable        | Used by                                  | Notes |
| --------------- | ---------------------------------------- | ----- |
| `INAT_ROOT`     | every script that touches images         | Path to the `INaturalist` dataset root. |
| `HF_TOKEN`      | `extract_embeddings.py --backbone dinov3_vitl`, the demo notebook | HuggingFace token; never hard-code it in a notebook. |
| `WANDB_PROJECT` | `train_classifier.py`                    | Defaults to `TREE_CARE`. |

## Pipeline

1. **Build an indices pickle** — list of iNat dataset positions for the genera you care about.
2. **Extract embeddings** with one of the supported backbones.
3. **Either** train a linear-probe classifier on top of a frozen backbone, **or** retrieve labels with cosine kNN.
4. **Visualize** — confusion matrix, UMAP scatter, top-k retrieval grid.

```sh
export INAT_ROOT=/ourdisk/hpc/ai2es/datasets/iNat

# 1
python scripts/build_indices.py --genera Acer Pinus Quercus --out norman_tree_indicies.pkl

# 2
python scripts/extract_embeddings.py \
    --backbone dinov2_vitb14 \
    --indices norman_tree_indicies.pkl \
    --out-dir embeds/

# 3a — kNN evaluation (no training required)
python scripts/evaluate.py --mode knn \
    --embeds-train embeds/dinov2_vitb14_train_embeds.pkl \
    --embeds-val   embeds/dinov2_vitb14_val_embeds.pkl \
    --out outputs/confusion_dinov2_knn.png

# 3b — train a classifier
python scripts/train_classifier.py \
    --backbone dinov2_vitb14 \
    --indices norman_tree_indicies.pkl \
    --epochs 50

# 4
python scripts/visualize.py \
    --embeds-train embeds/dinov2_vitb14_train_embeds.pkl \
    --embeds-val   embeds/dinov2_vitb14_val_embeds.pkl \
    --indices norman_tree_indicies.pkl \
    --out-dir outputs/
```

## What lives where

```
tree_care/src/tree_care/
  data.py        — iNat dataset wiring; IndexSubsetDataset; 80/20 stride split; class_map
  taxonomy.py    — build_taxonomy_tree, find_subtree, class_inds, query_dataset
  transforms.py  — ImageNet train/eval transforms (DINOv2-style)
  schedulers.py  — cosine schedule with warmup
  embed.py       — backbone factory (DINOv2-B/L, DINOv3-L, SigLIP2-L, ConvNeXt-L) + extract_embeddings
  retrieval.py   — top_k_neighbors, top_k_accuracy
  train.py       — mixup, train, test, model_run (with early stopping)
  viz.py         — confusion matrix, UMAP scatter, retrieval grid, GroundingDINO+SAM overlay

scripts/
  build_indices.py        — write <name>.pkl of iNat positions for a list of genera
  extract_embeddings.py   — --backbone {dinov2_vitb14,dinov2_vitl14,dinov3_vitl,siglip2_l,convnext_l}
  train_classifier.py     — frozen-backbone linear probe with mixup + cosine schedule
  evaluate.py             — confusion matrix from a kNN or a trained classifier
  visualize.py            — UMAP scatter + top-k retrieval grids

notebooks/
  grounding_dino_sam_demo.ipynb  — overlays Grounding DINO boxes and SAM3 masks
```

## Old notebook → new entry point

| Old | New |
| --- | --- |
| `TREE_EDA.ipynb` | `scripts/build_indices.py` |
| `Classification_Example.ipynb` | `scripts/train_classifier.py` |
| `Retrieval_Example.ipynb` | `scripts/extract_embeddings.py --backbone dinov2_vitb14` |
| `DINOv3_Retrieval-Copy1.ipynb` | `scripts/extract_embeddings.py --backbone dinov3_vitl` |
| `SigLIP2_Retrieval.ipynb` | `scripts/extract_embeddings.py --backbone siglip2_l` |
| `Embed_Classification_Example.ipynb` (and `-Copy1`) | `scripts/evaluate.py` |
| `UMAP_Retrieval.ipynb` | `scripts/visualize.py` |
| `VIZ_CARE.ipynb` / `Generating_BB.ipynb` / `SAM3.ipynb` / `GetSomeImages.ipynb` | `notebooks/grounding_dino_sam_demo.ipynb` |

## Conventions worth knowing before editing

- Train/val split is deterministic by stride: every 5th sample in the indices
  pickle goes to val, the rest to train (`tree_care.data.stride_split`).
- Embedding pickles are tuples `(embeds: Tensor[N, D], labels: Tensor[N])`. The
  retrieval convention is `V/V_L` = train (values), `Q/Q_L` = val (queries).
- iNat category strings have the format
  `<idx>_<kingdom>_<phylum>_<class>_<order>_<family>_<genus>_<species>`. The
  taxonomy helpers parse this format.
- `train()` applies mixup twice on each batch; this compounds the augmentation
  and is intentional.
