"""Backbone factory + embedding extraction.

Consolidates the three notebook variants:
- Retrieval_Example.ipynb (DINOv2 ViT-B/14 via torch.hub)
- DINOv3_Retrieval-Copy1.ipynb (DINOv3 ViT-L via HF)
- SigLIP2_Retrieval.ipynb (SigLIP2 large via HF)

Plus optional ConvNeXt-Large via timm.
"""

from __future__ import annotations

import os
from typing import Callable

import torch
from tqdm import tqdm

from tree_care.transforms import make_classification_eval_transform

BACKBONES = ("dinov2_vitb14", "dinov2_vitl14", "dinov3_vitl", "siglip2_l", "convnext_l")


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_backbone(name: str):
    """Return `(model, preprocess)` for `name`, both ready for inference.

    `preprocess` takes a single PIL image and returns a normalized tensor of shape (C, H, W).
    """
    device = _device()
    if name in {"dinov2_vitb14", "dinov2_vitl14"}:
        repo = "facebookresearch/dinov2"
        model = torch.hub.load(repo, name).to(device).eval()
        return model, make_classification_eval_transform()

    if name == "dinov3_vitl":
        from transformers import AutoImageProcessor, AutoModel

        ckpt = "facebook/dinov3-vitl16-pretrain-lvd1689m"
        token = os.environ.get("HF_TOKEN")
        model = AutoModel.from_pretrained(ckpt, token=token).to(device).eval()
        processor = AutoImageProcessor.from_pretrained(ckpt, token=token)

        def preprocess(img):
            return processor(images=[img], return_tensors="pt").pixel_values.squeeze(0)

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(pixel_values=x).last_hidden_state[:, 0]

        return _Wrap(model).to(device).eval(), preprocess

    if name == "siglip2_l":
        from transformers import AutoModel, AutoProcessor

        ckpt = "google/siglip2-large-patch16-384"
        model = AutoModel.from_pretrained(ckpt).to(device).eval()
        processor = AutoProcessor.from_pretrained(ckpt)

        def preprocess(img):
            return processor(images=[img], return_tensors="pt").pixel_values.squeeze(0)

        class _Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m.get_image_features(pixel_values=x)

        return _Wrap(model).to(device).eval(), preprocess

    if name == "convnext_l":
        try:
            import timm
        except ImportError as e:
            raise RuntimeError("convnext_l requires `pip install timm`") from e
        model = timm.create_model("convnext_large.fb_in22k_ft_in1k", pretrained=True, num_classes=0).to(device).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        preprocess = timm.data.create_transform(**cfg)
        return model, preprocess

    raise ValueError(f"unknown backbone {name!r}; choose from {BACKBONES}")


@torch.inference_mode()
def extract_embeddings(loader, model, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Run `model` over `loader` and concatenate `(embeds, labels)` on CPU."""
    device = device or _device()
    model = model.to(device).eval()
    embeds, labels = [], []
    for x, y in tqdm(loader, desc="embed"):
        embeds.append(model(x.to(device)).cpu())
        labels.append(y)
    return torch.cat(embeds, 0), torch.cat(labels, 0)
