"""Training and evaluation loop.

Notes vs. the original `train_utils.py`:
- `num_classes` is no longer hardcoded to 38; the caller passes it through.
- Single-GPU works without setting `WORLD_SIZE`/`RANK` in the env.
- Double-mixup is preserved (intentional in the original).
"""

from __future__ import annotations

import gc
import os
from typing import Callable

import numpy as np
import torch
from tqdm import tqdm


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


@torch.no_grad()
def mixup_one_target(x: torch.Tensor, y: torch.Tensor, alpha: float = 0.5, is_bias: bool = True):
    """Mixup with one (already-mixed) target."""
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    if is_bias:
        lam = max(lam, 1 - lam)
    index = torch.randperm(x.size(0)).to(x.device)
    return lam * x + (1 - lam) * x[index], lam * y + (1 - lam) * y[index]


def train(
    model,
    loader,
    loss_fn: Callable,
    optimizer,
    num_classes: int,
    accumulate: int = 1,
    use_mixup: bool = True,
    **_,
):
    model.train()
    device = _device()
    for i, (x, y) in enumerate(tqdm(loader, desc="train")):
        y = torch.nn.functional.one_hot(y, num_classes).float()
        if use_mixup:
            x, y = mixup_one_target(x, y)
            x, y = mixup_one_target(x, y)
        out = model(x.to(device))
        loss = loss_fn(out, y.to(device)) / accumulate
        loss.backward()
        if i % accumulate == accumulate - 1:
            optimizer.step()
            optimizer.zero_grad()


def accuracy(output: torch.Tensor, target: torch.Tensor, topk: tuple[int, ...] = (1,)):
    output = output.cpu()
    target = target.cpu()
    maxk = max(topk)
    batch_size = target.shape[0]
    _, idx = output.sort(dim=1, descending=True)
    pred = idx.narrow(1, 0, maxk).t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))
    return [
        correct[:k].reshape(-1).float().sum(0, keepdim=True).mul_(100.0 / batch_size)
        for k in topk
    ]


def test(model, loader, loss_fn: Callable, **_):
    model.eval()
    device = _device()
    test_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            out = model(x.to(device))
            test_loss += loss_fn(out, y.to(device)).item()
            pred = out.data.max(1, keepdim=True)[1].cpu()
            correct += pred.eq(y.data.view_as(pred)).sum().item()
            total += y.shape[0]
    return test_loss / max(total, 1), correct / max(total, 1)


def model_run(
    model,
    optimizer,
    scheduler,
    epochs: int,
    accumulate: int,
    train_loader,
    val_loader,
    patience: int,
    loss_fn: Callable,
    num_classes: int,
    sampler=None,
    log_fn: Callable | None = None,
):
    """Train for up to `epochs`, with early stopping at `patience` epochs without val improvement.

    `log_fn(metrics_dict)` is called once per epoch (use `wandb.log` to mirror the
    behavior of the original notebook).
    """
    device = _device()
    best_val_acc = 0.0
    best_state = None
    epochs_since_improvement = 0

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        print(f"world_size={world_size}: ensure each rank is running this loop")

    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        print(f"epoch {epoch}")

        train(
            model=model.to(device),
            loader=train_loader,
            loss_fn=loss_fn,
            optimizer=optimizer,
            num_classes=num_classes,
            accumulate=accumulate,
        )
        gc.collect()

        val_loss, val_acc = test(model.to(device), val_loader, loss_fn)
        train_loss, train_acc = test(model.to(device), train_loader, loss_fn)

        if log_fn is not None:
            log_fn({"val loss": val_loss, "val acc": val_acc, "train loss": train_loss, "train acc": train_acc})

        if val_acc > best_val_acc:
            epochs_since_improvement = 0
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            if epochs_since_improvement >= patience:
                return best_state, best_val_acc
            epochs_since_improvement += 1

        if scheduler is not None:
            try:
                scheduler.step(val_loss)
            except TypeError:
                scheduler.step()

    return best_state, best_val_acc
