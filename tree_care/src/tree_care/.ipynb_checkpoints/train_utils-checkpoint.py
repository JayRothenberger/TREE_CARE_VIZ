import torch
import wandb
import gc
from tqdm import tqdm
import torch.distributed as dist
import os
from torchvision import transforms
from torchvision.transforms import v2
from itertools import cycle
import glob
import time
from pathlib import Path
from argparse import Namespace
import numpy as np

@torch.no_grad()
def mixup_one_target(x, y, alpha=0.5, is_bias=True):
    """Returns mixed inputs, mixed targets, and lambda
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    if is_bias:
        lam = max(lam, 1 - lam)

    index = torch.randperm(x.size(0)).to(x.device)

    mixed_x = lam * x + (1 - lam) * x[index]
    mixed_y = lam * y + (1 - lam) * y[index]
    return mixed_x, mixed_y

# function that trains the model
def model_run(
    model,
    optimizer,
    scheduler,
    epochs,
    accumulate,
    train_loader,
    val_loader,
    patience,
    loss_fn,
    sampler=None,
):
    best_val_acc = 0
    best_state = None
    epochs_since_improvement = 0

    if int(os.environ.get("WORLD_SIZE")) > 1:
        print(
            "because the world size is greater than 1 I assume you want to aggregate performance metrics across ranks"
        )
        print("please make sure each rank is running the training process")

    test_fn = test
    train_fn = train

    print("training model...")
    for epoch in range(epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        print("epoch", epoch)
        train_args = {
            "rank": int(os.environ.get("RANK"))
            if os.environ.get("RANK") is not None
            else None,
            "model": model.to(torch.cuda.current_device()),
            "loader": train_loader,
            "loss_fn": loss_fn,
            "optimizer": optimizer,
            "accumulate": accumulate,
        }
        train_fn(**train_args)
        gc.collect()
        test_args = {
            "rank": int(os.environ.get("RANK"))
            if os.environ.get("RANK") is not None
            else None,
            "model": model.to(torch.cuda.current_device()),
            "loader": val_loader,
            "loss_fn": loss_fn,
            "optimizer": optimizer,
            "accumulate": accumulate,
        }
        val_loss, val_acc = test_fn(**test_args)
        test_args = {
            "rank": int(os.environ.get("RANK"))
            if os.environ.get("RANK") is not None
            else None,
            "model": model.to(torch.cuda.current_device()),
            "loader": train_loader,
            "loss_fn": loss_fn,
            "optimizer": optimizer,
            "accumulate": accumulate,
        }
        train_loss, train_acc = test_fn(**test_args)

        wandb.log(
            {
                "val loss": val_loss,
                "val acc": val_acc,
                "train loss": train_loss,
                "train acc": train_acc,
            }
        )

        if val_acc > best_val_acc:
            epochs_since_improvement = 0
            best_val_acc = val_acc
            best_state = model.state_dict()
        else:
            if epochs_since_improvement >= patience:
                return best_state, best_val_acc
            epochs_since_improvement += 1

        scheduler.step(val_loss)

    return best_state, best_val_acc


## single-gpu local versions of model training functions
def train(model, loader, loss_fn, optimizer, accumulate=1, **kwargs):
    model.train()

    total = 0
    loss = 0

    for i, (X, y) in tqdm(enumerate(loader)):
        y = torch.nn.functional.one_hot(y, 38)
        X, y = mixup_one_target(X, y)
        X, y = mixup_one_target(X, y)
        out = model(X.to(torch.cuda.current_device()))
        l = loss_fn(out, y.to(torch.cuda.current_device())) / accumulate

        loss += l.detach()
        total += 1

        l.backward()
        if i % accumulate == (accumulate - 1):
            optimizer.step()
            optimizer.zero_grad()


def accuracy(output, target, topk=(1,)):
    output = output.to(torch.device("cpu"))
    target = target.to(torch.device("cpu"))
    maxk = max(topk)
    batch_size = target.shape[0]

    _, idx = output.sort(dim=1, descending=True)
    pred = idx.narrow(1, 0, maxk).t()
    correct = pred.eq(target.reshape(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(dim=0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def epoch_accuracy(loader_s, student):
    student.eval()

    out_epoch_s = [
        accuracy(student(L.to(torch.cuda.current_device())), y)[0].detach().cpu().item()
        for L, y in loader_s
    ]

    student.train()

    return sum(out_epoch_s) / len(out_epoch_s)


def test(model, loader, loss_fn, **kwargs):
    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    test_losses = []
    with torch.no_grad():
        for data, target in loader:
            output = model(data.to(torch.cuda.current_device()))
            test_loss += loss_fn(output, target.to(torch.cuda.current_device())).item()
            pred = output.data.max(1, keepdim=True)[1].cpu()
            correct += pred.eq(target.data.view_as(pred)).sum()
            total += target.shape[0]
        test_loss /= total
        test_losses.append(test_loss)

    return test_losses[-1], correct / total