"""Train WRN-28-10 teacher on CIFAR-100.

Usage:
    CUDA_VISIBLE_DEVICES=3 uv run python scripts/train_teacher.py \
        --config configs/teacher_cifar100.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Allow imports from src/ without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.optim import SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from proxmatch_synthetic.data.cifar100 import get_cifar100_loaders
from proxmatch_synthetic.models.wrn import WideResNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@torch.no_grad()
def evaluate(model: nn.Module, loader, device) -> tuple[float, float]:
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x)
            loss = F.cross_entropy(logits, y, reduction="sum")
            # loss = F.cross_entropy(logits, y, label_smoothing=cfg.get("label_smoothing", 0.0))
        loss_sum += loss.item()
        correct += (logits.argmax(dim=1) == y).sum().item()
        total += y.size(0)
    return correct / total, loss_sum / total


def main():
    args = parse_args()
    cfg = load_config(args.config)

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    seed = cfg["seed"]
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Data
    train_loader, test_loader = get_cifar100_loaders(
        data_root=cfg["data_root"],
        batch_size=cfg["batch_size"],
        num_workers=cfg["num_workers"],
    )
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")

    # Model
    model = WideResNet(
        depth=cfg["model"]["depth"],
        widen_factor=cfg["model"]["widen_factor"],
        num_classes=cfg["model"]["num_classes"],
        dropout=cfg["model"]["dropout"],
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Teacher: WRN-{cfg['model']['depth']}-{cfg['model']['widen_factor']} "
          f"({n_params:.1f}M params)")

    # Optimizer & scheduler
    optimizer = SGD(
        model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
        weight_decay=cfg["weight_decay"], nesterov=True,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_acc = 0.0
    test_acc = 0.0
    for epoch in range(cfg["epochs"]):
        model.train()
        t0 = time.time()
        loss_sum, n_samples = 0.0, 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{cfg['epochs']}", leave=False)
        for x, y in pbar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                # loss = F.cross_entropy(logits, y)
                loss = F.cross_entropy(logits, y, label_smoothing=cfg.get("label_smoothing", 0.0))

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            loss_sum += loss.item() * y.size(0)
            n_samples += y.size(0)
            pbar.set_postfix(loss=f"{loss.item():.3f}")

        scheduler.step()
        train_loss = loss_sum / n_samples
        elapsed = time.time() - t0

        if (epoch + 1) % cfg["eval_every"] == 0 or epoch == cfg["epochs"] - 1:
            test_acc, test_loss = evaluate(model, test_loader, device)
            lr_now = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch+1:3d} | lr {lr_now:.4f} | "
                  f"train_loss {train_loss:.4f} | "
                  f"test_acc {test_acc*100:.2f}% | test_loss {test_loss:.4f} | "
                  f"time {elapsed:.1f}s")

            if test_acc > best_acc:
                best_acc = test_acc
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "test_acc": test_acc,
                    "config": cfg,
                }, ckpt_dir / "teacher_best.pt")

    torch.save({
        "epoch": cfg["epochs"],
        "model_state_dict": model.state_dict(),
        "test_acc": test_acc,
        "config": cfg,
    }, ckpt_dir / "teacher_final.pt")

    print(f"\nDone. Best test accuracy: {best_acc*100:.2f}%")
    print(f"Checkpoints saved to: {ckpt_dir}")


if __name__ == "__main__":
    main()




