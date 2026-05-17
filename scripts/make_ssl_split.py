"""Create a fixed SSL split for the synthetic oracle experiment.

Selects a balanced labeled subset (k images per class) from CIFAR-100 train,
treats the rest as unlabeled. The split is deterministic given the seed and
shared across all methods (ProxMatch + baselines), so every method trains
on identical labeled/unlabeled partitions for fair comparison.

Output: a single .npy file with arrays { labeled_idx, unlabeled_idx }
indexing into CIFAR-100 train (50000 samples, dataset order).

Usage:
    uv run python scripts/make_ssl_split.py --config configs/ssl_split.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import yaml
from torchvision import datasets


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    return p.parse_args()


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    # Load CIFAR-100 train just for the labels (no transform needed).
    # Dataset order is the canonical order used everywhere else in this project.
    train_set = datasets.CIFAR10(
        root=cfg["data_root"], train=True, download=False, transform=None,
    )
    targets = np.array(train_set.targets)
    n_samples = len(targets)
    n_classes = int(targets.max()) + 1
    assert n_samples == 50000 and n_classes == 10, \
        f"Unexpected CIFAR-100 shape: {n_samples} samples, {n_classes} classes"

    k = cfg["labels_per_class"]
    rng = np.random.default_rng(cfg["seed"])

    # Per-class balanced sampling
    labeled_idx = []
    for c in range(n_classes):
        class_idx = np.where(targets == c)[0]
        chosen = rng.choice(class_idx, size=k, replace=False)
        labeled_idx.append(chosen)
    labeled_idx = np.sort(np.concatenate(labeled_idx))

    all_idx = np.arange(n_samples)
    unlabeled_idx = np.setdiff1d(all_idx, labeled_idx, assume_unique=True)

    # Sanity checks
    assert len(labeled_idx) == k * n_classes
    assert len(unlabeled_idx) == n_samples - k * n_classes
    assert len(np.intersect1d(labeled_idx, unlabeled_idx)) == 0
    labeled_targets = targets[labeled_idx]
    counts = np.bincount(labeled_targets, minlength=n_classes)
    assert (counts == k).all(), f"Class imbalance: counts = {counts}"

    print(f"Labeled:   {len(labeled_idx):>6} ({k} per class × {n_classes} classes)")
    print(f"Unlabeled: {len(unlabeled_idx):>6}")
    print(f"Class counts (labeled): min={counts.min()} max={counts.max()} "
          f"(should both be {k})")

    out_path = Path(cfg["output_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        labeled_idx=labeled_idx,
        unlabeled_idx=unlabeled_idx,
        labels_per_class=k,
        seed=cfg["seed"],
    )
    print(f"\nSaved split to {out_path}")


if __name__ == "__main__":
    main()

