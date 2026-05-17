"""Generate oracle posteriors from a trained teacher.

Pipeline:
  1. Load teacher checkpoint.
  2. Run teacher inference over CIFAR-100 train set (eval transform, no shuffle).
  3. Sample per-image temperature T_i ~ LogNormal(loc, scale).
  4. Compute oracle q_i = Softmax(teacher_logits_i / T_i).
  5. Save oracle posteriors, temperatures, raw logits, and hard labels.

Indices in the saved arrays match torchvision's CIFAR100(train=True) order,
which is stable across runs.

Usage:
    CUDA_VISIBLE_DEVICES=3 uv run python scripts/generate_oracle.py \
        --config configs/oracle.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from proxmatch_synthetic.data.cifar100 import get_transforms
from proxmatch_synthetic.models.wrn import WideResNet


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

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    # Load teacher checkpoint
    ckpt = torch.load(
        cfg["teacher_checkpoint"], map_location=device, weights_only=False,
    )
    model_cfg = ckpt["config"]["model"]
    teacher = WideResNet(
        depth=model_cfg["depth"],
        widen_factor=model_cfg["widen_factor"],
        num_classes=model_cfg["num_classes"],
        dropout=0.0,  # disable dropout at inference
    ).to(device)
    teacher.load_state_dict(ckpt["model_state_dict"])
    teacher.eval()
    print(f"Loaded teacher: {cfg['teacher_checkpoint']}")
    print(f"  Trained {ckpt['epoch']} epochs | test_acc {ckpt['test_acc']*100:.2f}%")

    # CIFAR-100 train set, eval transform, no shuffle (stable indexing)
    train_set = datasets.CIFAR10(
        root=cfg["data_root"], train=True, download=False,
        transform=get_transforms(train=False),
    )
    loader = DataLoader(
        train_set, batch_size=cfg["batch_size"], shuffle=False,
        num_workers=cfg["num_workers"], pin_memory=True,
    )
    n_samples = len(train_set)
    n_classes = model_cfg["num_classes"]
    print(f"CIFAR-100 train: {n_samples} samples, {n_classes} classes")

    # Teacher inference: collect logits and labels in dataset order
    all_logits = torch.zeros(n_samples, n_classes, dtype=torch.float32)
    all_labels = torch.zeros(n_samples, dtype=torch.long)
    idx = 0
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Teacher inference"):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = teacher(x)
            bs = y.size(0)
            all_logits[idx:idx + bs] = logits.float().cpu()
            all_labels[idx:idx + bs] = y
            idx += bs
    assert idx == n_samples, f"index mismatch: {idx} vs {n_samples}"

    # Sample per-image temperatures
    rng = np.random.default_rng(cfg["seed"])
    tc = cfg["temperature"]
    if tc["distribution"] != "lognormal":
        raise ValueError(f"Unsupported distribution: {tc['distribution']}")
    temperatures = rng.lognormal(mean=tc["loc"], sigma=tc["scale"], size=n_samples)
    temperatures = torch.from_numpy(temperatures).float()

    print(f"\nTemperatures ~ LogNormal({tc['loc']}, {tc['scale']}):")
    print(f"  min={temperatures.min():.3f} max={temperatures.max():.3f} "
          f"mean={temperatures.mean():.3f} median={temperatures.median():.3f}")
    print(f"  p10={torch.quantile(temperatures, 0.1):.3f} "
          f"p90={torch.quantile(temperatures, 0.9):.3f}")

    # Oracle posteriors
    oracle_q = F.softmax(all_logits / temperatures.unsqueeze(1), dim=1)

    # Sanity statistics
    max_probs = oracle_q.max(dim=1).values
    entropies = -(oracle_q * torch.log(oracle_q.clamp(min=1e-12))).sum(dim=1)
    teacher_acc = (all_logits.argmax(dim=1) == all_labels).float().mean()

    print(f"\nOracle posterior stats:")
    print(f"  max prob per sample: mean={max_probs.mean():.3f} "
          f"p10={torch.quantile(max_probs, 0.1):.3f} "
          f"p90={torch.quantile(max_probs, 0.9):.3f}")
    print(f"  entropy: mean={entropies.mean():.3f} "
          f"p10={torch.quantile(entropies, 0.1):.3f} "
          f"p90={torch.quantile(entropies, 0.9):.3f}")
    print(f"  (uniform on 100 classes: entropy = ln(100) = {np.log(100):.3f})")
    print(f"\nTeacher train-set top-1 accuracy: {teacher_acc*100:.2f}%")

    # Save artifacts
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "oracle_q.npy", oracle_q.numpy())
    np.save(out_dir / "temperatures.npy", temperatures.numpy())
    np.save(out_dir / "teacher_logits.npy", all_logits.numpy())
    np.save(out_dir / "hard_labels.npy", all_labels.numpy())

    metadata = {
        "config": cfg,
        "teacher_test_acc": float(ckpt["test_acc"]),
        "teacher_train_acc": float(teacher_acc),
        "n_samples": n_samples,
        "n_classes": n_classes,
        "temperature_stats": {
            "min": float(temperatures.min()),
            "max": float(temperatures.max()),
            "mean": float(temperatures.mean()),
            "median": float(temperatures.median()),
        },
    }
    with open(out_dir / "metadata.yaml", "w") as f:
        yaml.safe_dump(metadata, f, default_flow_style=False)

    print(f"\nSaved to {out_dir}/")
    print(f"  oracle_q.npy        shape {tuple(oracle_q.shape)}")
    print(f"  temperatures.npy    shape {tuple(temperatures.shape)}")
    print(f"  teacher_logits.npy  shape {tuple(all_logits.shape)}")
    print(f"  hard_labels.npy     shape {tuple(all_labels.shape)}")
    print(f"  metadata.yaml")


if __name__ == "__main__":
    main()

