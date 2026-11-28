"""
Leakage-free evaluation for cervical cell classification (paper-ready protocol).

Fixes the main problem in train_vision.py: there, the "best epoch" is chosen using
test-set metrics, so the reported test results are optimistically biased.

This script:
  * pools all images and runs stratified k-fold cross-validation (default 5 folds);
  * inside every training fold, holds out a stratified validation split that alone is
    used to pick the best epoch; the test fold is touched exactly once, at the end;
  * supports three losses for the ablation: plain CE, class-weighted CE, focal loss;
  * supports a cross-dataset mode: train on dataset A, test once on dataset B;
  * reports mean +/- std over folds and saves per-fold results (JSON + CSV).

Positive class = ABNORMAL (so sensitivity = abnormal cells detected,
specificity = normal cells correctly called normal).

Dataset layout expected (any depth below each class folder is fine):
    <root>/normal/...jpg|png|bmp
    <root>/abnormal/...jpg|png|bmp
For the existing repo data you can pass both split folders:
    --data-dirs data/images/real_herlev/train data/images/real_herlev/test

Examples
    # 5-fold CV, EfficientNet-B0, focal loss
    python src/cv_experiment.py --data-dirs data/images/real_herlev/train data/images/real_herlev/test \
        --model efficientnet_b0 --loss focal --epochs 20 --out results/herlev_focal

    # Cross-dataset: train on Herlev, test on SIPaKMeD (after arranging it as normal/abnormal)
    python src/cv_experiment.py --data-dirs data/images/real_herlev/train data/images/real_herlev/test \
        --external-dirs data/images/sipakmed --model efficientnet_b0 --loss focal --out results/herlev_to_sipakmed
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.image_classifier import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    CervicalEfficientNetB0,
    CervicalTransferCNN,
)

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
CLASS_TO_LABEL = {"normal": 0, "abnormal": 1}  # positive class = abnormal


# --------------------------------------------------------------------------- data
def collect_samples(roots: Sequence[str]) -> List[Tuple[str, int]]:
    samples: List[Tuple[str, int]] = []
    for root in roots:
        for cls, label in CLASS_TO_LABEL.items():
            cls_dir = os.path.join(root, cls)
            if not os.path.isdir(cls_dir):
                raise FileNotFoundError(f"Missing class folder: {cls_dir}")
            for dirpath, _, files in os.walk(cls_dir):
                for f in sorted(files):
                    if f.lower().endswith(IMG_EXTS):
                        samples.append((os.path.join(dirpath, f), label))
    if not samples:
        raise RuntimeError(f"No images found under {roots}")
    return samples


class CellDataset(Dataset):
    def __init__(self, samples: Sequence[Tuple[str, int]], transform):
        self.samples = list(samples)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def build_transforms(img_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomRotation(degrees=90),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


# --------------------------------------------------------------------------- losses
class FocalLoss(nn.Module):
    """Multi-class focal loss (Lin et al., 2017) with optional per-class alpha weights."""

    def __init__(self, gamma: float = 2.0, alpha: Optional[torch.Tensor] = None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha if alpha is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1.0 - pt) ** self.gamma) * log_pt
        if self.alpha is not None:
            loss = loss * self.alpha[target]
        return loss.mean()


def make_loss(kind: str, train_labels: Sequence[int], gamma: float, device) -> nn.Module:
    counts = np.bincount(np.asarray(train_labels), minlength=2).astype(np.float32)
    weights = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1.0)), dtype=torch.float32, device=device)
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "wce":
        return nn.CrossEntropyLoss(weight=weights)
    if kind == "focal":
        return FocalLoss(gamma=gamma, alpha=weights).to(device)
    raise ValueError(f"Unknown loss: {kind}")


# --------------------------------------------------------------------------- model
def make_model(arch: str, pretrained: bool) -> nn.Module:
    if arch == "efficientnet_b0":
        return CervicalEfficientNetB0(num_classes=2, pretrained=pretrained)
    if arch == "mobilenet_v3":
        return CervicalTransferCNN(num_classes=2, pretrained=pretrained)
    raise ValueError(f"Unknown model: {arch}")


# --------------------------------------------------------------------------- metrics
def compute_metrics(y_true: np.ndarray, p_abn: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    y_pred = (p_abn >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    try:
        auc = roc_auc_score(y_true, p_abn)
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float((tp + tn) / len(y_true)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "balanced_accuracy": float((sens + spec) / 2.0),
        "precision": float(prec),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auc": float(auc),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "n": int(len(y_true)),
    }


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        logits = model(x.to(device))
        ps.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


# --------------------------------------------------------------------------- training
def train_one(train_s, val_s, args, device) -> nn.Module:
    """Train on train_s; choose the best epoch by balanced accuracy on val_s only."""
    train_tf, eval_tf = build_transforms(args.img_size)
    g = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(CellDataset(train_s, train_tf), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, generator=g)
    val_loader = DataLoader(CellDataset(val_s, eval_tf), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers)

    model = make_model(args.model, pretrained=not args.no_pretrained).to(device)
    criterion = make_loss(args.loss, [l for _, l in train_s], args.gamma, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_score, best_state, bad_epochs = -1.0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * x.size(0)
        scheduler.step()

        yv, pv = predict(model, val_loader, device)
        vm = compute_metrics(yv, pv)
        score = vm["balanced_accuracy"]
        print(f"    epoch {epoch:02d}  loss {running / len(train_s):.4f}  "
              f"val bal-acc {score:.3f}  sens {vm['sensitivity']:.3f}  spec {vm['specificity']:.3f}")
        if score > best_score:
            best_score, bad_epochs = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                print(f"    early stop at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    return model


def split_train_val(samples, val_frac: float, seed: int):
    labels = [l for _, l in samples]
    tr, va = train_test_split(samples, test_size=val_frac, stratify=labels, random_state=seed)
    return tr, va


def summarize(rows: List[Dict[str, float]]) -> Dict[str, str]:
    keys = ["accuracy", "sensitivity", "specificity", "balanced_accuracy", "precision", "f1", "auc"]
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in rows], dtype=float)
        out[k] = f"{np.nanmean(vals):.4f} +/- {np.nanstd(vals):.4f}"
    return out


def save_results(out_dir: str, config: dict, rows: List[dict], summary: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump({"config": config, "folds": rows, "summary": summary}, f, indent=2)
    with open(os.path.join(out_dir, "folds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main(argv: Optional[Sequence[str]] = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dirs", nargs="+", required=True, help="Folders containing normal/ and abnormal/")
    ap.add_argument("--external-dirs", nargs="+", default=None,
                    help="If given: train on all of --data-dirs, test once on these (cross-dataset mode)")
    ap.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "mobilenet_v3"])
    ap.add_argument("--loss", default="wce", choices=["ce", "wce", "focal"])
    ap.add_argument("--gamma", type=float, default=2.0, help="Focal loss gamma")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6, help="Early stopping on validation (0 = off)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-pretrained", action="store_true", help="Random init (only for quick tests)")
    ap.add_argument("--max-folds", type=int, default=0, help="Run only the first N folds (quick tests)")
    ap.add_argument("--out", default="results/run")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    samples = collect_samples(args.data_dirs)
    labels = np.array([l for _, l in samples])
    print(f"Device: {device} | images: {len(samples)} "
          f"(normal {int((labels == 0).sum())}, abnormal {int((labels == 1).sum())})")
    config = vars(args).copy()
    rows: List[dict] = []
    t0 = time.time()

    if args.external_dirs:
        ext = collect_samples(args.external_dirs)
        print(f"Cross-dataset mode: train on {args.data_dirs} -> test on {args.external_dirs} ({len(ext)} images)")
        tr, va = split_train_val(samples, args.val_frac, args.seed)
        model = train_one(tr, va, args, device)
        _, eval_tf = build_transforms(args.img_size)
        y, p = predict(model, DataLoader(CellDataset(ext, eval_tf), batch_size=args.batch_size), device)
        m = compute_metrics(y, p)
        m["fold"] = "external"
        rows.append(m)
    else:
        skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
        for k, (tr_idx, te_idx) in enumerate(skf.split(np.zeros(len(labels)), labels), start=1):
            if args.max_folds and k > args.max_folds:
                break
            print(f"\nFold {k}/{args.folds}")
            train_pool = [samples[i] for i in tr_idx]
            test_s = [samples[i] for i in te_idx]
            tr, va = split_train_val(train_pool, args.val_frac, args.seed + k)
            model = train_one(tr, va, args, device)
            _, eval_tf = build_transforms(args.img_size)
            y, p = predict(model, DataLoader(CellDataset(test_s, eval_tf), batch_size=args.batch_size), device)
            m = compute_metrics(y, p)
            m["fold"] = k
            rows.append(m)
            print(f"  TEST fold {k}: acc {m['accuracy']:.3f}  sens {m['sensitivity']:.3f}  "
                  f"spec {m['specificity']:.3f}  auc {m['auc']:.3f}  (normal n={m['tn'] + m['fp']})")

    summary = summarize(rows)
    config["runtime_sec"] = round(time.time() - t0, 1)
    save_results(args.out, config, rows, summary)
    print("\nSUMMARY (mean +/- std over folds):")
    for k, v in summary.items():
        print(f"  {k:18s} {v}")
    print(f"Saved to {args.out}/results.json and folds.csv")
    return {"rows": rows, "summary": summary}


if __name__ == "__main__":
    main()
