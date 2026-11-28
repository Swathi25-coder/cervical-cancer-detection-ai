"""
Segmentation-guided, imbalance-aware cervical cell classification (Objective 2).

Model
  * Shared encoder: ImageNet-pretrained EfficientNet-B0.
  * Segmentation branch: light U-Net decoder over encoder skips -> 3 classes
    (background, cytoplasm, nucleus). Loss = boundary-weighted CE + soft Dice.
  * Segmentation-guided classifier: deepest features are pooled three ways
    (global, nucleus-weighted, whole-cell-weighted, using the predicted masks)
    and concatenated with soft morphology features (nucleus area, cytoplasm area,
    N/C ratio) before an MLP head.
  * Classification loss: CE, class-weighted CE or focal loss.

Ablation variants (--variant)
  baseline : encoder + GAP classifier only             (no segmentation)
  seg      : + segmentation branch (multi-task), classifier still uses GAP
  guided   : + mask-guided pooling + morphology features (full model)
  Combine with --loss ce|wce|focal.

Protocol (same as cv_experiment.py): stratified 5-fold CV; inside each training
fold a stratified validation split picks the best epoch; the test fold is used once.
Reports classification metrics and nucleus/cytoplasm Dice on the test folds.

Cross-dataset: --external-dirs <root with normal/ and abnormal/> trains on all
Herlev images (with a validation split) and tests once on the external images
(masks are not needed at test time).

Data: Herlev smear2005 "New database pictures" folder (917 cells, 7 classes,
masks are the *-d.bmp files). The three normal_* classes -> normal, the rest -> abnormal.

Example (Colab):
  python src/seg_guided.py --herlev "smear2005/smear2005/New database pictures" \
      --variant guided --loss focal --out results/guided_focal
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import models

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
RED, BLUE, DARKBLUE = (255, 0, 0), (0, 0, 255), (0, 0, 128)


# =============================================================== Herlev loading
def is_mask(path: str) -> bool:
    return os.path.splitext(os.path.basename(path))[0].lower().endswith("-d")


def find_herlev(root: str) -> List[Tuple[str, str, int, str]]:
    """Return (image_path, mask_path, binary_label, class_name)."""
    items = []
    for cls_dir in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(cls_dir):
            continue
        cls = os.path.basename(cls_dir)
        label = 0 if cls.lower().startswith("normal") else 1
        files = os.listdir(cls_dir)
        masks = {os.path.splitext(f)[0].lower()[:-2]: f for f in files
                 if f.lower().endswith(".bmp") and is_mask(f)}
        for f in sorted(files):
            if not f.lower().endswith(IMG_EXTS) or is_mask(f):
                continue
            stem = os.path.splitext(f)[0].lower()
            if stem in masks:
                items.append((os.path.join(cls_dir, f), os.path.join(cls_dir, masks[stem]), label, cls))
    if not items:
        raise RuntimeError(f"No image/mask pairs found in {root}")
    return items


def detect_color_roles(items, n: int = 60) -> Dict[Tuple[int, int, int], int]:
    """Decide which of red / light-blue is the nucleus: the cytoplasm surrounds the
    nucleus, so nucleus pixels lie closer to the cell centre on average."""
    dist = {RED: [], BLUE: []}
    for _, mpath, _, _ in items[:: max(1, len(items) // n)]:
        m = np.array(Image.open(mpath).convert("RGB"))
        cell = np.all(m == RED, -1) | np.all(m == BLUE, -1)
        if not cell.any():
            continue
        yy, xx = np.nonzero(cell)
        cy, cx = yy.mean(), xx.mean()
        scale = np.sqrt(cell.sum())
        for c in dist:
            y, x = np.nonzero(np.all(m == c, -1))
            if len(y):
                dist[c].append(np.hypot(y - cy, x - cx).mean() / scale)
    md = {c: float(np.mean(v)) if v else 9.9 for c, v in dist.items()}
    nucleus = min(md, key=md.get)
    cytoplasm = BLUE if nucleus == RED else RED
    print(f"Mask colours: mean distance to cell centre red={md[RED]:.3f} light-blue={md[BLUE]:.3f} "
          f"-> nucleus={'RED' if nucleus == RED else 'LIGHT-BLUE'}, "
          f"cytoplasm={'RED' if cytoplasm == RED else 'LIGHT-BLUE'}, background=dark-blue/grey/black")
    return {nucleus: 2, cytoplasm: 1}


def decode_mask(mpath: str, roles) -> np.ndarray:
    m = np.array(Image.open(mpath).convert("RGB"))
    out = np.zeros(m.shape[:2], np.uint8)  # background by default
    for color, idx in roles.items():
        out[np.all(m == color, axis=-1)] = idx
    return out


def load_arrays(items, roles, size: int):
    """Pre-load and resize everything once (917 small cells fit in memory)."""
    imgs, masks = [], []
    for ipath, mpath, _, _ in items:
        im = Image.open(ipath).convert("RGB").resize((size, size), Image.BILINEAR)
        mk = Image.fromarray(decode_mask(mpath, roles)).resize((size, size), Image.NEAREST)
        imgs.append(torch.from_numpy(np.array(im)).permute(2, 0, 1).contiguous())
        masks.append(torch.from_numpy(np.array(mk)).long())
    return torch.stack(imgs), torch.stack(masks)


def collect_folder(roots: Sequence[str]) -> List[Tuple[str, int]]:
    out = []
    for root in roots:
        for cls, label in (("normal", 0), ("abnormal", 1)):
            d = os.path.join(root, cls)
            if not os.path.isdir(d):
                raise FileNotFoundError(f"Missing class folder: {d}")
            for dp, _, fs in os.walk(d):
                out += [(os.path.join(dp, f), label) for f in sorted(fs)
                        if f.lower().endswith(IMG_EXTS) and not is_mask(f)]
    return out


# =============================================================== datasets
class CellSegDataset(Dataset):
    def __init__(self, imgs, masks, labels, idx, train: bool):
        self.imgs, self.masks, self.labels = imgs, masks, labels
        self.idx = list(idx)
        self.train = train

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = self.idx[i]
        x = self.imgs[j].float() / 255.0
        m = self.masks[j].clone()
        if self.train:  # joint geometric augmentation + colour jitter on the image
            k = random.randint(0, 3)
            x, m = torch.rot90(x, k, (1, 2)), torch.rot90(m, k, (0, 1))
            if random.random() < 0.5:
                x, m = x.flip(2), m.flip(1)
            if random.random() < 0.5:
                x, m = x.flip(1), m.flip(0)
            b = 1 + (random.random() - 0.5) * 0.3
            c = 1 + (random.random() - 0.5) * 0.3
            mean = x.mean()
            x = ((x - mean) * c + mean) * b
            x = x.clamp(0, 1)
        x = (x - MEAN) / STD
        return x, m, int(self.labels[j])


class FolderDataset(Dataset):
    def __init__(self, samples, size: int):
        self.samples, self.size = samples, size

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        p, y = self.samples[i]
        im = Image.open(p).convert("RGB").resize((self.size, self.size), Image.BILINEAR)
        x = torch.from_numpy(np.array(im)).permute(2, 0, 1).float() / 255.0
        x = (x - MEAN) / STD
        return x, torch.zeros(self.size, self.size, dtype=torch.long), y


# =============================================================== model
class ConvBlock(nn.Sequential):
    def __init__(self, cin, cout):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class SegGuidedNet(nn.Module):
    SKIP_IDX = (1, 2, 3, 5)  # strides 2, 4, 8, 16  (channels 16, 24, 40, 112)

    def __init__(self, variant: str = "guided", pretrained: bool = True, n_seg: int = 3):
        super().__init__()
        self.variant = variant
        w = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.features = models.efficientnet_b0(weights=w).features  # 9 blocks, last = 1280 ch, stride 32
        feat_ch = 1280
        if variant != "baseline":
            self.dec4 = ConvBlock(feat_ch + 112, 128)
            self.dec3 = ConvBlock(128 + 40, 64)
            self.dec2 = ConvBlock(64 + 24, 48)
            self.dec1 = ConvBlock(48 + 16, 32)
            self.seg_head = nn.Conv2d(32, n_seg, 1)
        in_cls = feat_ch * (3 if variant == "guided" else 1) + (3 if variant == "guided" else 0)
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(in_cls, 256), nn.ReLU(inplace=True),
                                        nn.Dropout(0.2), nn.Linear(256, 2))

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        skips = {}
        h = x
        for i, block in enumerate(self.features):
            h = block(h)
            if i in self.SKIP_IDX:
                skips[i] = h
        f = h  # B x 1280 x H/32 x W/32
        gap = f.mean(dim=(2, 3))
        seg_logits = None
        if self.variant != "baseline":
            d = self.dec4(torch.cat([self._up(f, skips[5]), skips[5]], 1))
            d = self.dec3(torch.cat([self._up(d, skips[3]), skips[3]], 1))
            d = self.dec2(torch.cat([self._up(d, skips[2]), skips[2]], 1))
            d = self.dec1(torch.cat([self._up(d, skips[1]), skips[1]], 1))
            seg_logits = F.interpolate(self.seg_head(d), size=x.shape[-2:], mode="bilinear", align_corners=False)
        if self.variant == "guided":
            prob = torch.softmax(seg_logits, 1)
            nuc, cyt = prob[:, 2:3], prob[:, 1:2]
            cell = nuc + cyt
            nuc_s = F.adaptive_avg_pool2d(nuc, f.shape[-2:])
            cell_s = F.adaptive_avg_pool2d(cell, f.shape[-2:])
            pool_nuc = (f * nuc_s).sum((2, 3)) / (nuc_s.sum((2, 3)) + 1e-6)
            pool_cell = (f * cell_s).sum((2, 3)) / (cell_s.sum((2, 3)) + 1e-6)
            a_nuc, a_cyt = nuc.mean((1, 2, 3)), cyt.mean((1, 2, 3))
            morph = torch.stack([a_nuc, a_cyt, a_nuc / (a_nuc + a_cyt + 1e-6)], 1)
            z = torch.cat([gap, pool_nuc, pool_cell, morph], 1)
        else:
            z = gap
        return self.classifier(z), seg_logits


# =============================================================== losses
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("alpha", alpha)

    def forward(self, logits, y):
        logp = F.log_softmax(logits, 1).gather(1, y[:, None]).squeeze(1)
        loss = -((1 - logp.exp()) ** self.gamma) * logp
        if self.alpha is not None:
            loss = loss * self.alpha[y]
        return loss.mean()


def make_cls_loss(kind, labels, gamma, device):
    cnt = np.bincount(np.asarray(labels), minlength=2).astype(np.float32)
    w = torch.tensor(cnt.sum() / (2 * np.maximum(cnt, 1)), device=device)
    if kind == "ce":
        return nn.CrossEntropyLoss()
    if kind == "wce":
        return nn.CrossEntropyLoss(weight=w)
    return FocalLoss(gamma, w).to(device)


def boundary_map(m: torch.Tensor, width: int = 3) -> torch.Tensor:
    """1 on pixels within `width` of a label change, else 0."""
    oh = F.one_hot(m, 3).permute(0, 3, 1, 2).float()
    k = 2 * width + 1
    dil = F.max_pool2d(oh, k, 1, width)
    ero = -F.max_pool2d(-oh, k, 1, width)
    return ((dil - ero).sum(1) > 0).float()


def seg_loss(logits, m, boundary_weight: float):
    w = 1.0 + boundary_weight * boundary_map(m)
    ce = (F.cross_entropy(logits, m, reduction="none") * w).sum() / w.sum()
    p = torch.softmax(logits, 1)
    oh = F.one_hot(m, 3).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + oh.sum((0, 2, 3)) + 1)
    return ce + dice[1:].mean()  # Dice on cytoplasm + nucleus


# =============================================================== metrics
def cls_metrics(y, p, thr=0.5):
    yp = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    try:
        auc = roc_auc_score(y, p)
    except ValueError:
        auc = float("nan")
    return {"accuracy": (tp + tn) / len(y), "sensitivity": sens, "specificity": spec,
            "balanced_accuracy": (sens + spec) / 2, "precision": tp / (tp + fp) if tp + fp else 0.0,
            "f1": f1_score(y, yp, zero_division=0), "auc": auc,
            "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn), "n": int(len(y))}


@torch.no_grad()
def evaluate(model, loader, device, with_seg: bool):
    model.eval()
    ys, ps = [], []
    inter = np.zeros(3)
    union = np.zeros(3)
    for x, m, y in loader:
        x, m = x.to(device), m.to(device)
        logits, seg = model(x)
        ps.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
        ys.append(y.numpy())
        if with_seg and seg is not None:
            pred = seg.argmax(1)
            for c in (1, 2):
                inter[c] += ((pred == c) & (m == c)).sum().item()
                union[c] += (pred == c).sum().item() + (m == c).sum().item()
    res = cls_metrics(np.concatenate(ys), np.concatenate(ps))
    if with_seg and union.sum() > 0:
        res["dice_cytoplasm"] = 2 * inter[1] / max(union[1], 1)
        res["dice_nucleus"] = 2 * inter[2] / max(union[2], 1)
    return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in res.items()}


# =============================================================== training
def train_fold(train_ds, val_ds, labels_tr, args, device):
    model = SegGuidedNet(args.variant, pretrained=not args.no_pretrained).to(device)
    cls_loss = make_cls_loss(args.loss, labels_tr, args.gamma, device)
    enc = list(model.features.parameters())
    rest = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr}, {"params": rest, "lr": args.lr * 5}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True)
    vl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    best, best_state, bad = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        for x, m, y in tl:
            x, m, y = x.to(device), m.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits, seg = model(x)
            loss = cls_loss(logits.float(), y)
            if seg is not None:
                loss = loss + args.seg_weight * seg_loss(seg.float(), m, args.boundary_weight)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
        sched.step()
        vm = evaluate(model, vl, device, with_seg=args.variant != "baseline")
        extra = f"  nucDice {vm['dice_nucleus']:.3f}" if "dice_nucleus" in vm else ""
        print(f"    epoch {ep:02d}  loss {tot / len(train_ds):.4f}  val bal-acc {vm['balanced_accuracy']:.3f}  "
              f"sens {vm['sensitivity']:.3f}  spec {vm['specificity']:.3f}{extra}")
        # validation-only model selection; AUC and nucleus Dice break ties
        score = vm["balanced_accuracy"] + 1e-3 * np.nan_to_num(vm["auc"]) + 1e-3 * vm.get("dice_nucleus", 0.0)
        if score > best:
            best, bad = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if args.patience and bad >= args.patience:
                print(f"    early stop at epoch {ep}")
                break
    model.load_state_dict(best_state)
    return model


def summarize(rows):
    keys = [k for k in ("accuracy", "sensitivity", "specificity", "balanced_accuracy", "precision", "f1",
                        "auc", "dice_nucleus", "dice_cytoplasm") if k in rows[0]]
    return {k: f"{np.nanmean([r[k] for r in rows]):.4f} +/- {np.nanstd([r[k] for r in rows]):.4f}" for k in keys}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--herlev", required=True, help='Path to "New database pictures"')
    ap.add_argument("--external-dirs", nargs="+", default=None, help="Cross-dataset test roots (normal/ abnormal/)")
    ap.add_argument("--variant", default="guided", choices=["baseline", "seg", "guided"])
    ap.add_argument("--loss", default="focal", choices=["ce", "wce", "focal"])
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--seg-weight", type=float, default=1.0)
    ap.add_argument("--boundary-weight", type=float, default=4.0, help="Extra CE weight on boundary pixels")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--patience", type=int, default=7)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="results/seg_guided")
    args = ap.parse_args(argv)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    items = find_herlev(args.herlev)
    roles = detect_color_roles(items)
    imgs, masks = load_arrays(items, roles, args.img_size)
    labels = np.array([it[2] for it in items])
    nuc_frac = (masks == 2).float().mean().item()
    cyt_frac = (masks == 1).float().mean().item()
    print(f"Device {device} | Herlev pairs {len(items)} (normal {(labels == 0).sum()}, abnormal {(labels == 1).sum()}) "
          f"| mean pixel share: nucleus {nuc_frac:.3f}, cytoplasm {cyt_frac:.3f}")
    print(f"Variant={args.variant}  loss={args.loss}")
    rows, t0 = [], time.time()

    if args.external_dirs:
        ext = collect_folder(args.external_dirs)
        tr, va = train_test_split(np.arange(len(items)), test_size=args.val_frac, stratify=labels,
                                  random_state=args.seed)
        model = train_fold(CellSegDataset(imgs, masks, labels, tr, True),
                           CellSegDataset(imgs, masks, labels, va, False), labels[tr], args, device)
        el = DataLoader(FolderDataset(ext, args.img_size), batch_size=args.batch_size, num_workers=args.workers)
        r = evaluate(model, el, device, with_seg=False)
        r["fold"] = "external"
        rows.append(r)
        print(f"  EXTERNAL ({len(ext)} images): acc {r['accuracy']:.3f} sens {r['sensitivity']:.3f} "
              f"spec {r['specificity']:.3f} auc {r['auc']:.3f}")
    else:
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
        for k, (tr_all, te) in enumerate(skf.split(np.zeros(len(labels)), labels), 1):
            if args.max_folds and k > args.max_folds:
                break
            print(f"\nFold {k}/{args.folds}")
            tr, va = train_test_split(tr_all, test_size=args.val_frac, stratify=labels[tr_all],
                                      random_state=args.seed + k)
            model = train_fold(CellSegDataset(imgs, masks, labels, tr, True),
                               CellSegDataset(imgs, masks, labels, va, False), labels[tr], args, device)
            tl = DataLoader(CellSegDataset(imgs, masks, labels, te, False), batch_size=args.batch_size,
                            num_workers=args.workers)
            r = evaluate(model, tl, device, with_seg=args.variant != "baseline")
            r["fold"] = k
            rows.append(r)
            seg_txt = f"  nucDice {r['dice_nucleus']:.3f}  cytDice {r['dice_cytoplasm']:.3f}" if "dice_nucleus" in r else ""
            print(f"  TEST fold {k}: acc {r['accuracy']:.3f}  sens {r['sensitivity']:.3f}  spec {r['specificity']:.3f}  "
                  f"auc {r['auc']:.3f}{seg_txt}  (normal n={r['tn'] + r['fp']})")

    summary = summarize(rows)
    os.makedirs(args.out, exist_ok=True)
    cfg = vars(args).copy()
    cfg["runtime_sec"] = round(time.time() - t0, 1)
    cfg["mask_roles"] = {str(c): i for c, i in roles.items()}
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"config": cfg, "folds": rows, "summary": summary}, f, indent=2)
    with open(os.path.join(args.out, "folds.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print("\nSUMMARY (mean +/- std):")
    for k, v in summary.items():
        print(f"  {k:18s} {v}")
    print(f"Saved to {args.out}/results.json")


if __name__ == "__main__":
    main()
