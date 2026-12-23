"""
common.py — shared utilities for the wafer defect CNN optimization experiments.

Fixes applied relative to the original project (wafer/pic/train.py, eval.py):
  1. Validation uses the EXISTING `valid/` folder (original randomly re-split the
     training folder instead of using it).
  2. The `test/` folder is only ever touched by final evaluation scripts, never
     during training or model selection.
  3. A single fixed class-to-index mapping (sorted folder names) is asserted for
     every model / dataset split.
  4. Dataset paths are configurable via --data-root (no hardcoded paths).
  5. Training is reproducible: fixed seeds for random/numpy/torch/cuda and
     cudnn.deterministic=True.
  6. The best checkpoint (by validation accuracy) is saved per run.

Original files in wafer/pic/ are preserved unmodified for reference.
"""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# --------------------------------------------------------------------------
# Fixed class mapping (ImageFolder sorts alphabetically; this matches the
# numbering 1..9 in the project description).
# --------------------------------------------------------------------------
EXPECTED_CLASSES = [
    "Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
    "Near-Full", "Normal", "Random", "Scratch",
]

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")


def set_seed(seed: int = 42):
    """Make training/inference reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CNN(nn.Module):
    """
    Baseline CNN architecture (UNCHANGED from the original project):

        Conv2d(3 -> C1, 3x3, pad 1) + ReLU + MaxPool2d(2)
        Conv2d(C1 -> C2, 3x3, pad 1) + ReLU + MaxPool2d(2)
        Conv2d(C2 -> C3, 3x3, pad 1) + ReLU            (no pooling, as original)
        AdaptiveAvgPool2d((1, 1))
        Linear(C3 -> num_classes)

    `channels` defaults to (16, 32, 64) = the original Baseline.
    Channel-reduction variants only change the C1/C2/C3 numbers; the overall
    architecture and 224x224 input resolution stay identical.
    """

    def __init__(self, num_classes: int = 9, channels=(16, 32, 64)):
        super().__init__()
        c1, c2, c3 = channels
        self.channels = tuple(channels)
        self.features = nn.Sequential(
            nn.Conv2d(3, c1, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c1, c2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(c2, c3, 3, padding=1),
            nn.ReLU(),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(c3, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def get_transforms(augment_rotation: bool = False, rotation_degrees: int = 180):
    """
    Identical preprocessing for all models: Resize(224,224) + ToTensor
    (same as the original project — no normalization, same input resolution).
    Rotation augmentation is applied to TRAINING images only, and only when
    augment_rotation=True (Experiment B).
    """
    ops = []
    if augment_rotation:
        # torchvision: a single int -> angle uniform in [-degrees, +degrees].
        # 180 covers a full turn; wafer defect patterns are approximately
        # rotation-symmetric, so this is safe augmentation here.
        ops.append(transforms.RandomRotation(degrees=rotation_degrees))
    ops += [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ]
    return transforms.Compose(ops)


def build_datasets(data_root: str):
    """Build train/valid/test ImageFolder datasets with an asserted class map."""
    splits = {}
    for name in ("train", "valid", "test"):
        ds = datasets.ImageFolder(os.path.join(data_root, name))
        assert ds.classes == EXPECTED_CLASSES, (
            f"Class mapping mismatch in {name}: {ds.classes} != {EXPECTED_CLASSES}"
        )
        splits[name] = ds
    return splits


def dataset_stats(data_root: str) -> dict:
    """Per-class image counts for train/valid/test (Experiment E input)."""
    stats = {}
    for name in ("train", "valid", "test"):
        root = os.path.join(data_root, name)
        counts = {c: len(os.listdir(os.path.join(root, c)))
                  for c in sorted(os.listdir(root))}
        stats[name] = {"per_class": counts, "total": sum(counts.values())}
    return stats


def make_loader(dataset, batch_size=16, shuffle=False, num_workers=4,
               augment_rotation=False, rotation_degrees=180):
    """
    DataLoader bound to a split. For 'train' the augmentation flag is honoured;
    for 'valid'/'test' transforms are ALWAYS the plain eval pipeline, so
    augmentation can never leak into validation/test.
    """
    if augment_rotation and dataset.root.split(os.sep)[-1] == "train":
        tf = get_transforms(True, rotation_degrees)
    else:
        tf = get_transforms(False)
    ds = datasets.ImageFolder(dataset.root, transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0)


@torch.no_grad()
def evaluate(model, loader, device):
    """Return (y_true, y_pred, logits) lists for a loader."""
    model.eval()
    y_true, y_pred = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        y_true.extend(y.numpy())
        y_pred.extend(out.argmax(dim=1).cpu().numpy())
    return np.array(y_true), np.array(y_pred)


def full_metrics(y_true, y_pred, class_names=EXPECTED_CLASSES):
    """Accuracy / Precision / Recall / F1 (macro+weighted) / per-class / CM."""
    from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                                 f1_score, confusion_matrix, classification_report)
    m = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0),
    }
    per_class = {}
    cm = np.array(m["confusion_matrix"])
    for i, c in enumerate(class_names):
        support = int(cm[i].sum())                       # ground-truth samples
        correct = int(cm[i, i])                          # correct predictions
        per_class[c] = {
            "support": support,
            "correct": correct,
            "missed": support - correct,                  # missed detections
            "false_positives": int(cm[:, i].sum()) - correct,
            "recall": correct / support if support else 0.0,
            "precision": float(m["classification_report"][c]["precision"]),
            "f1": float(m["classification_report"][c]["f1-score"]),
        }
    m["per_class"] = per_class
    return m


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def base_arg_parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                   help="Root containing train/ valid/ test/ folders")
    p.add_argument("--seed", type=int, default=42)
    return p


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_model_from_ckpt(ckpt, device="cpu"):
    """Reconstruct the right architecture from a saved checkpoint dict."""
    mt = ckpt.get("model_type")
    mk = ckpt.get("model_kwargs") or {}
    nc = ckpt.get("num_classes", len(EXPECTED_CLASSES))
    if mt == "hybrid":
        from hybrid_model import HybridCNNTransformer
        model = HybridCNNTransformer(num_classes=nc,
                                     retention=ckpt.get("retention", 1.0))
    elif mt == "stn":
        from research_models import STNCNN
        model = STNCNN(num_classes=nc,
                       channels=tuple(ckpt.get("channels", (16, 32, 64))),
                       **mk)
    elif mt == "hybrid_ms":
        from research_models import HybridMS
        model = HybridMS(num_classes=nc, **mk)
    elif mt == "dtp":
        from research_models import DTPHybrid
        model = DTPHybrid(num_classes=nc, **mk)
    else:
        model = CNN(num_classes=nc,
                    channels=tuple(ckpt.get("channels", (16, 32, 64))))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()
