"""
trainer_p3.py — Phase 3 training protocol. Clone of src/trainer.py with
THREE Phase-3-specific changes (Phase 1/2 code stays untouched):

  1. contrast_jitter: training-only ColorJitter(contrast=c) -> factor
     ~ U[1-c, 1+c] (c=0.5 covers the x0.7 / x0.5 eval shifts). Applied
     AFTER RandomRotation, BEFORE Resize; NEVER on valid/test.
  2. Checkpoints/config/history written under phase3/ (never Phase 1 dirs).
  3. Protocol otherwise IDENTICAL: Adam 1e-3, bs=16, 20 epochs, seed 42,
     best-by-VALIDATION accuracy, test set never touched.
"""
import csv
import json
import os
import time

import numpy as np
import torch
from torchvision import transforms

import p3_paths  # noqa: F401
from common import (CNN, EXPECTED_CLASSES, build_datasets, count_parameters,
                    get_device, get_transforms, set_seed)


def make_loader_p3(dataset, batch_size=16, shuffle=False, num_workers=4,
                   augment_rotation=False, rotation_degrees=180,
                   contrast_jitter=0.0, style_jitter=None):
    """Train split gets rotation + contrast (+ optional Fourier style)
    augmentation; valid/test always the plain eval pipeline (augmentation
    can never leak). style_jitter: dict of StyleAmpJitter kwargs or None
    (Phase 3-D1, additive — default off keeps A-cycle behavior)."""
    is_train = dataset.root.split(os.sep)[-1] == "train"
    if is_train and (augment_rotation or contrast_jitter > 0
                     or style_jitter):
        ops = []
        if augment_rotation:
            ops.append(transforms.RandomRotation(degrees=rotation_degrees))
        if contrast_jitter > 0:
            ops.append(transforms.ColorJitter(brightness=0.0,
                                              contrast=contrast_jitter,
                                              saturation=0.0, hue=0.0))
        ops += [transforms.Resize((224, 224)), transforms.ToTensor()]
        if style_jitter:
            from style_aug import StyleAmpJitter
            ops.append(StyleAmpJitter(**style_jitter))
        tf = transforms.Compose(ops)
    else:
        tf = get_transforms(False)
    from torch.utils.data import DataLoader
    from torchvision import datasets
    ds = datasets.ImageFolder(dataset.root, transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=True,
                      persistent_workers=num_workers > 0)


def build_model_p3(model_type, num_classes, model_kwargs, channels, retention):
    if model_type == "hybrid":
        from hybrid_model import HybridCNNTransformer
        return HybridCNNTransformer(num_classes=num_classes,
                                     retention=retention)
    if model_type == "stn":
        from research_models import STNCNN
        return STNCNN(num_classes=num_classes, channels=channels,
                      **model_kwargs)
    if model_type == "hybrid_ms":
        from research_models import HybridMS
        return HybridMS(num_classes=num_classes, **model_kwargs)
    if model_type == "dtp":
        from research_models import DTPHybrid
        return DTPHybrid(num_classes=num_classes, **model_kwargs)
    return CNN(num_classes=num_classes, channels=channels)


def run_training_p3(model_name, channels=(16, 32, 64),
                    augment_rotation=False, rotation_degrees=180,
                    epochs=20, batch_size=16, lr=1e-3, seed=42,
                    data_root=None, num_workers=4, model_type="cnn",
                    retention=1.0, loss="ce", model_kwargs=None,
                    contrast_jitter=0.0, style_jitter=None):
    from common import DEFAULT_DATA_ROOT
    data_root = data_root or DEFAULT_DATA_ROOT
    device = get_device()
    set_seed(seed)

    cfg = {
        "phase": 3, "model_name": model_name, "model_type": model_type,
        "channels": list(channels), "retention": retention,
        "augment_rotation": augment_rotation,
        "rotation_degrees": rotation_degrees if augment_rotation else None,
        "contrast_jitter": contrast_jitter,
        "style_jitter": style_jitter,
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "optimizer": "Adam",
        "loss": "FocalLoss(gamma=2)" if loss == "focal" else "CrossEntropyLoss",
        "model_kwargs": model_kwargs or {},
        "input_resolution": [224, 224], "device": device,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }

    splits = build_datasets(data_root)
    train_ds, valid_ds = splits["train"], splits["valid"]
    train_loader = make_loader_p3(train_ds, batch_size, shuffle=True,
                                  num_workers=num_workers,
                                  augment_rotation=augment_rotation,
                                  rotation_degrees=rotation_degrees,
                                  contrast_jitter=contrast_jitter,
                                  style_jitter=style_jitter)
    valid_loader = make_loader_p3(valid_ds, batch_size, shuffle=False,
                                  num_workers=num_workers)

    model_kwargs = model_kwargs or {}
    model = build_model_p3(model_type, len(EXPECTED_CLASSES), model_kwargs,
                           channels, retention).to(device)
    n_params = count_parameters(model)
    cfg["num_parameters"] = n_params

    if loss == "focal":
        from research_models import FocalLoss
        criterion = FocalLoss(gamma=2.0)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best = {"val_accuracy": -1.0, "epoch": -1}
    history = []
    ckpt_path = os.path.join(p3_paths.P3_MODELS, f"{model_name}_best.pth")

    for epoch in range(epochs):
        t0 = time.time()
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pred = model(x)
            loss_val = criterion(pred, y)
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            train_loss += loss_val.item() * y.size(0)
            train_correct += (pred.detach().argmax(1) == y).sum().item()
            train_total += y.size(0)
        train_loss /= train_total
        train_acc = train_correct / train_total

        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in valid_loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                val_correct += (model(x).argmax(1) == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total

        rec = {"epoch": epoch + 1,
               "train_loss": round(train_loss, 5),
               "train_accuracy": round(train_acc, 5),
               "val_accuracy": round(val_acc, 5),
               "epoch_seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[{model_name}] epoch {epoch+1:2d}/{epochs}  "
              f"train_loss={train_loss:.4f}  val_acc={val_acc:.4f}  "
              f"({rec['epoch_seconds']}s)", flush=True)

        if val_acc > best["val_accuracy"]:
            best = {"val_accuracy": val_acc, "epoch": epoch + 1}
            torch.save({"state_dict": model.state_dict(),
                        "channels": list(channels),
                        "model_type": model_type,
                        "retention": retention,
                        "model_kwargs": model_kwargs,
                        "loss": cfg["loss"],
                        "num_classes": len(EXPECTED_CLASSES),
                        "class_to_idx": {c: i for i, c in
                                         enumerate(EXPECTED_CLASSES)},
                        "epoch": epoch + 1, "val_accuracy": val_acc,
                        "model_name": model_name,
                        "contrast_jitter": contrast_jitter,
                        "config": cfg}, ckpt_path)

    cfg["best_epoch"] = best["epoch"]
    cfg["best_val_accuracy"] = best["val_accuracy"]
    cfg["checkpoint"] = ckpt_path
    cfg_path = os.path.join(p3_paths.P3_RESULTS, "configs",
                            f"{model_name}_config.json")
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    hist_path = os.path.join(p3_paths.P3_RESULTS,
                             f"{model_name}_history.csv")
    with open(hist_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    print(f"[{model_name}] done. best val_acc={best['val_accuracy']:.4f} "
          f"@ epoch {best['epoch']}  params={n_params}  -> {ckpt_path}",
          flush=True)
    return cfg, history