"""
trainer_p2.py — Phase-2 training protocol.

VERBATIM copy of the Phase-1 trainer protocol (src/trainer.py): same
optimizer (Adam 1e-3), batch size 16, epochs 20, same loaders via
common.build_datasets/make_loader, same best-by-VALIDATION selection,
same checkpoint format. The ONLY changes:
  * outputs are redirected to phase2/models and phase2/results
  * four extra model_type branches for the Task-3 equivariant models
Phase-1 code and results are never touched.
"""

import json
import os
import time

import numpy as np
import torch

import p2_paths
from common import (EXPECTED_CLASSES, build_datasets, count_parameters,
                    get_device, make_loader, set_seed)

# redirect Phase-1 output dirs to phase2 (module-level globals)
MODELS_DIR = p2_paths.P2_MODELS
RESULTS_DIR = p2_paths.P2_RESULTS


def run_training(model_name: str, channels=(16, 32, 64),
                augment_rotation: bool = False, rotation_degrees: int = 180,
                epochs: int = 20, batch_size: int = 16, lr: float = 1e-3,
                seed: int = 42, data_root: str = None,
                num_workers: int = 4, model_type: str = "cnn",
                retention: float = 1.0, loss: str = "ce",
                model_kwargs: dict = None):
    from common import DEFAULT_DATA_ROOT
    data_root = data_root or DEFAULT_DATA_ROOT
    device = get_device()
    set_seed(seed)

    cfg = {
        "model_name": model_name,
        "model_type": model_type,
        "channels": list(channels),
        "retention": retention,
        "augment_rotation": augment_rotation,
        "rotation_degrees": rotation_degrees if augment_rotation else None,
        "epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed,
        "optimizer": "Adam",
        "loss": "FocalLoss(gamma=2)" if loss == "focal" else "CrossEntropyLoss",
        "model_kwargs": model_kwargs or {},
        "input_resolution": [224, 224],
        "device": device,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    }

    # --- datasets (train from train/, validation from the EXISTING valid/) ---
    splits = build_datasets(data_root)
    train_ds_plain, valid_ds, _ = splits["train"], splits["valid"], splits["test"]
    train_loader = make_loader(train_ds_plain, batch_size, shuffle=True,
                              num_workers=num_workers,
                              augment_rotation=augment_rotation,
                              rotation_degrees=rotation_degrees)
    valid_loader = make_loader(valid_ds, batch_size, shuffle=False,
                              num_workers=num_workers)

    model_kwargs = model_kwargs or {}
    if model_type == "dtp_v3":
        from dtp_v3 import DTPv3Hybrid
        model = DTPv3Hybrid(num_classes=len(EXPECTED_CLASSES),
                           **model_kwargs).to(device)
    elif model_type == "dtp_v31":
        from dtp_v31 import DTPv31Hybrid
        model = DTPv31Hybrid(num_classes=len(EXPECTED_CLASSES),
                           **model_kwargs).to(device)
    elif model_type in ("c4_plain", "c4_hybrid", "c4_hybrid_ws", "c2_hybrid"):
        from equivariant_models import EQUIV_REGISTRY
        model = EQUIV_REGISTRY[model_type](
            num_classes=len(EXPECTED_CLASSES), **model_kwargs).to(device)
    elif model_type == "hybrid":
        from hybrid_model import HybridCNNTransformer
        model = HybridCNNTransformer(num_classes=len(EXPECTED_CLASSES),
                                      retention=retention).to(device)
    elif model_type == "hybrid_ms":
        from research_models import HybridMS
        model = HybridMS(num_classes=len(EXPECTED_CLASSES),
                         **model_kwargs).to(device)
    else:
        from common import CNN
        model = CNN(num_classes=len(EXPECTED_CLASSES),
                    channels=channels).to(device)
    n_params = count_parameters(model)
    cfg["num_parameters"] = n_params

    if loss == "focal":
        from research_models import FocalLoss
        criterion = FocalLoss(gamma=2.0)
    else:
        criterion = torch.nn.CrossEntropyLoss()
    if model_type in ("dtp_v3", "dtp_v31"):
        _ce = criterion

        def criterion(logits, target, _m=model, _ce=_ce):
            out = _ce(logits, target)
            aux = _m.aux_loss()
            if aux is not None:
                out = out + aux
            return out
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best = {"val_accuracy": -1.0, "epoch": -1, "val_f1_macro": None}
    history = []
    ckpt_path = os.path.join(MODELS_DIR, f"{model_name}_best.pth")
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()
        # ---- train ----
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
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

        # ---- validation (existing valid/ folder; never the test folder) ----
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for x, y in valid_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                pred = model(x).argmax(1)
                val_correct += (pred == y).sum().item()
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
            best = {"val_accuracy": val_acc, "epoch": epoch + 1,
                    "val_f1_macro": None}
            torch.save({"state_dict": model.state_dict(),
                        "channels": list(channels),
                        "model_type": model_type,
                        "retention": retention,
                        "model_kwargs": model_kwargs,
                        "loss": cfg["loss"],
                        "num_classes": len(EXPECTED_CLASSES),
                        "class_to_idx": {c: i for i, c in enumerate(EXPECTED_CLASSES)},
                        "epoch": epoch + 1, "val_accuracy": val_acc,
                        "model_name": model_name, "config": cfg}, ckpt_path)

    # final bookkeeping
    cfg["best_epoch"] = best["epoch"]
    cfg["best_val_accuracy"] = best["val_accuracy"]
    cfg["checkpoint"] = ckpt_path
    cfg_path = os.path.join(RESULTS_DIR, "configs", f"{model_name}_config.json")
    os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
    with open(cfg_path, "w") as f:
        json.dump(cfg, f, indent=2)
    hist_path = os.path.join(RESULTS_DIR, f"{model_name}_history.csv")
    import csv
    with open(hist_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    print(f"[{model_name}] done. best val_acc={best['val_accuracy']:.4f} "
          f"@ epoch {best['epoch']}  params={n_params}  -> {ckpt_path}", flush=True)
    return cfg, history