#!/usr/bin/env python
"""
benchmark_gpu.py — PART 8: GPU inference benchmark (all models).

Rules honoured:
  * SAME GPU, SAME test images (independent test/ folder, 702 images),
    SAME resolution 224x224, SAME batch sizes, SAME preprocessing and
    SAME timing methodology for every model.
  * Model-only latency: images preloaded to GPU tensors once; only forward
    passes are timed (torch.inference_mode, warm-up, cuda synchronize,
    multiple repeats). End-to-end latency (disk+preprocess+inference) is
    reported separately.
  * FLOPs measured with torch.utils.flop_counter.FlopCounterMode on a
    real batch-1 forward pass (captures pruned sequence lengths too).
  * No numbers are invented — everything is measured on this machine.
"""
import argparse
import csv
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (DEFAULT_DATA_ROOT, EXPECTED_CLASSES, MODELS_DIR,
                    PLOTS_DIR, RESULTS_DIR, build_model_from_ckpt,
                    get_transforms, set_seed)


def gpu_info():
    info = {
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_memory_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
        "gpu_SMs": torch.cuda.get_device_properties(0).multi_processor_count,
        "compute_capability": f"{torch.cuda.get_device_properties(0).major}."
                              f"{torch.cuda.get_device_properties(0).minor}",
    }
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,"
                              "temperature.gpu,power.draw", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        info["nvidia_smi"] = out.stdout.strip()
    except Exception:
        pass
    return info


def load_ckpt(name, device):
    for cand in (f"{name}_best.pth", f"{name}.pth"):
        p = os.path.join(MODELS_DIR, cand)
        if os.path.exists(p):
            return torch.load(p, map_location=device, weights_only=False), p
    raise FileNotFoundError(f"no checkpoint for {name}")


def load_test_tensors(data_root, device):
    """Preprocess the test folder ONCE -> GPU tensor (outside any timing)."""
    tf = get_transforms(False)
    ds = datasets.ImageFolder(os.path.join(data_root, "test"), transform=tf)
    assert ds.classes == EXPECTED_CLASSES
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=4)
    xs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            xs.append(x.to(device))
            ys.append(y.numpy())
    return torch.cat(xs, dim=0), np.concatenate(ys)


def time_blocks(model, X, batch_size, repeats, warmup_batches=20):
    """Time model-only forward passes over the WHOLE test tensor."""
    n = X.shape[0]
    with torch.inference_mode():
        for i in range(0, min(warmup_batches * batch_size, n), batch_size):
            model(X[i:i + batch_size])
    torch.cuda.synchronize()
    totals = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for i in range(0, n, batch_size):
                model(X[i:i + batch_size])
        torch.cuda.synchronize()
        totals.append(time.perf_counter() - t0)
    return totals


def count_flops(model, X1):
    from torch.utils.flop_counter import FlopCounterMode
    # NOTE: do NOT use inference_mode/no_grad here — under inference mode the
    # fused TransformerEncoderLayer fast path is not observable by
    # FlopCounterMode and reports 0 FLOPs for the encoder (verified on this
    # machine: torch 2.14.1). A plain grad-enabled forward gives the true
    # count; we never call backward, so memory use is trivial at batch=1.
    with FlopCounterMode(display=False) as fcp:
        model(X1)
    total = fcp.get_total_flops()
    return int(total), int(total // 2)  # MACs ~= FLOPs/2 for these ops


def time_end_to_end(model, data_root, device, n_images=100):
    """Separate end-to-end measurement: disk read + preprocess + inference."""
    from PIL import Image
    tf = get_transforms(False)
    root = os.path.join(data_root, "test")
    paths = []
    for c in EXPECTED_CLASSES:
        cd = os.path.join(root, c)
        paths += [os.path.join(cd, f) for f in sorted(os.listdir(cd))][:n_images // 9 + 1]
    paths = paths[:n_images]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for pth in paths:
            img = Image.open(pth).convert("RGB")
            x = tf(img).unsqueeze(0).to(device)
            model(x)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dt / len(paths), len(paths)


def main():
    p = argparse.ArgumentParser(description="GPU inference benchmark (PART 8).")
    p.add_argument("--data-root", default=DEFAULT_DATA_ROOT)
    p.add_argument("--models", nargs="*",
                   default=["baseline", "opt_a", "opt_b", "opt_c", "rotation",
                            "hybrid", "token_pruning_75", "token_pruning_50",
                            "token_pruning_25", "mixed_cr_rot",
                            "hybrid_rot", "hybrid_rot_tp50"])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--batch-sizes", type=int, nargs="*", default=[1, 16])
    p.add_argument("--out-prefix", default="",
                   help="Prefix for output files (e.g. 'research_' keeps the "
                        "original gpu_benchmark.json intact)")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        print("WARNING: no CUDA device — benchmark would be CPU-only.")
    set_seed(42)

    info = gpu_info()
    print(json.dumps(info, indent=2))

    X, y_true = load_test_tensors(args.data_root, device)
    print(f"Loaded {X.shape[0]} test images at {tuple(X.shape[1:])} on {device}")

    rows = []
    for name in args.models:
        try:
            ckpt, ckpt_path = load_ckpt(name, device)
        except FileNotFoundError as e:
            print(f"[bench] SKIP {name}: {e}")
            continue
        model = build_model_from_ckpt(ckpt, device)
        # DTP: apply calibrated adaptive theta if present in the checkpoint
        if ckpt.get("theta") is not None and hasattr(model, "theta"):
            model.theta = ckpt["theta"]
        retention = ckpt.get("retention", 1.0)
        n_params = sum(q.numel() for q in model.parameters())
        f_size = os.path.getsize(ckpt_path) / (1024 * 1024)
        flops, macs = count_flops(model, X[:1])

        rec = {"model": name, "retention": retention, "params": n_params,
               "file_size_MB": round(f_size, 3),
               "flops": flops, "macs": macs}
        for bs in args.batch_sizes:
            totals = time_blocks(model, X, bs, args.repeats)
            n = X.shape[0]
            per_img = [t / n for t in totals]
            rec[f"batch{bs}_latency_ms_per_image"] = round(float(np.mean(per_img)) * 1e3, 4)
            rec[f"batch{bs}_latency_std_ms"] = round(float(np.std(per_img)) * 1e3, 4)
            rec[f"batch{bs}_fps"] = round(float(n / np.mean(totals)), 1)
            print(f"[bench] {name:18s} bs={bs:2d}: "
                  f"{rec[f'batch{bs}_latency_ms_per_image']:.4f} ms/img, "
                  f"{rec[f'batch{bs}_fps']:.1f} FPS, FLOPs={flops/1e6:.1f}M")

        e2e, n_e2e = time_end_to_end(model, args.data_root, device)
        rec["end_to_end_ms_per_image"] = round(e2e * 1e3, 3)
        rec["end_to_end_n_images"] = n_e2e
        rows.append(rec)

    # reduction / speedup vs baseline
    base = next((r for r in rows if r["model"] == "baseline"), None)
    if base:
        for r in rows:
            for bs in args.batch_sizes:
                key = f"batch{bs}_latency_ms_per_image"
                r[f"batch{bs}_latency_reduction_pct"] = round(
                    (base[key] - r[key]) / base[key] * 100, 2)
                r[f"batch{bs}_speedup_x"] = round(base[key] / r[key], 3)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    save = {"gpu_info": info, "test_images": int(X.shape[0]),
            "resolution": "224x224", "repeats": args.repeats,
            "batch_sizes": args.batch_sizes,
            "timing_scope": "model-only forward passes (inference_mode, "
                            "preprocessing excluded); end-to-end separate",
            "results": rows}
    prefix = args.out_prefix
    with open(os.path.join(RESULTS_DIR, f"{prefix}gpu_benchmark.json"), "w") as f:
        json.dump(save, f, indent=2)
    with open(os.path.join(RESULTS_DIR, f"{prefix}latency.csv"), "w",
              newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    # latency comparison plot
    if rows:
        plot_dir = os.path.join(PLOTS_DIR, f"{prefix}latency_comparison"
                                if prefix else "latency_comparison")
        os.makedirs(plot_dir, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        names = [r["model"] for r in rows]
        for ax, bs in zip(axes, args.batch_sizes):
            key = f"batch{bs}_latency_ms_per_image"
            vals = [r[key] for r in rows]
            colors = ["#d62728" if n == "baseline" else "#1f77b4" for n in names]
            ax.bar(range(len(names)), vals, color=colors)
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel("ms / image")
            ax.set_title(f"Model-only GPU latency, batch={bs} (RTX 5090)")
            for i, v in enumerate(vals):
                ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(plot_dir, "latency_comparison.png"), dpi=150)
        plt.close(fig)
    print(f"\nSaved results/{prefix}gpu_benchmark.json, "
          f"results/{prefix}latency.csv + plot.")


if __name__ == "__main__":
    main()
