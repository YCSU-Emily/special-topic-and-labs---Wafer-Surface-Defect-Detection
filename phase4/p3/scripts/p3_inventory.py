#!/usr/bin/env python
"""p3_inventory.py — Stage 1: repository / checkpoint / environment
validation + calibration manifest. READ-ONLY w.r.t. everything except
phase4/p3/. Writes: results/compression/p3_inventory.json,
calibration/calibration_manifest.json, logs/p3_inventory.log."""
import json
import os
import subprocess
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                    # noqa: E402

L.ensure_dirs()
LOG = os.path.join(L.DIRS["logs"], "p3_inventory.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


def git(*args):
    return subprocess.run(["git", "-C", L.ROOT] + list(args),
                          capture_output=True, text=True).stdout.strip()


def main():
    L.ensure_dirs()
    inv = {"stage": "1_inventory", "seed": L.SEED}

    # ---- 1. git state ----
    inv["git"] = {
        "head": git("rev-parse", "HEAD"),
        "head_short": git("rev-parse", "--short", "HEAD"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "status_tracked": git("status", "--short").splitlines(),
    }
    log(f"git HEAD={inv['git']['head_short']} branch={inv['git']['branch']}")
    tracked_mods = [s for s in inv["git"]["status_tracked"]
                    if not s.startswith("??")]
    log(f"tracked modifications: {len(tracked_mods)} (must be 0)")
    inv["git"]["tracked_modifications"] = tracked_mods
    assert not tracked_mods, "tracked files modified before P3 start!"

    # ---- 2. environment ----
    inv["environment"] = {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available()
               else None,
        "gpu_capability": list(torch.cuda.get_device_capability(0))
        if torch.cuda.is_available() else None,
        "driver": subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version",
             "--format=csv,noheader"], capture_output=True,
            text=True).stdout.strip(),
        "cpu_count": os.cpu_count(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }
    log(f"env: torch {inv['environment']['torch']} cuda "
        f"{inv['environment']['cuda']} gpu {inv['environment']['gpu']} "
        f"cap {inv['environment']['gpu_capability']}")

    # ---- 3. baseline sha256: original checkpoints + frozen artifacts ----
    baseline = {}
    ckpts = [L.CKPT_ORIG["cls_model"], L.CKPT_ORIG["cls_alt"]]
    ckpts += [L.LOCO_CKPT[f] for f in L.FOLDS]
    artifacts = []
    for f in sorted(os.listdir(os.path.join(L.ROOT, "phase4", "results"))):
        if f.startswith(("p1_", "p2_")) and (f.endswith(".json")
                                              or f.endswith(".npz")
                                              or f.endswith(".csv")):
            artifacts.append(os.path.join(L.ROOT, "phase4", "results", f))
    for f in ["openset_loco_v3.json", "phase3_final_summary.json",
              "inference_opt_results.json"]:
        p = os.path.join(L.ROOT, "phase3", "results", f)
        if os.path.exists(p):
            artifacts.append(p)
    for p in ckpts + artifacts:
        baseline[os.path.relpath(p, L.ROOT)] = L.sha256_file(p)
    inv["baseline_sha256"] = baseline
    inv["n_baseline_files"] = len(baseline)
    log(f"baseline sha256 recorded: {len(baseline)} files "
        f"({len(ckpts)} checkpoints + {len(artifacts)} artifacts)")

    # ---- 4. data validation ----
    from torchvision import datasets
    data_info = {}
    for split in ["train", "valid", "test"]:
        ds = datasets.ImageFolder(os.path.join(L.DATA, split))
        counts = {}
        for _, t in ds.samples:
            counts[ds.classes[t]] = counts.get(ds.classes[t], 0) + 1
        data_info[split] = {"n": len(ds.samples),
                            "classes": ds.classes,
                            "per_class": counts,
                            "balanced": len(set(counts.values())) == 1}
        log(f"data {split}: n={len(ds.samples)} classes={len(ds.classes)} "
            f"balanced={data_info[split]['balanced']}")
    inv["data"] = data_info
    assert data_info["train"]["n"] == 5607
    assert data_info["valid"]["n"] == 702 and data_info["test"]["n"] == 702

    # ---- 5. P1/P2 artifact readability ----
    readable = []
    for p in artifacts:
        try:
            if p.endswith(".json"):
                json.load(open(p))
            elif p.endswith(".npz"):
                np.load(p)
            readable.append(os.path.basename(p))
        except Exception as e:                      # pragma: no cover
            log(f"ARTIFACT UNREADABLE {p}: {e}")
    inv["artifacts_readable"] = {"n": len(readable),
                                  "failed": len(artifacts) - len(readable)}
    log(f"P1/P2 artifacts readable: {len(readable)}/{len(artifacts)}")
    assert len(readable) == len(artifacts)

    # ---- 6. calibration manifest (TRAIN only, class-balanced, seed 42) ----
    rng = np.random.RandomState(L.SEED)
    per_class = {}
    train_ds = datasets.ImageFolder(os.path.join(L.DATA, "train"))
    for cls in sorted(train_ds.classes):
        idxs = [i for i, (_, t) in enumerate(train_ds.samples)
                if train_ds.classes[t] == cls]
        sel = sorted(rng.choice(idxs, size=114, replace=False).tolist())
        files = []
        for i in sorted(sel):
            p = train_ds.samples[i][0]
            files.append({"path": os.path.relpath(p, L.ROOT),
                          "sha256": L.sha256_file(p)})
        per_class[cls] = {"n": len(files), "files": files}
    manifest = {"split": "train", "seed": L.SEED, "n_per_class": 114,
                "n_total": sum(v["n"] for v in per_class.values()),
                "selection": "numpy RandomState(42).choice, sorted indices",
                "per_class": per_class}
    mp = L.json_dump(manifest, os.path.join(L.DIRS["calib"],
                                             "calibration_manifest.json"))
    meta = {"manifest_sha256": L.sha256_file(mp),
            "created": inv.get("created"),
            "rule": "TRAIN split only; valid/test never used for "
                    "calibration; fold variants use the 8 known classes "
                    "of that fold (subset of the same manifest)"}
    L.json_dump(meta, os.path.join(L.DIRS["calib"],
                                     "calibration_metadata.json"))
    inv["calibration_manifest_sha256"] = meta["manifest_sha256"]
    inv["calibration_n_total"] = manifest["n_total"]
    log(f"calibration manifest: {manifest['n_total']} train images "
        f"(9x114), sha256={meta['manifest_sha256'][:16]}")

    # ---- 7. design consistency check ----
    ck = L.load_ckpt(L.CKPT_ORIG["cls_model"])
    consistency = {
        "cls_model": {"model_type": ck["model_type"],
                     "num_classes": ck["num_classes"],
                     "use_se": (ck.get("model_kwargs") or {}).get("use_se"),
                     "params": L.state_param_count(ck["state_dict"]),
                     "file_bytes": os.path.getsize(L.CKPT_ORIG["cls_model"])},
        "loco_fold_example": None,
        "expected_from_design": {"cls_params": 646953,
                                 "loco_params": 651064,
                                 "cls_test_acc": 0.9858,
                                 "cls_macro_f1": 0.9857,
                                 "ood_maha_auroc": 0.8798},
    }
    ck2 = L.load_ckpt(L.LOCO_CKPT["Center"])
    consistency["loco_fold_example"] = {
        "model_type": ck2["model_type"], "num_classes": ck2["num_classes"],
        "use_se": (ck2.get("model_kwargs") or {}).get("use_se"),
        "held_out": ck2["held_out"],
        "params": L.state_param_count(ck2["state_dict"]),
    }
    ok = (consistency["cls_model"]["params"] == 646953
          and consistency["cls_model"]["num_classes"] == 9
          and consistency["cls_model"]["use_se"] is False
          and consistency["loco_fold_example"]["params"] == 651064
          and consistency["loco_fold_example"]["use_se"] is True)
    consistency["matches_design"] = ok
    inv["design_consistency"] = consistency
    log(f"design consistency: cls_model params={consistency['cls_model']['params']} "
        f"use_se={consistency['cls_model']['use_se']}; loco params="
        f"{consistency['loco_fold_example']['params']} -> matches={ok}")
    assert ok

    # ---- 8. design-file frozen thresholds (pre-registration check) ----
    design = os.path.join(L.ROOT, "phase4", "reports",
                           "p3_compression_design_zh_TW.md")
    txt = open(design).read()
    thresholds = {
        "cls_degradation_pp_max": 0.5,
        "ood_auroc_min": 0.8698,
        "ood_tpr_fpr5_min": 0.5754,
        "latency_degradation_max_pct": 5,
        "found_in_design": all(s in txt for s in
                               ["0.8698", "0.5754", "− 0.005", "5%"]),
    }
    inv["pre_registered_thresholds"] = thresholds
    log(f"pre-registered thresholds present in design doc: "
        f"{thresholds['found_in_design']}")

    L.json_dump(inv, os.path.join(L.DIRS["res_comp"], "p3_inventory.json"))
    log("Stage 1 COMPLETE")
    _logf.close()
    return inv


if __name__ == "__main__":
    main()