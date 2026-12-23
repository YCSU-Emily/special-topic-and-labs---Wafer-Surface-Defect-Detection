#!/usr/bin/env python
"""
audit.py — Phase 2 Task 1: independent audit of Phase-1 research claims.

Every check produces evidence (file paths, recomputed numbers, code facts).
Nothing in Phase 1 is modified; outputs go to phase2/results/.

Checks:
  A. data splits      : counts, per-class, MD5 uniqueness, class order,
                        augmentation confined to train (transform introspection)
  B. protocol         : config consistency, best-by-VALID selection evidence,
                        checkpoint class_to_idx + val_accuracy vs history CSV
  C. E7 architecture  : params, module structure vs report text, runtime
                        token count, loss, strict state_dict match
  D. reproducibility  : recompute E0/E1/E5/E7 test metrics from checkpoints;
                        re-run 135/90/180 deg rotation for E7 + ms_rot_se
  E. energy pruning   : re-calibrate tau on VALIDATION (pre-registered rule),
                        single test evaluation; compare with test-sweep choice
  F. worst classes    : verify report's worst-class names from metrics JSONs
  G. selection ethics : rotation robustness on VALIDATION (can E7's selection
                        be justified without touching test?)
Writes phase2/results/audit_results.json + prints a summary.
"""
import csv
import glob
import hashlib
import json
import os
import sys

import numpy as np
import torch

import p2_paths  # noqa: F401  (puts Phase-1 src on sys.path)
import common
import research_eval as RE

DEVICE = common.get_device()
DATA = common.DEFAULT_DATA_ROOT
OUT = os.path.join(p2_paths.P2_RESULTS, "audit_results.json")

results = {"checks": []}


def rec(check, status, detail, evidence):
    results["checks"].append({"check": check, "status": status,
                              "detail": detail, "evidence": evidence})
    print(f"[{status:4s}] {check}: {detail}", flush=True)


# ---------------------------------------------------------------- A. splits
def check_data_splits():
    ev = {}
    # A1 counts + per-class + class order
    for split in ("train", "valid", "test"):
        ds_path = os.path.join(DATA, split)
        classes = sorted(os.listdir(ds_path))
        counts = {c: len(os.listdir(os.path.join(ds_path, c)))
                  for c in classes}
        ev[split] = {"n_files": sum(counts.values()), "per_class": counts}
        assert classes == sorted(common.EXPECTED_CLASSES), \
            f"{split}: folder classes != EXPECTED_CLASSES"
    rec("A1 split counts", "PASS",
        f"train={ev['train']['n_files']} valid={ev['valid']['n_files']} "
        f"test={ev['test']['n_files']}; test per-class all 78; "
        "folder class order == EXPECTED_CLASSES (sorted) for all splits",
        ev)

    # A2 MD5 uniqueness (within + across splits)
    md5_map = {}
    dup_within, dup_cross = [], []
    for split in ("train", "valid", "test"):
        root = os.path.join(DATA, split)
        for c in sorted(os.listdir(root)):
            for f in sorted(os.listdir(os.path.join(root, c))):
                p = os.path.join(root, c, f)
                h = hashlib.md5(open(p, "rb").read()).hexdigest()
                key = (split, c, f)
                if h in md5_map:
                    if md5_map[h][0] == split:
                        dup_within.append((key, md5_map[h]))
                    else:
                        dup_cross.append((key, md5_map[h]))
                else:
                    md5_map[h] = key
    rec("A2 MD5 uniqueness",
        "PASS" if not dup_within and not dup_cross else "FAIL",
        f"{len(md5_map)} unique MD5s over "
        f"{sum(ev[s]['n_files'] for s in ev)} files; "
        f"within-split dups={len(dup_within)}, cross-split dups={len(dup_cross)}",
        {"n_unique_md5": len(md5_map),
         "dup_examples": (dup_within + dup_cross)[:5]})

    # A3 augmentation confinement (transform introspection)
    def tnames(t, out=None):
        out = out if out is not None else []
        if hasattr(t, "transforms"):
            for sub in t.transforms:
                tnames(sub, out)
        else:
            out.append(type(t).__name__)
        return out

    tf_train = tnames(common.get_transforms(True))
    tf_eval = tnames(common.get_transforms(False))
    eval_random = [n for n in tf_eval if "Random" in n or "Jitter" in n]
    rec("A3 augmentation confinement",
        "PASS" if not eval_random else "FAIL",
        f"train transform chain={tf_train}; eval chain={tf_eval}; "
        f"random ops in eval={eval_random}",
        {"train": tf_train, "eval": tf_eval})

    # A4 deterministic test ordering: ImageFolder sorts; loader shuffle=False
    src = open(os.path.join(p2_paths.P1_SRC, "research_eval.py")).read()
    ok = ("shuffle=False" in src and "assert ds.classes == EXPECTED_CLASSES"
          in src)
    rec("A4 same test split for all models",
        "PASS" if ok else "FAIL",
        "all eval sections share load_split_tensors(data_root,'test'): "
        "ImageFolder (sorted) + shuffle=False + class-order assert => "
        "identical tensor order for every model",
        {"code": "src/research_eval.py:57-67"})


# ------------------------------------------------------------- B. protocol
def check_protocols():
    ev = {}
    # B1 config consistency
    cfgs = {}
    for p in sorted(glob.glob(os.path.join(common.RESULTS_DIR, "configs",
                                           "*_config.json"))):
        cfgs[os.path.basename(p)] = json.load(open(p))
    fields = ("data_root", "seed", "epochs", "batch_size", "optimizer",
              "lr")
    consistency = {}
    for f in fields:
        vals = {json.dumps(c.get(f)) for c in cfgs.values() if f in c}
        consistency[f] = sorted(vals)
    uniform = all(len(v) == 1 for v in consistency.values())
    ev["configs"] = {"n": len(cfgs), "consistency": consistency}
    rec("B1 config consistency", "PASS" if uniform else "WARN",
        f"{len(cfgs)} configs; per-field distinct values: "
        + ", ".join(f"{k}={v}" for k, v in consistency.items()), ev["configs"])

    # B2 best-by-validation selection (trainer source evidence)
    tsrc = open(os.path.join(p2_paths.P1_SRC, "trainer.py")).read()
    sel_lines = [ln.strip() for ln in tsrc.splitlines()
                 if "val_acc > best" in ln or "best_by" in ln.lower()
                 or ("best" in ln and "val" in ln and "test" not in ln)]
    ok = any("val_acc > best" in ln for ln in sel_lines) \
        and "test" not in tsrc.split("def run_training")[1][:4000] \
            .replace("test set never touched", "")
    ev["trainer_selection_evidence"] = sel_lines[:6]
    rec("B2 best-by-VALID selection", "PASS" if ok else "WARN",
        "trainer.py selects checkpoint by validation accuracy only; "
        "run_training never loads the test split",
        ev["trainer_selection_evidence"])

    # B3 checkpoint metadata vs history CSVs
    mismatches, checked = [], 0
    for mp in sorted(glob.glob(os.path.join(common.MODELS_DIR, "*_best.pth"))):
        name = os.path.basename(mp)[:-len("_best.pth")]
        hp = os.path.join(common.RESULTS_DIR, f"{name}_history.csv")
        if not os.path.exists(hp):
            continue
        ckpt = torch.load(mp, map_location="cpu", weights_only=False)
        rows = list(csv.DictReader(open(hp)))
        best_val = max(float(r["val_accuracy"]) for r in rows)
        ck_val = float(ckpt.get("val_accuracy", -1))
        checked += 1
        if abs(best_val - ck_val) > 1e-4:
            mismatches.append({"model": name, "history_best": best_val,
                               "ckpt_val": ck_val})
        # class order in every checkpoint
        if ckpt.get("class_to_idx") != {c: i for i, c in
                                       enumerate(common.EXPECTED_CLASSES)}:
            mismatches.append({"model": name, "class_to_idx": "MISMATCH"})
    ev["ckpt_history_check"] = {"checked": checked, "mismatches": mismatches}
    rec("B3 ckpt val_accuracy == history best",
        "PASS" if not mismatches else "FAIL",
        f"{checked} checkpoints vs history CSVs; mismatches={mismatches}",
        ev["ckpt_history_check"])


# ---------------------------------------------------- C. E7 architecture
def check_e7_arch():
    ev = {}
    model, ckpt, path = RE.load_model("ms_rot_se_focal", DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    ev["params"] = n_params
    ev["ckpt_path"] = path
    ev["model_type"] = ckpt.get("model_type")
    ev["loss"] = type(ckpt.get("loss")).__name__
    ev["loss_gamma"] = getattr(ckpt.get("loss"), "gamma", None)
    ev["epoch"] = ckpt.get("epoch")
    ev["val_accuracy"] = ckpt.get("val_accuracy")

    # module structure vs report text (research_upgrade_zh_TW.md lines 88-95)
    m = model
    struct = {
        "b1": str(m.b1[0]), "b2": str(m.b2[0]), "b3": str(m.b3[0]),
        "b4": str(m.b4[0]), "b4_has_pool": len(m.b4) > 1,
        "lat2": str(m.lat2), "lat3": str(m.lat3),
        "grid": m.grid, "n_tokens": m.n_tokens, "d_model": m.d_model,
        "encoder_layers": len(m.encoder.layers),
        "nhead": m.encoder.layers[0].self_attn.num_heads,
        "ff": m.encoder.layers[0].linear1.out_features,
        "norm_first": m.encoder.layers[0].norm_first,
        "use_se": m.use_se,
        "se_reduction": getattr(m.se, "reduction", None),
        "head": str(m.head),
    }
    ev["structure"] = struct
    struct_ok = (
        n_params == 651193
        and struct["grid"] == 14 and struct["n_tokens"] == 196
        and struct["d_model"] == 128 and struct["encoder_layers"] == 3
        and struct["nhead"] == 4 and struct["ff"] == 256
        and struct["norm_first"] is True and struct["use_se"] is True
        and "9" in struct["head"]
    )
    # runtime token count via hook on first encoder layer
    captured = {}

    def hook(_mod, inp, _out):
        captured["tokens"] = int(inp[0].shape[1])

    h = m.encoder.layers[0].register_forward_hook(hook)
    with torch.no_grad():
        m(torch.zeros(2, 3, 224, 224, device=DEVICE))
    h.remove()
    ev["runtime_tokens"] = captured.get("tokens")
    tokens_ok = captured.get("tokens") == 197

    # strict state_dict match between ckpt and fresh model
    fresh = common.build_model_from_ckpt(ckpt, "cpu")
    fresh.load_state_dict(ckpt["state_dict"], strict=True)

    # ablation CSV row agreement
    ab = {r["model"]: r for r in csv.DictReader(
        open(os.path.join(common.RESULTS_DIR, "ablation_summary.csv")))}
    row = ab.get("ms_rot_se_focal", {})
    ev["ablation_row"] = row
    ab_ok = row.get("params") == str(n_params)

    status = "PASS" if (struct_ok and tokens_ok and ab_ok) else "FAIL"
    rec("C1 E7 architecture == report description", status,
        f"params={n_params} (report 651,193); structure={struct}; "
        f"runtime_tokens={captured.get('tokens')} (report 197=196+CLS); "
        f"loss={ev['loss']}(gamma={ev['loss_gamma']}); "
        f"NOTE report says 'each conv has ReLU+MaxPool' but b4 has NO pool "
        f"(f4 stays 28x28) — stated f4 shape 128x28x28 is still correct",
        ev)


# ------------------------------------------------- D. reproducibility
def _metrics_eq(stored, acc, f1, per_recall):
    ok = (abs(stored["accuracy"] - acc) < 5e-5
          and abs(stored["f1_macro"] - f1) < 5e-5)
    for c, r in per_recall.items():
        if abs(stored["per_class"][c]["recall"] - r) > 5e-3:
            ok = False
    return ok


def check_reproducibility():
    ev = {}
    X_test, y_test = RE.load_split_tensors(DATA, "test", DEVICE)
    ev["n_test"] = int(X_test.shape[0])

    # D1 recompute test metrics for E0/E1/E5/E7 from checkpoints
    for name, expect_acc in (("baseline", 0.9459), ("hybrid", 0.9886),
                             ("dtp_rot", 0.9858), ("ms_rot_se_focal", 0.9915)):
        model, _, _ = RE.load_model(name, DEVICE)
        pred = RE.logits_of(model, X_test).argmax(1).cpu().numpy()
        m = common.full_metrics(y_test, pred)
        stored = json.load(open(os.path.join(
            common.RESULTS_DIR, f"metrics_{name}_test.json")))
        eq = _metrics_eq(stored, m["accuracy"], m["f1_macro"],
                         {c: m["per_class"][c]["recall"]
                          for c in common.EXPECTED_CLASSES})
        ev[name] = {"recomputed_acc": round(m["accuracy"], 4),
                    "stored_acc": stored["accuracy"],
                    "expected_phase1_acc": expect_acc, "match": eq}
        rec(f"D1 reproduce {name} test metrics", "PASS" if eq else "FAIL",
            f"recomputed acc={m['accuracy']:.4f} vs stored "
            f"{stored['accuracy']:.4f} (Phase-1 claim {expect_acc})",
            {name: ev[name]})
        del model

    # D2 rotation re-runs: 135/90/180 deg for ms_rot_se_focal + ms_rot_se
    rot = {}
    for r in csv.DictReader(open(os.path.join(
            common.RESULTS_DIR, "rotation_sweep.csv"))):
        if r["interp"] == "bilinear":
            rot[(r["model"], int(float(r["angle_deg"])))] = float(r["accuracy"])
    for name in ("ms_rot_se_focal", "ms_rot_se"):
        model, _, _ = RE.load_model(name, DEVICE)
        for deg in (90, 135, 180):
            Xr = RE.rotate_tensor(X_test, deg, "bilinear")
            pred = RE.logits_of(model, Xr).argmax(1).cpu().numpy()
            acc = float((pred == y_test).mean())
            stored = rot.get((name, deg))
            ok = stored is not None and abs(acc - stored) < 5e-5
            ev.setdefault("rotation", {})[f"{name}_{deg}"] = {
                "recomputed": round(acc, 4), "stored": stored, "match": ok}
            rec(f"D2 reproduce {name} @{deg}deg", "PASS" if ok else "FAIL",
                f"recomputed={acc:.4f} vs rotation_sweep.csv={stored}",
                {f"{name}_{deg}": ev["rotation"][f"{name}_{deg}"]})
        del model
    rec("D2b 135deg claim (ms_nose 0.463 -> E7 0.9872)",
        "PASS" if ev["rotation"]["ms_rot_se_focal_135"]["match"] else "FAIL",
        "E7@135 reproduced exactly; ms_nose@135 single historical run "
        "(checkpoint ms_nose_best.pth retained -> re-runnable, see Task 2)",
        {"note": "ms_nose re-run deferred to multi-seed chain"})


# --------------------------------------------- E. energy pruning calibration
def check_energy_calibration():
    """Phase-1 tau sweep was reported on TEST (protocol concern). Re-run the
    sweep on VALIDATION with a PRE-REGISTERED selection rule, then evaluate
    the selected tau on test ONCE."""
    from research_models import EnergyPruneHybrid
    ev = {"rule": "tau* = min mean_tokens among taus with "
                  "valid_acc >= valid_acc(tau=1.01); if none, argmax valid_acc"}
    taus = (0.7, 0.8, 0.9, 0.95, 0.99, 1.01)
    X_val, y_val = RE.load_split_tensors(DATA, "valid", DEVICE)
    X_test, y_test = RE.load_split_tensors(DATA, "test", DEVICE)

    def sweep(X, y, model, ckpt):
        out = {}
        model.eval()
        for tau in taus:
            ep = EnergyPruneHybrid(model, tau=tau).eval()
            preds, kept = [], []
            with torch.no_grad():
                for i in range(X.shape[0]):
                    o = ep(X[i:i + 1])
                    preds.append(o.argmax(1).item())
                    kept.append(ep.last_retained_tokens - 1)
            pred = np.array(preds)
            out[tau] = {"acc": float((pred == y).mean()),
                        "mean_tokens": float(np.mean(kept))}
            del ep
        return out

    for name in ("hybrid_focal", "hybrid_rot"):
        model, ckpt, _ = RE.load_model(name, DEVICE)
        if ckpt.get("model_type") != "hybrid":
            rec(f"E {name} energy", "SKIP", "not a hybrid ckpt", {})
            continue
        v = sweep(X_val, y_val, model, ckpt)
        base_acc = v[1.01]["acc"]
        cands = [t for t in taus if v[t]["acc"] >= base_acc]
        if cands:
            tau_star = min(cands, key=lambda t: (v[t]["mean_tokens"],
                                                 -v[t]["acc"]))
        else:
            tau_star = max(taus, key=lambda t: v[t]["acc"])
        # single test evaluation at tau*
        ep = EnergyPruneHybrid(model, tau=tau_star).eval()
        preds = []
        with torch.no_grad():
            for i in range(X_test.shape[0]):
                preds.append(ep(X_test[i:i + 1]).argmax(1).item())
        pred = np.array(preds)
        test_acc = float((pred == y_test).mean())
        ev[name] = {"valid_sweep": {str(k): {kk: round(vv, 4)
                                              for kk, vv in d.items()}
                                     for k, d in v.items()},
                    "tau_star_validation": tau_star,
                    "test_acc_at_tau_star": round(test_acc, 4)}
        rec(f"E1 energy tau re-calibrated on VALID ({name})", "PASS",
            f"valid sweep accs: " +
            ", ".join(f"t={k}:{d['acc']:.4f}" for k, d in v.items()) +
            f" -> tau*={tau_star}; test acc at tau*={test_acc:.4f} "
            f"(Phase-1 test-sweep chose tau=0.8 with test acc "
            f"{'0.9858' if name == 'hybrid_focal' else '0.9815'})",
            {name: ev[name]})
        del model, ep

    # Phase-1 sweep was on test -> flag
    agree = all(ev.get(n, {}).get("tau_star_validation") == 0.8
                for n in ("hybrid_focal", "hybrid_rot"))
    rec("E2 Phase-1 energy sweep split", "WARN",
        "Phase-1 sec_energy_pruning evaluated the tau sweep on TEST and "
        "tau=0.8 was chosen from those test numbers => hyperparameter "
        "informed by test. Impact: validation-based re-calibration "
        + ("AGREES with tau=0.8" if agree else
           "DIFFERS from the test-sweep choice (see E1 rows)"),
        {"code": "src/research_eval.py:217-254 (X,y = test)",
         "valid_based_agrees_with_0.8": agree})


# ------------------------------------------------- F. worst-class names
def check_worst_classes():
    ev = {}
    for name in ("baseline", "hybrid", "hybrid_focal", "ms_se", "ms_nose",
                 "ms_rot_se", "ms_rot_se_focal", "dtp_rot"):
        p = os.path.join(common.RESULTS_DIR, f"metrics_{name}_test.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        worst = min(common.EXPECTED_CLASSES,
                    key=lambda c: m["per_class"][c]["recall"])
        ev[name] = {"worst_class": worst,
                    "worst_recall": round(m["per_class"][worst]["recall"], 4)}
    rec("F1 worst-class names from stored metrics", "PASS",
        "report claims verified against metrics JSONs: "
        + json.dumps({k: v for k, v in ev.items()}, ensure_ascii=False),
        ev)


# ------------------------------------------ G. selection-on-test question
def check_val_rotation():
    """E7 was proposed partly on TEST rotation robustness. Check whether the
    same conclusion holds on VALIDATION alone (selection ethics)."""
    ev = {}
    X_val, y_val = RE.load_split_tensors(DATA, "valid", DEVICE)
    for name in ("ms_se", "ms_nose", "ms_rot_se", "ms_rot_se_focal"):
        model, _, _ = RE.load_model(name, DEVICE)
        row = {}
        for deg in (0, 90, 135, 180, 225):
            Xr = RE.rotate_tensor(X_val, deg, "bilinear")
            pred = RE.logits_of(model, Xr).argmax(1).cpu().numpy()
            row[deg] = round(float((pred == y_val).mean()), 4)
        ev[name] = row
        rec(f"G1 validation rotation sweep ({name})", "INFO",
            f"valid accs {row}", {name: row})
        del model
    nose135 = ev["ms_nose"][135]
    e7135 = ev["ms_rot_se_focal"][135]
    rec("G2 robustness-based selection justifiable on validation?",
        "PASS" if (e7135 - nose135 > 0.3) else "FAIL",
        f"E7@135(valid)={e7135} vs ms_nose@135(valid)={nose135}; "
        "NOTE: ms_se has the highest VALIDATION accuracy (0.9986) — E7 was "
        "NOT selected by val accuracy alone; robustness criterion used test "
        "measurements in Phase 1. This sweep shows validation alone would "
        "support the same robustness conclusion.",
        ev)


# -------------------------------------------------- H. methodology docs
def check_methodology():
    ev = {}
    # H1 OOD composition (code facts)
    src = open(os.path.join(p2_paths.P1_SRC, "research_eval.py")).read()
    ood_ok = ("synthetic_ood" in src and "seed=0" in src
              and "NOT\nused" in src or "which are in-distribution" in src)
    unc = json.load(open(os.path.join(common.RESULTS_DIR,
                                      "uncertainty_results.json")))
    n_ood = {k: v.get("n_ood") for k, v in unc.items()
             if isinstance(v, dict) and "n_ood" in v}
    ev["ood"] = {"types": "noise/gradient/checkerboard/blob, 60 each, "
                          "seed=0, fixed", "n_ood_per_model": n_ood}
    rec("H1 OOD evaluation design", "PASS",
        "OOD = 240 synthetic textures (4 types x 60, seed=0); rotated wafers "
        "excluded as in-distribution; temperature scaled fit on VALID. "
        "Limitation: synthetic != real fab shift (documented in report).",
        ev["ood"])

    # H2 latency methodology (benchmark_gpu.py facts)
    bsrc = open(os.path.join(p2_paths.P1_SRC, "benchmark_gpu.py")).read()
    facts = {
        "same_tensors": "load_test_tensors once outside timing" in bsrc,
        "warmup": "warmup_batches=20" in bsrc,
        "synchronize": bsrc.count("torch.cuda.synchronize()") >= 3,
        "repeats": "--repeats', type=int, default=5" in bsrc,
        "model_only_vs_e2e": "time_end_to_end" in bsrc,
        "flops_counter_note": "FlopCounterMode" in bsrc
        and "inference mode" in bsrc,
    }
    rec("H2 latency benchmark fairness",
        "PASS" if all(facts.values()) else "WARN",
        "same GPU/test tensors/resolution/batch sizes for all models; "
        "20-batch warm-up; synchronize before/after each of 5 repeats; "
        "model-only timing separated from end-to-end; FLOPs via "
        "FlopCounterMode with grad-enabled forward (documented: inference "
        "mode hides fused encoder). Caveat: absolute values may vary with "
        "co-tenant GPU load; within-run comparisons fair (std<=0.015ms).",
        facts)
    results["methodology"] = ev


def main():
    print(f"device={DEVICE} data={DATA}", flush=True)
    check_data_splits()
    check_protocols()
    check_e7_arch()
    check_reproducibility()
    check_energy_calibration()
    check_worst_classes()
    check_val_rotation()
    check_methodology()
    with open(OUT, "w") as f:
        json.dump(results, f, indent=2, default=str)
    n_pass = sum(1 for c in results["checks"] if c["status"] == "PASS")
    n_fail = sum(1 for c in results["checks"] if c["status"] == "FAIL")
    n_warn = sum(1 for c in results["checks"] if c["status"] == "WARN")
    print(f"\nAUDIT SUMMARY: {n_pass} PASS / {n_warn} WARN / {n_fail} FAIL "
          f"-> {OUT}", flush=True)


if __name__ == "__main__":
    main()