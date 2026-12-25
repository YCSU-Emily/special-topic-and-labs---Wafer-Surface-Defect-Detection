#!/usr/bin/env python
"""p3_e4_combined.py — E4: pruning + quantization combination.

Pre-registered selection (NO test-based choice): from E3 post-FT valid
results, pick the config with the highest post-FT valid accuracy among
those within the acceptance band (>= FP32_valid - 0.5pp); tie-break by
higher compression (lower param fraction). If none is within the band,
pick the least-degraded and FLAG the combination as degraded.

Combos (only if E3 produced usable pruned models):
  E4a: pruned(best) + FP16 cast      -> GPU
  E4b: pruned(best) + dynamic INT8   -> CPU (Linear-only)
  E4c: pruned(best) + FX static full -> CPU
Each combo compared against E0, E1, E2, E3-best individually
(individual vs combined effect analysis). Test never touched."""
import json
import os
import subprocess
import sys
import warnings

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
import p3_e3_pruning as E3                             # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_e4_combined.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


BASE_VALID_ACC = 0.9886          # E0 measured valid accuracy (frozen ref)
BAND = 0.005                     # pre-registered acceptance: -0.5pp


def select_best_pruned(e3):
    cfgs = e3["configs"]
    passing = {k: v for k, v in cfgs.items()
               if v["valid_post_ft"]["accuracy"] >= BASE_VALID_ACC - BAND}
    pool = passing if passing else cfgs
    best = max(pool.items(),
               key=lambda kv: (kv[1]["valid_post_ft"]["accuracy"],
                               -kv[1]["param_fraction"]))
    return best[0], best[1], bool(passing)


def rebuild_pruned(meta):
    dims = dict(meta["dims"])
    kw = {}
    for key in ["c1", "c2", "c3", "dim_feedforward", "nhead"]:
        if key in dims:
            kw[key] = dims[key]
    pm = E3.PrunedHybridMS(num_classes=9, d_model=128, nhead=kw.get(
        "nhead", 4), num_encoder_layers=3,
        dim_feedforward=kw.get("dim_feedforward", 256), grid=14,
        dropout=0.1, use_se=False,
        c1=kw.get("c1", 32), c2=kw.get("c2", 64), c3=kw.get("c3", 96))
    return pm


def eval_cpu(name, model, ref, extra=None):
    logits, preds, ys, c2i = L.classify_logits(model, "valid", "cpu",
                                               script="p3_e4_combined")
    m = L.classification_metrics(logits, preds, ys, c2i,
                                 ref_preds=ref["preds"],
                                 ref_logits=ref["logits"])
    m["nan_inf_logits"] = int((~torch.isfinite(logits)).sum())
    if extra:
        m.update(extra)
    torch.save({"logits": logits, "preds": preds},
               os.path.join(L.DIRS["res_comp"], f"{name}_valid_logits.pt"))
    L.json_dump(m, os.path.join(L.DIRS["res_cls"], f"{name}_valid.json"))
    log(f"  {name}: acc={m['accuracy']} f1={m['macro_f1']} "
        f"agree={m.get('prediction_agreement_with_ref')} "
        f"max|d|={m.get('logit_max_abs_diff_vs_ref')}")
    return m


def main():
    L.ensure_dirs()
    head = subprocess.run(["git", "-C", L.ROOT, "rev-parse", "--short",
                           "HEAD"], capture_output=True, text=True).stdout
    e3_path = os.path.join(L.DIRS["res_comp"], "p3_e3_pruning.json")
    e3 = json.load(open(e3_path))
    ref = torch.load(os.path.join(L.DIRS["res_comp"], "e0_valid_logits.pt"),
                     weights_only=False)
    base = L.CKPT_ORIG["cls_model"]

    best_name, best, within_band = select_best_pruned(e3)
    log(f"selection: best={best_name} post-FT valid acc="
        f"{best['valid_post_ft']['accuracy']} params="
        f"{best['params']:,} within_band={within_band}")
    out = {"experiment": "E4_combined", "git_head": head.strip(),
           "selection_rule": "highest post-FT valid acc within "
                             "FP32-0.5pp band; tie-break: lower param "
                             "fraction (pre-registered, no test input)",
           "selected": best_name, "within_acceptance_band": within_band,
           "selected_post_ft_valid_acc": best["valid_post_ft"]["accuracy"],
           "combos": {}}

    # load the selected pruned FT model
    ft_ckpt = best["checkpoint_ft"]["path"]
    sd = torch.load(os.path.join(L.ROOT, ft_ckpt), map_location="cpu",
                    weights_only=False)["state_dict"]
    pm = rebuild_pruned(best["meta"])
    pm.load_state_dict(sd, strict=True)
    pm.eval()

    # ---- E4a: pruned + FP16 cast (GPU) ----
    import copy
    log("=== E4a pruned + FP16 cast ===")
    fp16 = copy.deepcopy(pm).to(torch.float16)   # do NOT mutate pm (E4b/c
                                                 # need the fp32 weights)
    ck_path = os.path.join(L.DIRS["ckpt_combined"],
                           f"ms_pruned_{best_name}_fp16.pth")
    saved = L.save_variant(fp16, ck_path, base, f"e4a_{best_name}_fp16",
                          extra_meta={"combo": "pruned+fp16",
                                      "pruned_config": best_name})
    gmodel = rebuild_pruned(best["meta"])
    gsd = torch.load(ck_path, map_location=L.GPU, weights_only=False)
    gmodel.load_state_dict({k: v.to(L.GPU) for k, v
                            in gsd["state_dict"].items()})
    gmodel = gmodel.to(torch.float16)
    gmodel.eval()
    logits, preds, ys, c2i = L.classify_logits(gmodel, "valid", L.GPU,
                                               script="p3_e4_combined",
                                               in_dtype=torch.float16,
                                               cast_inputs=True)
    m = L.classification_metrics(logits, preds, ys, c2i,
                                 ref_preds=ref["preds"],
                                 ref_logits=ref["logits"])
    m["checkpoint"] = saved
    m["nan_inf_logits"] = int((~torch.isfinite(logits)).sum())
    torch.save({"logits": logits, "preds": preds},
               os.path.join(L.DIRS["res_comp"],
                           "e4a_pruned_conv_10pct_fp16_valid_logits.pt"))
    out["combos"]["e4a_pruned_fp16"] = m
    log(f"  acc={m['accuracy']} f1={m['macro_f1']} "
        f"agree={m['prediction_agreement_with_ref']} "
        f"ckpt={saved['size_bytes']}B")

    # ---- E4b: pruned + dynamic INT8 (CPU) ----
    log("=== E4b pruned + dynamic INT8 ===")
    dq = L.make_dynamic_int8(pm)
    acc_dq = L.variant_accounting(dq)
    ck_path = os.path.join(L.DIRS["ckpt_combined"],
                           f"ms_pruned_{best_name}_dynint8.pth")
    torch.save({"state_dict": dq.state_dict(),
                "meta": {"base_ckpt_sha256": L.sha256_file(base),
                         "variant": f"e4b_{best_name}_dynint8",
                         "recipe": "quantize_dynamic({nn.Linear}, qint8)",
                         "pruned_config": best_name, "seed": L.SEED}},
               ck_path)
    out["combos"]["e4b_pruned_dynint8"] = eval_cpu(
        f"e4b_pruned_{best_name}_dynint8", dq, ref,
        extra={"quantized_modules": len(acc_dq["quantized_modules"]),
               "checkpoint_size_bytes": os.path.getsize(ck_path),
               "checkpoint_sha256": L.sha256_file(ck_path),
               "method": "pruned + dynamic INT8 (Linear-only, CPU)"})

    # ---- E4c: pruned + FX static full (CPU) ----
    log("=== E4c pruned + FX static full ===")
    try:
        calib = L.calib_loader_from_manifest(L.CLASSES, bs=64,
                                             num_workers=0)
        fx = L.make_static_int8_fx(pm, calib, mode="full")
        ck_path = os.path.join(L.DIRS["ckpt_combined"],
                               f"ms_pruned_{best_name}_fxstatic.pth")
        torch.save({"state_dict": fx.state_dict(),
                    "meta": {"base_ckpt_sha256": L.sha256_file(base),
                             "variant": f"e4c_{best_name}_fxstatic",
                             "recipe": "prepare_fx/convert_fx x86, full",
                             "pruned_config": best_name, "seed": L.SEED}},
                   ck_path)
        out["combos"]["e4c_pruned_fx_static"] = eval_cpu(
            f"e4c_pruned_{best_name}_fxstatic", fx, ref,
            extra={"qdq": L.fx_qdq_node_count(fx),
                   "checkpoint_size_bytes": os.path.getsize(ck_path),
                   "checkpoint_sha256": L.sha256_file(ck_path),
                   "method": "pruned + FX static full INT8 (CPU)"})
    except Exception as e:
        log(f"  E4c FAILED: {type(e).__name__}: {e}")
        out["combos"]["e4c_pruned_fx_static"] = {
            "status": "FAILED", "error": f"{type(e).__name__}: {e}"}

    # ---- individual vs combined analysis ----
    e2 = json.load(open(os.path.join(L.DIRS["res_cls"],
                                     "e2_quantization.json")))
    analysis = {
        "e0_fp32_valid_acc": BASE_VALID_ACC,
        "e3_best_post_ft_valid_acc": best["valid_post_ft"]["accuracy"],
        "e2a_dynamic_valid_acc": e2["variants"]["e2a_dynamic_int8"]
                                  ["accuracy"],
        "e2b_fx_full_valid_acc": e2["variants"]["e2b_static_int8_fx_full"]
                                 ["accuracy"],
        "e4a_pruned_fp16_valid_acc": out["combos"]["e4a_pruned_fp16"]
                                     ["accuracy"],
        "note": "individual effects (E1/E2/E3) vs combined (E4); no "
                "test-based selection was performed"}
    out["individual_vs_combined"] = analysis
    L.json_dump(out, os.path.join(L.DIRS["res_cls"], "e4_combined.json"))
    log("E4 COMPLETE")
    _logf.close()


if __name__ == "__main__":
    main()