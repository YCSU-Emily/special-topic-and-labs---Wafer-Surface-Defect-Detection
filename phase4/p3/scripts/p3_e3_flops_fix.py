#!/usr/bin/env python
"""p3_e3_flops_fix.py — documented measurement correction for E3.

ERROR FOUND (post-hoc audit of E3 outputs): E3's per-config FLOPs were
measured with the pruned model in TRAIN mode (pm.eval() was called after
the FLOPs block). Train-mode FlopCounterMode counts +4.6% more FLOPs for
this architecture (MHA training path). E0/P1/latency protocols all use
EVAL mode. This script re-measures FLOPs in EVAL mode (rebuilt from the
saved pre-FT checkpoints — weights identical) and patches
p3_e3_pruning.json with a correction note. Param counts, accuracy,
agreement and checkpoints are UNAFFECTED."""
import json
import os
import sys
import warnings

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402
import p3_e3_pruning as E3                             # noqa: E402
from torch.utils.flop_counter import FlopCounterMode   # noqa: E402

FP32_FLOPS_EVAL = 1301350656      # E0, eval mode (authoritative ref)


def main():
    path = os.path.join(L.DIRS["res_comp"], "p3_e3_pruning.json")
    d = json.load(open(path))
    x = torch.randn(1, 3, 224, 224)
    corrections = {}
    for name, v in d["configs"].items():
        dims = dict(v["meta"]["dims"])
        pm = E3.PrunedHybridMS(
            num_classes=9, d_model=128, nhead=dims.get("nhead", 4),
            num_encoder_layers=3,
            dim_feedforward=dims.get("dim_feedforward", 256), grid=14,
            dropout=0.1, use_se=False,
            c1=dims.get("c1", 32), c2=dims.get("c2", 64),
            c3=dims.get("c3", 96))
        sd = torch.load(os.path.join(L.ROOT, v["checkpoint_pre_ft"]["path"]),
                        map_location="cpu", weights_only=False)["state_dict"]
        pm.load_state_dict(sd, strict=True)
        pm.eval()
        with torch.no_grad(), FlopCounterMode(display=False) as fcm:
            pm(x)
        new_flops = fcm.get_total_flops()
        old = v["flops_bs1"]
        v["flops_bs1"] = new_flops
        v["flops_vs_fp32"] = round(new_flops / FP32_FLOPS_EVAL, 4)
        corrections[name] = {"old_train_mode": old,
                             "new_eval_mode": new_flops,
                             "old_pct": round(old / FP32_FLOPS_EVAL, 4),
                             "new_pct": v["flops_vs_fp32"]}
        L.log(f"{name}: FLOPs {old:,} (train-mode, WRONG) -> "
              f"{new_flops:,} (eval mode) = "
              f"{100 * v['flops_vs_fp32']:.1f}% of FP32")
    d["flops_correction_note"] = {
        "issue": "E3 FLOPs originally measured in TRAIN mode (+4.6% "
                 "counting overhead for this architecture's MHA training "
                 "path); inconsistent with E0/P1/latency eval-mode "
                 "protocol",
        "fix": "re-measured in EVAL mode from saved pre-FT checkpoints "
               "(identical weights); params/accuracy/checkpoints "
               "unaffected",
        "corrections": corrections}
    L.json_dump(d, path)
    L.log("E3 FLOPs correction applied")


if __name__ == "__main__":
    main()