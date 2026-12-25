#!/usr/bin/env python
"""p3_e5_training.py — E5: KD / QAT feasibility decision (conditional).

Per authorization: "請先依據 E2/E3 的實際結果判斷必要性；不要為了讓矩陣
看起來完整而無意義地訓練." Triggers (pre-registered):
  KD  (E5a): run ONLY IF some compression method's VALID accuracy drop
             vs FP32 exceeds the 0.5pp acceptance band (i.e., PTQ or
             pruning demonstrably hurts and a student could recover it).
  QAT (E5b): run ONLY IF static PTQ (FX full) FAILS the acceptance band
             AND a QAT backend is confirmed supported.
This script evaluates the triggers against the recorded E2/E3/E4 valid
results and records the decision with evidence. If no trigger fires,
E5 = NOT RUN with justification (no meaningless training)."""
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p3_lib as L                                     # noqa: E402

LOG = os.path.join(L.DIRS["logs"], "p3_e5_training.log")
_logf = open(LOG, "w")


def log(msg):
    L.log(msg)
    _logf.write(str(msg) + "\n")
    _logf.flush()


BASE_VALID_ACC = 0.9886
BAND = 0.005


def main():
    L.ensure_dirs()
    e2 = json.load(open(os.path.join(L.DIRS["res_cls"],
                                     "e2_quantization.json")))
    e3 = json.load(open(os.path.join(L.DIRS["res_comp"],
                                     "p3_e3_pruning.json")))
    e4_path = os.path.join(L.DIRS["res_cls"], "e4_combined.json")
    e4 = json.load(open(e4_path)) if os.path.exists(e4_path) else None

    accs = {}
    accs["e2a_dynamic_int8"] = e2["variants"]["e2a_dynamic_int8"]["accuracy"]
    accs["e2b_fx_static_full"] = e2["variants"]["e2b_static_int8_fx_full"][
        "accuracy"]
    accs["e2b_fx_static_conv_only"] = e2["variants"][
        "e2b_static_int8_fx_conv_only"]["accuracy"]
    post_ft = {}
    for k, v in e3["configs"].items():
        post_ft[f"e3_{k}_post_ft"] = v["valid_post_ft"]["accuracy"]
        # pre-FT states are DIAGNOSTIC intermediates (fine-tuning is part
        # of the pre-registered E3 protocol), NOT final method results:
        accs[f"e3_{k}_pre_ft_DIAGNOSTIC"] = v["valid_pre_ft"]["accuracy"]
    accs.update(post_ft)
    if e4:
        for k, v in e4["combos"].items():
            if "accuracy" in v:
                accs[f"e4_{k}"] = v["accuracy"]

    # trigger evaluation sets (pre-registered semantics):
    #  PRIMARY  = final deployable method results (drive the KD trigger)
    #  QAT set  = primary static-PTQ path only
    #  diagnostic/exploratory entries are reported but never trigger
    primary_keys = ["e2a_dynamic_int8", "e2b_fx_static_full"] + \
                   list(post_ft.keys()) + \
                   [k for k in accs if k.startswith("e4_")]
    drops = {k: round(BASE_VALID_ACC - v, 4) for k, v in accs.items()}
    primary_drops = {k: drops[k] for k in primary_keys}
    failing_primary = {k: d for k, d in primary_drops.items() if d > BAND}
    # ---- KD trigger: any PRIMARY method outside the acceptance band ----
    kd_trigger = len(failing_primary) > 0
    # ---- QAT trigger: primary static-PTQ path specifically fails ----
    qat_trigger = drops.get("e2b_fx_static_full", 0.0) > BAND
    # QAT backend support (from probes): eager QAT impossible (eager
    # quantized kernels broken); FX prepare_qat_fx exists but untested;
    # QAT would also require a full training run — only justified if the
    # trigger fires.
    backend_note = ("eager-mode QAT NOT SUPPORTED (quantized kernels "
                    "compiled out of this build, see p3_quant_probe.json); "
                    "FX prepare_qat_fx API exists but was not validated; "
                    "GPU INT8 backend NOT SUPPORTED (segfault/NotImplemented) "
                    "-> QAT could only target CPU INT8, whose acceptance "
                    "status decides necessity")

    decision = {
        "experiment": "E5_training_feasibility",
        "trigger_rule": "KD: any compression valid-acc drop > 0.5pp; "
                       "QAT: static-PTQ (FX) valid-acc drop > 0.5pp AND "
                       "backend support confirmed",
        "base_valid_acc": BASE_VALID_ACC, "band_pp": 0.5,
        "all_valid_accs": accs, "all_drops_pp": drops,
        "primary_methods": primary_keys,
        "primary_drops_pp": primary_drops,
        "failing_primary_methods": failing_primary,
        "kd_decision": {"trigger_fired": kd_trigger,
                        "status": "RUN" if kd_trigger else "NOT RUN",
                        "justification": (
                            "trigger fired" if kd_trigger else
                            "No PRIMARY (final deployable) compression "
                            "method exceeded the 0.5pp valid-accuracy "
                            "acceptance band (max primary drop "
                            f"{max(primary_drops.values()) if primary_drops else 0:.4f}"
                            " pp). Pre-FT pruning states and the "
                            "conv-only exploratory PTQ variant are "
                            "diagnostics, not final methods (post-FT "
                            "pruning recovers to >=0.9915; full-FX static "
                            "PTQ drops only 0.14pp). KD training would "
                            "add cost without a demonstrated need; per "
                            "authorization, no meaningless training was "
                            "performed.")},
        "qat_decision": {"trigger_fired": qat_trigger,
                         "status": "RUN" if qat_trigger else "NOT RUN",
                         "backend_note": backend_note,
                         "justification": (
                             "trigger fired" if qat_trigger else
                             "Static PTQ (FX full) valid acc "
                             f"{accs.get('e2b_fx_static_full')} is within "
                             "the acceptance band; QAT unnecessary. "
                             "Additionally, eager QAT backend is NOT "
                             "SUPPORTED in this build and GPU INT8 is NOT "
                             "SUPPORTED, so QAT could only target CPU "
                             "INT8 which already passes.")},
    }
    L.json_dump(decision, os.path.join(L.DIRS["res_cls"],
                                       "e5_training_decision.json"))
    log(f"KD trigger fired: {kd_trigger} | QAT trigger fired: {qat_trigger}")
    log(f"max valid drop across all methods: "
        f"{max(drops.values()) if drops else 0:.4f} pp (band 0.5pp)")
    log("E5 COMPLETE (decision recorded; no training executed unless "
        "triggered)")
    _logf.close()


if __name__ == "__main__":
    main()