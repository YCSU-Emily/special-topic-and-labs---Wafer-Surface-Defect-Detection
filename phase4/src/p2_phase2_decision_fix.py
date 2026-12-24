#!/usr/bin/env python
"""
p2_phase2_decision_fix.py — CORRECTION SCRIPT (recorded, re-runnable).

WHY: the Phase-2 protocol docstring (p2_phase2.py) contained an
internal inconsistency. The numbered PRE-DEFINED rules say:
  1. primary: highest mean pseudo-OOD valid AUROC (72 values)
  2. among configs within 0.001 of the best mean ("tied set"),
     highest worst-fold selection score
  3. then smallest lambda
  4. then covariance priority shared > class_wise > global
  5. then representation priority cls > penult > concat
but the first run (v1) implemented a single-stage sort key
(-mean72, -worst_fold, lam, cov_rank, rep_rank) in which worst_fold
only breaks EXACT mean72 ties — it does not faithfully implement
rule 2 (the two-stage tied-set step).

RESOLUTION PRINCIPLE (fixed BEFORE looking at any test number for
either candidate — test-blind):
  - The numbered prose rules are the protocol body; the sort-key
    parenthetical was an implementation shorthand that failed to
    implement rule 2. Prose wins.
  - Reading A (sort key) selects on mean72 differences <= 0.0002 in
    a saturated band (std ~0.005) — methodologically weak (picks on
    noise). Reading B (worst-fold within the tied band) matches the
    robustness spirit of the user-approved Phase-1 selection.

ACTION: re-derive the decision from the UNCHANGED selection table
(valid-only data; the 45-config test table was computed after the
v1 lock and is analysis-only — it plays NO role here), archive v1
under decision_history, lock v2. results.json winner_locked is
updated to match; per-config experimental data is untouched.

Idempotent: aborts if a decision_history already exists.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Local",
           "Near-Full", "Normal", "Random", "Scratch"]
REPS2 = ("cls", "penult", "concat")
VARIANTS = ("shared", "class_wise", "global")
LAMS = (0.0, 0.1, 0.3, 0.5, 0.7)
CONFIGS = [(r, v, l) for r in REPS2 for v in VARIANTS for l in LAMS]
COV_RANK = {"shared": 0, "class_wise": 1, "global": 2}
REP_RANK = {"cls": 0, "penult": 1, "concat": 2}
TIED_WINDOW = 0.001


def k(c):
    return f"{c[0]}|{c[1]}|{c[2]}"


def canonical_decision(sel_table):
    """Two-stage rules 1-5, applied mechanically."""
    best_mean = max(sel_table[k(c)]["mean72"] for c in CONFIGS)
    tied = [c for c in CONFIGS
            if sel_table[k(c)]["mean72"] >= best_mean - TIED_WINDOW]
    order_tied = sorted(tied, key=lambda c: (-sel_table[k(c)]["worst_fold"],
                                             c[2], COV_RANK[c[1]],
                                             REP_RANK[c[0]]))
    winner = order_tied[0]
    rank_top10 = [k(c) for c in sorted(
        CONFIGS, key=lambda c: -sel_table[k(c)]["mean72"])][:10]
    return winner, tied, order_tied, best_mean, rank_top10


def main():
    sel_path = os.path.join(RES, "p2_phase2_selection.json")
    sel = json.load(open(sel_path))
    if "decision_history" in sel:
        print("decision_history already present — nothing to do "
              "(correction already applied)", flush=True)
        return
    st = sel["selection_table"]
    v1 = sel["decision"]
    winner, tied, order_tied, best_mean, rank_top10 = canonical_decision(st)
    wk = k(winner)
    v2 = {
        "version": 2,
        "rule_basis": "docstring numbered rules 1-5 (two-stage tied-set), "
                      "applied mechanically to the unchanged valid-only "
                      "selection table",
        "winner": {"rep": winner[0], "covariance": winner[1],
                   "lambda": winner[2]},
        "winner_selection": st[wk],
        "tied_set_within_0.001": [k(c) for c in tied],
        "tied_set_size": len(tied),
        "best_mean72": best_mean,
        "rank_top10_by_mean72_analysis_only": rank_top10,
        "rules": "rule1 best mean72 -> rule2 highest worst_fold within "
                 "tied set -> rule3 smallest lambda -> rule4 shared > "
                 "class_wise > global -> rule5 cls > penult > concat",
        "test_used_for_selection": False,
        "correction_note":
            "v1 used a single-stage sort key that did not faithfully "
            "implement rule 2; corrected per the resolution principle in "
            "p2_phase2_decision_fix.py docstring. Selection data unchanged; "
            "test metrics (computed after the v1 lock for ALL 45 configs, "
            "analysis-only) played no role in this correction.",
    }
    sel["decision_history"] = {"v1_sortkey_implementation_superseded": v1}
    sel["decision"] = v2
    with open(sel_path, "w") as f:
        json.dump(sel, f, indent=2, ensure_ascii=False)
    v1k = (f"{v1['winner']['rep']}|{v1['winner']['covariance']}|"
           f"{v1['winner']['lambda']}")
    print(f"selection json corrected: v1 winner={v1k} -> v2 winner={wk}",
          flush=True)

    # results.json: winner_locked + correction note (per-config data untouched)
    res_path = os.path.join(RES, "p2_phase2_results.json")
    res = json.load(open(res_path))
    res["decision_correction"] = {
        "applied_by": "p2_phase2_decision_fix.py",
        "v1_winner": v1["winner"], "v2_winner": v2["winner"],
        "reason": v2["correction_note"],
        "per_config_data_untouched": True}
    res["winner_locked"] = v2["winner"]
    with open(res_path, "w") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(f"results.json winner_locked -> {v2['winner']} "
          f"(per-config data untouched)", flush=True)


if __name__ == "__main__":
    main()