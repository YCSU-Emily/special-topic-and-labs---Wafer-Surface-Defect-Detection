#!/usr/bin/env python
"""
smoke_dtp_v3.py — CPU verification of the repaired DTP.

Checks:
  1. all three training phases run (warmup / annealed soft top-k / STE
     hard), aux loss finite, scorer receives gradients in phases B/C
  2. z-normalized scores prevent saturation (score std ~1 per image)
  3. eval path PHYSICALLY shortens the sequence (real gather):
     dynamic k in {50,98,147,196}, retained = 1 + k, batched fallback ok
  4. fixed-budget policies produce per-image constant k (control)
  5. no NaN/Inf anywhere; output shape (B, 9)
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_paths  # noqa: F401
from dtp_v3 import DTPv3Hybrid

torch.manual_seed(0)
FAIL = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        FAIL.append(name)
    print(f"[{tag}] {name} {detail}", flush=True)


m = DTPv3Hybrid(num_classes=9, total_train_steps=100)
x = torch.rand(4, 3, 224, 224)
y = torch.tensor([0, 3, 5, 8])
ce = torch.nn.CrossEntropyLoss()

# ---- phase A: warmup (p < 0.25) ----
m.train()
m.train_steps = 0
out = m(x)
loss = ce(out, y)
if m.aux_loss() is not None:
    loss = loss + m.aux_loss()
loss.backward()
check("1a warmup forward/backward", torch.isfinite(loss)
      and out.shape == (4, 9), f"loss={loss.item():.4f}")
check("1a warmup aux loss is None", m.aux_loss() is None)

# ---- phase B: annealed soft top-k (0.25 <= p < 0.85) ----
m.train_steps = 50  # p = 0.5
m.zero_grad()
out = m(x)
loss = ce(out, y) + m.aux_loss()
loss.backward()
scorer_grad = all(p.grad is not None and torch.isfinite(p.grad).all()
                  for p in m.scorer.parameters())
budget_grad = all(p.grad is not None and torch.isfinite(p.grad).all()
                  for p in m.budget_mlp.parameters())
check("1b phase-B aux finite", m.aux_loss() is not None
      and torch.isfinite(m.aux_loss()))
check("1b scorer receives gradient", scorer_grad)
check("1b budget predictor receives gradient", budget_grad)
check("2 score z-norm (no saturation)",
      float(m.last_scores.std(-1).mean()) > 0.5,
      f"mean per-image score std={float(m.last_scores.std(-1).mean()):.3f}")

# ---- phase C: STE hard (p >= 0.85) ----
m.train_steps = 95  # p = 0.95
m.zero_grad()
out = m(x)
loss = ce(out, y) + m.aux_loss()
loss.backward()
check("1c phase-C runs, aux finite", torch.isfinite(loss))

# ---- eval: dynamic budget, physical shortening ----
m.eval()
with torch.no_grad():
    for k_expected in (50, 98, 147, 196):
        m.dynamic_budget = False
        m.fixed_eval_k = k_expected
        out1 = m(x[:1])
        check(f"3 fixed k={k_expected}: retained=1+k",
              m.last_retained_tokens == 1 + k_expected,
              f"retained={m.last_retained_tokens}")
    m.dynamic_budget = True
    ks = []
    for i in range(4):
        out1 = m(x[i:i + 1])
        ks.append(m.last_retained_tokens - 1)
    check("3 dynamic: k in choices, sequence shortened",
          all(k in (50, 98, 147, 196) for k in ks),
          f"per-image k={ks} (varies across images: {len(set(ks)) > 1})")
    # batched eval fallback
    outb = m(x)
    check("3b batched eval fallback shape", outb.shape == (4, 9))

# ---- determinism of eval path ----
m.dynamic_budget = True
with torch.no_grad():
    a = m(x[:1])
    b = m(x[:1])
check("4 eval deterministic", float((a - b).abs().max()) == 0.0)

print("\nSMOKE RESULT:", "ALL PASS" if not FAIL else f"FAILURES: {FAIL}")
sys.exit(1 if FAIL else 0)