#!/usr/bin/env python
"""
smoke_equivariant.py — CPU verification of the Task-3 equivariant models.

Checks (all numeric, no assumptions):
  1. forward + backward pass, gradient flow through the kernel bank
  2. GroupConv2d layer EQUIVARIANCE: Layer(enc(R_r x)) == roll_r(Layer(enc(x)))
     for r in {90, 180, 270} (exact rot90 frames => no interpolation error)
  3. Full-model INVARIANCE: logits(R_r x) == logits(x) for 90-multiples
     (C4 models: r in {1,2,3}; C2 model: r = 2 only — 90-deg is NOT a
     symmetry of C2, we verify that too and report it honestly)
  4. parameter counts per variant
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_paths  # noqa: F401
from equivariant_models import (C2Hybrid, C4Hybrid, C4Plain, GroupConv2d,
                                encode)

torch.set_grad_enabled(True)
torch.manual_seed(0)
dev = "cpu"
FAIL = []


def check(name, cond, detail=""):
    tag = "PASS" if cond else "FAIL"
    if not cond:
        FAIL.append(name)
    print(f"[{tag}] {name} {detail}", flush=True)


# ---------------------------------------------------------------- 1+4. models
x = torch.rand(2, 3, 224, 224)
y = torch.tensor([0, 4])

models = {}
for name, cls in (("c4_plain", C4Plain), ("c4_hybrid", C4Hybrid),
                  ("c2_hybrid", C2Hybrid)):
    m = cls(num_classes=9).to(dev)
    models[name] = m
# weight-sharing variant
from equivariant_models import EQUIV_REGISTRY
models["c4_hybrid_ws"] = EQUIV_REGISTRY["c4_hybrid_ws"](num_classes=9).to(dev)

for name, m in models.items():
    out = m(x)
    loss = torch.nn.functional.cross_entropy(out, y)
    loss.backward()
    n_par = sum(p.numel() for p in m.parameters())
    grads_ok = all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in m.parameters() if p.requires_grad)
    check(f"1 fwd/bwd {name}", torch.isfinite(loss) and grads_ok,
          f"loss={loss.item():.4f} params={n_par:,}")
    print(f"    params[{name}] = {n_par:,}", flush=True)

# ------------------------------------------------------- 2. layer equivariance
gc = GroupConv2d(3, 8, 3, 1, 4).to(dev).eval()
X = encode(x, 4)
with torch.no_grad():
    Y0 = gc(X)
    for r in (1, 2, 3):
        xr = torch.rot90(x, r, dims=(-2, -1))
        Yr = gc(encode(xr, 4))
        expected = torch.roll(Y0, shifts=r, dims=2)  # Y'(g) = Y(g - r)
        err = (Yr - expected).abs().max().item()
        check(f"2 GroupConv2d equivariance r={90*r}deg", err < 1e-5,
              f"max|diff|={err:.2e}")

gc2 = GroupConv2d(3, 8, 3, 1, 2).to(dev).eval()
X2 = encode(x, 2)
with torch.no_grad():
    Y0 = gc2(X2)
    xr = torch.rot90(x, 2, dims=(-2, -1))  # 180 deg — the C2 symmetry
    Yr = gc2(encode(xr, 2))
    expected = torch.roll(Y0, shifts=1, dims=2)
    err = (Yr - expected).abs().max().item()
    check("2 GroupConv2d(C2) equivariance r=180deg", err < 1e-5,
          f"max|diff|={err:.2e}")

# ------------------------------------------------------ 3. model invariance
for name, m in models.items():
    m.eval()
    G = 2 if name == "c2_hybrid" else 4
    rs = (2,) if G == 2 else (1, 2, 3)
    with torch.no_grad():
        base = m(x)
        for r in rs:
            xr = torch.rot90(x, r, dims=(-2, -1))
            out = m(xr)
            err = (out - base).abs().max().item()
            check(f"3 invariance {name} r={90*r}deg", err < 1e-4,
                  f"max|dlogit|={err:.2e}")
    if G == 2:
        # HONEST limitation: 90-deg is NOT a C2 symmetry
        with torch.no_grad():
            out90 = m(torch.rot90(x, 1, dims=(-2, -1)))
            err90 = (out90 - base).abs().max().item()
        print(f"[INFO] c2_hybrid 90deg NOT invariant (expected): "
              f"max|dlogit|={err90:.2e}", flush=True)

print("\nSMOKE RESULT:", "ALL PASS" if not FAIL else f"FAILURES: {FAIL}")
sys.exit(1 if FAIL else 0)