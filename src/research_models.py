"""
research_models.py — PART 2/3 research upgrade models.

New architectures (all trained with the SAME protocol as the existing
experiments: Adam 1e-3, bs=16, 20 epochs, seed 42, best-by-validation):

  STNCNN        — Spatial Transformer Network canonicalising the input
                  before the unchanged baseline CNN (Research A).
  HybridMS      — HybridCNNTransformer with multi-scale (FPN-lateral style)
                  feature fusion at token level + optional SE channel
                  attention (Research C).
  FocalLoss      — class-agnostic focal loss for hard-example emphasis
                  (Research D).
  DTPHybrid      — hybrid with a LEARNABLE token scorer and straight-through
                  top-k pruning during training; at inference the budget is
                  ADAPTIVE PER IMAGE (threshold calibrated on validation),
                  genuinely shortening the sequence (Research B).
  EnergyPruneHybrid — training-free wrapper around a trained hybrid that
                  keeps tokens until cumulative L2 energy >= tau, so the
                  retained budget varies per image (Research B).

All classes expose `ckpt_meta` so checkpoints can be rebuilt exactly.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import CNN


# --------------------------------------------------------------------------
# Research A: Spatial Transformer Network + baseline CNN
# --------------------------------------------------------------------------
class STNCNN(nn.Module):
    """Localization net predicts an affine theta; the input is canonicalised
    with grid_sample before the UNCHANGED baseline CNN (16/32/64)."""

    def __init__(self, num_classes: int = 9, channels=(16, 32, 64)):
        super().__init__()
        self.channels = tuple(channels)
        self.localization = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=7), nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5), nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
        )
        # 224 -> conv7:218 -> pool:109 -> conv5:105 -> pool:52
        self.fc_loc = nn.Sequential(
            nn.Linear(10 * 52 * 52, 32), nn.ReLU(True), nn.Linear(32, 3 * 2))
        # identity initialisation: no transformation at the start
        self.fc_loc[2].weight.data.zero_()
        self.fc_loc[2].bias.data.copy_(
            torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
        self.cnn = CNN(num_classes=num_classes, channels=channels)

    def forward(self, x):
        theta = self.fc_loc(self.localization(x).flatten(1))
        theta = theta.view(-1, 2, 3)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False)
        return self.cnn(x)

    @property
    def ckpt_meta(self):
        return {"kind": "stn", "channels": list(self.channels)}


# --------------------------------------------------------------------------
# Focal loss (Research D)
# --------------------------------------------------------------------------
class FocalLoss(nn.Module):
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, target):
        logp = F.log_softmax(logits, dim=1)
        pt = logp.gather(1, target.unsqueeze(1)).squeeze(1).exp()
        loss = -((1.0 - pt) ** self.gamma) * logp.gather(
            1, target.unsqueeze(1)).squeeze(1)
        return loss.mean()


# --------------------------------------------------------------------------
# Research C: multi-scale fusion hybrid (+ optional SE channel attention)
# --------------------------------------------------------------------------
class SEChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction), nn.ReLU(),
            nn.Linear(channels // reduction, channels), nn.Sigmoid())

    def forward(self, x):  # x: (B, C, H, W)
        w = self.fc(x.mean(dim=(-2, -1))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class HybridMS(nn.Module):
    """Hybrid CNN-Transformer with multi-scale token fusion.

    Token pipeline (per token position on the 14x14 grid):
        t4 = AvgPool(14) of the deepest feature   (96->128 conv, 28x28)
        t3 = AvgPool(14) of lat3(f3)              (1x1 lateral 96->128, 28x28)
        t2 = AvgPool(14) of lat2(f2)              (1x1 lateral 64->128, 56x56)
        fused = t4 + t3 + t2   -> (optionally) SE channel attention
    Each token therefore carries information from three receptive-field
    scales — small defects (Local/Edge-Loc) keep fine detail while large
    patterns (Near-Full/Donut) keep global context.
    """

    def __init__(self, num_classes: int = 9, d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 3, dim_feedforward: int = 256,
                 grid: int = 14, dropout: float = 0.1, use_se: bool = True):
        super().__init__()
        self.grid = grid
        self.n_tokens = grid * grid
        self.use_se = use_se
        self.d_model = d_model

        # backbone (same depth style as the original hybrid)
        self.b1 = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))                     # 112
        self.b2 = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                nn.MaxPool2d(2))                    # 56
        self.b3 = nn.Sequential(nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(),
                                nn.MaxPool2d(2))                    # 28
        self.b4 = nn.Sequential(nn.Conv2d(96, d_model, 3, padding=1),
                                nn.ReLU())                           # 28
        # FPN-style lateral projections
        self.lat2 = nn.Conv2d(64, d_model, 1)
        self.lat3 = nn.Conv2d(96, d_model, 1)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.se = SEChannelAttention(d_model) if use_se else nn.Identity()

        # tokenisation + transformer (identical to HybridCNNTransformer)
        self.proj = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1,
                                                  d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=num_encoder_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        f1 = self.b1(x)          # 32 x112
        f2 = self.b2(f1)         # 64 x56
        f3 = self.b3(f2)         # 96 x28
        f4 = self.b4(f3)         # 128 x28
        fused = self.pool(f4) + self.pool(self.lat3(f3)) \
            + self.pool(self.lat2(f2))          # (B, D, 14, 14)
        fused = self.se(fused)
        B = fused.shape[0]
        tokens = fused.flatten(2).transpose(1, 2)          # (B,196,D)
        tokens = self.proj(tokens) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)
        for layer in self.encoder.layers:
            x = layer(x)
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)

    @property
    def ckpt_meta(self):
        return {"kind": "hybrid_ms", "use_se": self.use_se,
                "grid": self.grid, "d_model": self.d_model}


# --------------------------------------------------------------------------
# Research B: dynamic token pruning
# --------------------------------------------------------------------------
class DTPHybrid(nn.Module):
    """Hybrid with LEARNABLE dynamic token pruning.

    Training: after encoder layer 1 a scorer MLP produces per-token scores;
    a fixed budget k = k_train_ratio*N is selected with top-k, but the mask
    is applied via a straight-through estimator (hard top-k forward, soft
    sigmoid backward) so the scorer receives gradients.

    Inference (eval mode, batch size 1): tokens with sigmoid(score) above a
    THETA calibrated on the validation set are kept — the retained budget is
    therefore ADAPTIVE PER IMAGE and the sequence is physically shortened
    (real gather, not masking). B>1 in eval falls back to the fixed budget
    k_eval (padded), which is only used for batched latency reference.
    """

    def __init__(self, num_classes: int = 9, d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 3, dim_feedforward: int = 256,
                 grid: int = 14, dropout: float = 0.1,
                 prune_after_layer: int = 1, k_train_ratio: float = 0.5,
                 tau: float = 0.5, min_keep: int = 25):
        super().__init__()
        self.grid = grid
        self.n_tokens = grid * grid
        self.prune_after_layer = prune_after_layer
        self.k_train_ratio = k_train_ratio
        self.tau_soft = tau
        self.min_keep = min_keep
        self.theta = None          # calibrated on validation before test
        self.last_scores = None
        self.last_retained_tokens = self.n_tokens + 1

        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(96, d_model, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((grid, grid)),
        )
        self.proj = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1,
                                                  d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.scorer = nn.Sequential(
            nn.Linear(d_model, d_model // 2), nn.ReLU(),
            nn.Linear(d_model // 2, 1))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(encoder_layer,
                                             num_layers=num_encoder_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def _prune(self, x):
        cls, tokens = x[:, :1, :], x[:, 1:, :]
        scores = self.scorer(tokens).squeeze(-1)        # (B, N)
        self.last_scores = scores.detach()
        if self.training:
            # v2 FIX (2026-12-23): v1 zeroed non-top-k tokens with a
            # straight-through hard mask and DIVERGED (best val_acc 0.53,
            # kept as dtp_rot_hardmask_v1_failed_best.pth). The scorer is
            # untrained at epoch 1, so hard zeroing destroys half the
            # evidence before the backbone can adapt. Instead, TRAIN with a
            # soft gate: tokens are scaled by sigmoid(score/tau), which
            # (a) gives the scorer smooth gradients, (b) lets the backbone
            # learn to concentrate evidence on high-score tokens, and
            # (c) keeps the full sequence during training. Hard adaptive
            # top-k selection happens ONLY at inference (eval path below),
            # where it is calibrated on the validation set.
            soft = torch.sigmoid(scores / self.tau_soft)     # (B, N)
            tokens = tokens * soft.unsqueeze(-1)
            self.last_retained_tokens = 1 + tokens.shape[1]
            return torch.cat([cls, tokens], dim=1)
        # eval
        if scores.shape[0] == 1:
            thr = 0.0 if self.theta is None else self.theta
            keep = (torch.sigmoid(scores[0]) > thr).nonzero(
                as_tuple=True)[0]
            if keep.numel() < self.min_keep:
                keep = torch.topk(scores[0], self.min_keep,
                                 dim=-1).indices.sort().values
            keep = keep[:self.n_tokens]
            gathered = tokens[0, keep]
            self.last_retained_tokens = 1 + int(keep.numel())
            return torch.cat([cls[0], gathered], dim=0).unsqueeze(0)
        # batched eval fallback: fixed median budget via theta
        thr = 0.5 if self.theta is None else self.theta
        probs = torch.sigmoid(scores)
        k = (probs > thr).sum(dim=-1).clamp(self.min_keep,
                                            self.n_tokens)
        kmax = int(k.max().item())
        idx = torch.topk(scores, kmax, dim=-1).indices.sort(dim=-1).values
        gathered = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(
            -1, -1, tokens.shape[-1]))
        valid = (torch.arange(kmax, device=scores.device)[None, :] <
                 k[:, None])
        gathered = gathered * valid.unsqueeze(-1)
        self.last_retained_tokens = 1 + kmax
        return torch.cat([cls, gathered], dim=1)

    def forward(self, x):
        f = self.cnn(x)
        B = f.shape[0]
        tokens = f.flatten(2).transpose(1, 2)
        tokens = self.proj(tokens) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)
        for i, layer in enumerate(self.encoder.layers):
            x = layer(x)
            if (i + 1) == self.prune_after_layer:
                x = self._prune(x)
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)

    @property
    def ckpt_meta(self):
        return {"kind": "dtp", "grid": self.grid, "d_model": self.d_model,
                "k_train_ratio": self.k_train_ratio, "min_keep": self.min_keep,
                "tau_soft": self.tau_soft}


class EnergyPruneHybrid(nn.Module):
    """Wrapper: trained HybridCNNTransformer + training-free ENERGY-adaptive
    pruning (keep tokens until cumulative L2 energy >= tau). Batch size 1
    gives the true per-image adaptive budget; B>1 uses the batch-max k with
    zero-padded extras (approximation, used only for batched timing)."""

    def __init__(self, base: nn.Module, tau: float = 0.9):
        super().__init__()
        self.base = base
        self.tau = tau
        self.last_scores = None
        self.last_retained_tokens = base.n_tokens + 1

    def __getattr__(self, name):
        modules = self.__dict__.get("_modules", {})
        if name in modules:
            return modules[name]
        base = modules.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def _prune(self, x):
        cls, tokens = x[:, :1, :], x[:, 1:, :]
        scores = tokens.norm(dim=-1)                  # (B, N)
        self.last_scores = scores.detach()
        srt_val, srt_idx = scores.sort(dim=-1, descending=True)
        cum = srt_val.cumsum(-1)
        total = cum[:, -1:].clamp_min(1e-12)
        k = (cum / total < self.tau).sum(-1) + 1
        k = k.clamp(1, scores.shape[1])
        if tokens.shape[0] == 1:
            ki = int(k[0].item())
            idx = srt_idx[0, :ki].sort().values
            self.last_retained_tokens = 1 + ki
            return torch.cat([cls[0], tokens[0, idx]], dim=0).unsqueeze(0)
        kmax = int(k.max().item())
        idx = srt_idx[:, :kmax].sort(dim=-1).values
        gathered = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(
            -1, -1, tokens.shape[-1]))
        valid = (torch.arange(kmax, device=scores.device)[None, :] <
                 k[:, None])
        gathered = gathered * valid.unsqueeze(-1)
        self.last_retained_tokens = 1 + kmax
        return torch.cat([cls, gathered], dim=1)

    def forward(self, x):
        base = self.base
        f = base.cnn(x)
        B = f.shape[0]
        tokens = f.flatten(2).transpose(1, 2)
        tokens = base.proj(tokens) + base.pos_embed[:, 1:, :]
        cls = base.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + base.pos_embed[:, :1, :], tokens], dim=1)
        for i, layer in enumerate(base.encoder.layers):
            x = layer(x)
            if (i + 1) == base.prune_after_layer:
                x = self._prune(x)
        cls_out = base.norm(x[:, 0, :])
        return base.head(cls_out)

    @property
    def ckpt_meta(self):
        return {"kind": "energy_prune", "tau": self.tau,
                "base_meta": self.base.ckpt_meta}
