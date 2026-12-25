"""pruned_arch.py — verbatim copy of the FROZEN PrunedHybridMS architecture.

Provenance
----------
Source: phase4/p3/scripts/p3_e3_pruning.py, class PrunedHybridMS
(lines 55-112, commit d9a5b19 / cf25bbe — file is read-only and UNCHANGED).

Why a copy instead of an import:
    p3_e3_pruning.py executes `_logf = open(LOG, "w")` at MODULE LEVEL,
    which would TRUNCATE the original P3 experiment log
    (phase4/p3/logs/p3_e3_pruning.log) on every import. The research
    artifacts are read-only, so the class is copied here verbatim.
    The architecture itself is NOT modified in any way — forward is
    identical to HybridMS (src/research_models.py, also read-only).

Frozen config used by the P3 evaluation (p3_classification_eval.py DIMS):
    conv_10pct pruning -> c1=29, c2=58, c3=86 (d_model stays 128).
"""
import torch
import torch.nn as nn


class PrunedHybridMS(nn.Module):
    """HybridMS with parameterized conv channels / FFN width / head count.
    Forward is IDENTICAL to HybridMS (research_models.py, read-only)."""

    def __init__(self, num_classes=9, d_model=128, nhead=4,
                 num_encoder_layers=3, dim_feedforward=256, grid=14,
                 dropout=0.1, use_se=True, c1=32, c2=64, c3=96):
        super().__init__()
        from research_models import SEChannelAttention
        self.grid = grid
        self.n_tokens = grid * grid
        self.use_se = use_se
        self.d_model = d_model
        self.c1, self.c2, self.c3 = c1, c2, c3
        self.b1 = nn.Sequential(nn.Conv2d(3, c1, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b2 = nn.Sequential(nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b3 = nn.Sequential(nn.Conv2d(c2, c3, 3, padding=1), nn.ReLU(),
                               nn.MaxPool2d(2))
        self.b4 = nn.Sequential(nn.Conv2d(c3, d_model, 3, padding=1),
                               nn.ReLU())
        self.lat2 = nn.Conv2d(c2, d_model, 1)
        self.lat3 = nn.Conv2d(c3, d_model, 1)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.se = SEChannelAttention(d_model) if use_se else nn.Identity()
        self.proj = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1,
                                                  d_model))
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
        f1 = self.b1(x)
        f2 = self.b2(f1)
        f3 = self.b3(f2)
        f4 = self.b4(f3)
        fused = self.pool(f4) + self.pool(self.lat3(f3)) \
            + self.pool(self.lat2(f2))
        fused = self.se(fused)
        B = fused.shape[0]
        tokens = fused.flatten(2).transpose(1, 2)
        tokens = self.proj(tokens) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)
        for layer in self.encoder.layers:
            x = layer(x)
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)
