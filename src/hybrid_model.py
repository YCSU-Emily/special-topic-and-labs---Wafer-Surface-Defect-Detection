"""
hybrid_model.py — CNN-Transformer hybrid architecture + token pruning
(Master prompt PART 4 & PART 5).

Architecture (lightweight, trained from scratch on the same 224x224 input):

    Input image (3x224x224)
      -> CNN feature extractor:
           Conv(3->32)  + ReLU + MaxPool   -> 112x112
           Conv(32->64) + ReLU + MaxPool   -> 56x56
           Conv(64->96) + ReLU + MaxPool    -> 28x28
           Conv(96->128)+ ReLU
           AdaptiveAvgPool(14x14)           -> 128 x 14 x 14
      -> Flatten spatial dims into 196 tokens (14x14), each 128-d
      -> Linear projection 128 -> d_model
      -> + learnable positional embedding
      -> prepend learnable CLS token  (197 tokens)
      -> Transformer encoder (3 layers, 4 heads, ff=256, pre-norm)
      -> [TOKEN PRUNING happens after encoder layer 1]
      -> classification head: Linear(d_model -> 9) on the CLS token

Token pruning (PART 5) — genuine sequence-length reduction, NOT masking:
  * Importance score: after encoder layer 1, each spatial token is scored by
    the L2 norm (feature magnitude) of its contextualized embedding.
  * The CLS token is ALWAYS preserved (classification token rule).
  * The top-k spatial tokens (k = ceil(retention * n_tokens)) are selected
    with torch.topk (deterministic, reproducible).
  * Remaining encoder layers run ONLY on the reduced sequence
    (1 + k tokens) — the Transformer sequence length is physically shorter,
    so attention/FLOPs genuinely drop. The number of retained tokens is
    measured and reported (model.last_retained_tokens).

Retention configs compared: 100%, 75%, 50%, 25%.
Pruning is applied at INFERENCE time on a single trained hybrid model
(the standard EViT/TDN-style protocol); each retention config is stored as
its own checkpoint file (weights + pruning config) per the deliverable list.
"""

import math

import torch
import torch.nn as nn


class HybridCNNTransformer(nn.Module):
    def __init__(self, num_classes: int = 9, d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 3, dim_feedforward: int = 256,
                 grid: int = 14, dropout: float = 0.1,
                 prune_after_layer: int = 1, retention: float = 1.0):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model
        self.grid = grid
        self.n_tokens = grid * grid
        self.prune_after_layer = prune_after_layer
        self.retention = retention
        self.last_retained_tokens = self.n_tokens + 1  # incl. CLS

        # ---- CNN feature extractor ----
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 112
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 56
            nn.Conv2d(64, 96, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 28
            nn.Conv2d(96, d_model, 3, padding=1), nn.ReLU(),              # 28
            nn.AdaptiveAvgPool2d((grid, grid)),                           # 14
        )

        # ---- tokenization ----
        self.proj = nn.Linear(d_model, d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1, d_model))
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

    def _prune(self, x):
        """x: (B, 1 + N, D) with CLS at index 0. Keep CLS + top-k spatial
        tokens by feature-magnitude score. REAL sequence-length reduction."""
        cls, tokens = x[:, :1, :], x[:, 1:, :]
        scores = tokens.norm(dim=-1)                    # (B, N) magnitude
        n_keep = max(1, math.ceil(self.retention * tokens.shape[1]))
        idx = torch.topk(scores, n_keep, dim=-1).indices  # (B, n_keep)
        idx = idx.sort(dim=-1).indices                    # keep spatial order
        gathered = torch.gather(
            tokens, 1, idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))
        self.last_retained_tokens = 1 + n_keep
        return torch.cat([cls, gathered], dim=1)

    def forward(self, x):
        f = self.cnn(x)                                   # (B, D, 14, 14)
        B = f.shape[0]
        tokens = f.flatten(2).transpose(1, 2)             # (B, 196, D)
        tokens = self.proj(tokens) + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)

        for i, layer in enumerate(self.encoder.layers):
            x = layer(x)
            if (i + 1) == self.prune_after_layer and self.retention < 1.0:
                x = self._prune(x)                        # shorter sequence

        self.last_retained_tokens = x.shape[1]
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)


def count_hybrid_parameters(model):
    return sum(p.numel() for p in model.parameters())
