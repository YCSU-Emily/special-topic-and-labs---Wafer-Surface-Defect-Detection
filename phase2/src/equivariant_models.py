"""
equivariant_models.py — Task 3: discrete rotation-group equivariant CNNs.

Theory (Cohen & Welling 2016, g-convolutions on the regular representation):
for a finite rotation group G = Z_G (multiples of 360/G degrees) with
feature frames X : G -> R^{C x H x W}, the group convolution

    (K *_G X)(g) = sum_h K[(g - h) mod G] (*) X(h)

is G-EQUIVARIANT for ANY kernel bank K, where (*) is a plain spatial
convolution applied to frame h. Encoding a signal x as X(h) = R_{-h} x
(R = exact 90-degree-multiple rotation via rot90 flip/transpose — NO
interpolation) makes input rotation act as a frame permutation that
commutes with the layer.

For classification INVARIANCE we pool over the orbit: average across
group frames (and space). Input rotation only permutes frames, so
pooled features — and the logits — are EXACTLY invariant to rotations
by multiples of 360/G degrees (verified numerically in eval).

Models
------
C4Plain    : 4 group-conv layers -> orbit avg pool -> linear head.
C4Hybrid   : group-conv backbone -> PER-POSITION orbit pool -> 14x14
             invariant tokens + CLS + the SAME 3-layer Transformer head
             as E7 (architecture-level fair comparison).
C4HybridWS : C4Hybrid with weight-shared ("steerable-style") kernel bank
             K[u] = rot(K_base, u); equivariance is preserved because the
             tying happens on the kernel bank, and it cuts backbone
             params 4x.
C2Hybrid   : 2-group (180-degree) variant — exact only for 180 degrees.

STEERABLE CNN (continuous SO(2)) NOTE: a full implementation requires
solving the equivariance constraint on continuous filter banks (Weiler
et al. 2019; "Provider" 2023) and is out of scope for this project. The
discrete C4 subgroup with optional kernel-bank weight sharing is the
practical, exactly-verifiable alternative studied here. This limitation
is stated honestly in the Phase-2 report — no steerable-CNN numbers are
claimed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------- helpers
def _step(n_groups):
    """rot90-units per group element (G=4 -> 1, G=2 -> 2)."""
    return 4 // n_groups


def encode(x, n_groups):
    """X(h) = R_{-h*step} x  ->  (B, C, G, H, W)."""
    step = _step(n_groups)
    frames = [torch.rot90(x, int((-h * step) % 4), dims=(-2, -1))
              for h in range(n_groups)]
    return torch.stack(frames, dim=2)


class GroupConv2d(nn.Module):
    """G-equivariant convolution on the regular representation.

    Y[g] = sum_h conv2d(X[h], K[(g - h) mod G])
    implemented as ONE conv2d with a block-circulant weight tensor
    (built by indexing the kernel bank — differentiable, autograd-safe).
    """

    def __init__(self, cin, cout, k=3, stride=1, n_groups=4,
                 weight_sharing=False):
        super().__init__()
        self.G = n_groups
        self.cin, self.cout, self.k, self.stride = cin, cout, k, stride
        self.weight_sharing = weight_sharing
        if weight_sharing:
            self.K = nn.Parameter(torch.empty(1, cout, cin, k, k))
        else:
            self.K = nn.Parameter(torch.empty(n_groups, cout, cin, k, k))
        with torch.no_grad():
            bound = (2.0 / (cin * k * k)) ** 0.5
            self.K.uniform_(-bound, bound)
        # index table: W[g, h] = K[(g - h) % G]
        idx = torch.tensor([(g - h) % n_groups for g in range(n_groups)
                            for h in range(n_groups)])
        self.register_buffer("idx", idx.view(n_groups, n_groups))

    def effective_kernel(self):
        if not self.weight_sharing:
            return self.K
        step = _step(self.G)
        base = self.K[0]
        return torch.stack([torch.rot90(base, int((u * step) % 4),
                                         dims=(-2, -1))
                            for u in range(self.G)], dim=0)

    def forward(self, X):  # (B, C, G, H, W)
        B, C, G, H, W = X.shape
        assert G == self.G and C == self.cin
        Xr = X.permute(0, 1, 2, 3, 4).reshape(B, C * G, H, W)
        # channel layout of Xr: c*G + h  (c major, h minor)
        Keff = self.effective_kernel()                    # (G, cout, cin, k, k)
        Wb = Keff[self.idx]                               # (G, G, cout, cin, k, k) [g, h, o, c]
        Wb = Wb.permute(2, 0, 3, 1, 4, 5).reshape(        # (o, g, c, h, k, k)
            self.cout * G, self.cin * G, self.k, self.k)
        Y = F.conv2d(Xr, Wb, stride=self.stride)
        Y = Y.reshape(B, self.cout, G, *Y.shape[2:])     # o major, g minor
        return Y


class GroupBlock(nn.Module):
    """GroupConv -> BN(frames) -> ReLU."""

    def __init__(self, cin, cout, k=3, stride=1, n_groups=4,
                 weight_sharing=False):
        super().__init__()
        self.conv = GroupConv2d(cin, cout, k, stride, n_groups,
                                weight_sharing)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, X):  # (B, C, G, H, W)
        Y = self.conv(X)
        B, C, G, H, W = Y.shape
        Y = Y.permute(0, 2, 1, 3, 4).reshape(B * G, C, H, W)
        Y = self.bn(Y)
        Y = Y.reshape(B, G, C, H, W).permute(0, 2, 1, 3, 4)
        return self.act(Y)


class GroupBackbone(nn.Module):
    """4 group-conv layers: 3->16 (s2, 112) ->32 (s2, 56) ->64 (s2, 28)
    ->96 (s1, 28). Mirrors the depth/style of the Phase-1 CNN backbones."""

    def __init__(self, n_groups=4, weight_sharing=False, channels=(16, 32, 64, 96)):
        super().__init__()
        self.G = n_groups
        c = list(channels)
        self.l1 = GroupBlock(3, c[0], 3, 2, n_groups, weight_sharing)
        self.l2 = GroupBlock(c[0], c[1], 3, 2, n_groups, weight_sharing)
        self.l3 = GroupBlock(c[1], c[2], 3, 2, n_groups, weight_sharing)
        self.l4 = GroupBlock(c[2], c[3], 3, 1, n_groups, weight_sharing)
        self.out_channels = c[3]

    def forward(self, x):
        X = encode(x, self.G)
        X = self.l1(X)
        X = self.l2(X)
        X = self.l3(X)
        X = self.l4(X)
        return X  # (B, 96, G, 28, 28)


class _GroupBase(nn.Module):
    def __init__(self, n_groups, weight_sharing):
        super().__init__()
        self.G = n_groups
        self.backbone = GroupBackbone(n_groups, weight_sharing)


class C4Plain(_GroupBase):
    """Group-conv backbone + orbit average pooling + linear head.
    EXACTLY invariant to multiples of 90 degrees."""

    def __init__(self, num_classes=9, n_groups=4, weight_sharing=False,
                 dropout=0.1):
        super().__init__(n_groups, weight_sharing)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(self.backbone.out_channels, num_classes)

    def forward(self, x):
        X = self.backbone(x)
        # orbit pooling: mean over group frames AND space -> invariant
        inv = X.mean(dim=(2, 3, 4))
        return self.head(self.drop(inv))


class C4Hybrid(_GroupBase):
    """Group-conv backbone -> per-position orbit pooling -> 14x14 invariant
    tokens -> SAME Transformer head as E7 (HybridMS). EXACTLY invariant to
    multiples of 90 degrees; arbitrary angles are NOT guaranteed (measured,
    not assumed)."""

    def __init__(self, num_classes=9, n_groups=4, weight_sharing=False,
                 d_model=128, nhead=4, num_encoder_layers=3,
                 dim_feedforward=256, grid=14, dropout=0.1):
        super().__init__(n_groups, weight_sharing)
        self.grid = grid
        self.n_tokens = grid * grid
        self.d_model = d_model
        cin = self.backbone.out_channels
        self.proj = nn.Conv2d(cin, d_model, 1)
        self.pool = nn.AdaptiveAvgPool2d((grid, grid))
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_tokens + 1,
                                                  d_model))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True, norm_first=True,
            activation="gelu")
        self.encoder = nn.TransformerEncoder(layer,
                                             num_layers=num_encoder_layers,
                                             enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

    def forward(self, x):
        X = self.backbone(x)                     # (B, 96, G, 28, 28)
        # per-position orbit pooling -> invariant feature map
        inv = X.mean(dim=2)                      # (B, 96, 28, 28)
        fused = self.pool(self.proj(inv))        # (B, 128, 14, 14)
        B = fused.shape[0]
        tokens = fused.flatten(2).transpose(1, 2)          # (B,196,D)
        tokens = tokens + self.pos_embed[:, 1:, :]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls + self.pos_embed[:, :1, :], tokens], dim=1)
        for lyr in self.encoder.layers:
            x = lyr(x)
        cls_out = self.norm(x[:, 0, :])
        return self.head(cls_out)


class C2Hybrid(C4Hybrid):
    """2-group (180-degree) variant. EXACTLY invariant to 180 degrees
    only; 90-degree rotations are NOT a symmetry of this model (honest
    limitation — measured in the evaluation)."""

    def __init__(self, num_classes=9, **kw):
        kw.pop("n_groups", None)
        super().__init__(num_classes=num_classes, n_groups=2, **kw)


# registry for the trainer / evaluator
EQUIV_REGISTRY = {
    "c4_plain": C4Plain,
    "c4_hybrid": C4Hybrid,
    "c4_hybrid_ws": lambda **kw: C4Hybrid(weight_sharing=True, **kw),
    "c2_hybrid": C2Hybrid,
}