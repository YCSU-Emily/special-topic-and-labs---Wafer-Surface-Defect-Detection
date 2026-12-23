"""
dtp_v3.py — Task 4: Dynamic Token Pruning, repaired.

Phase-1 failure mechanism (evidence: results/dtp_calibration.json):
  v2 eval gate = `sigmoid(score) > theta` with theta calibrated to 1.0.
  sigmoid is bounded ABOVE by 1.0, so NO token ever passes the threshold;
  every image fell back to min_keep=25 (observed: min=max=25 tokens on
  both valid and test, test acc 0.7236 vs 0.9858 unpruned). Root causes:
  (a) absolute global threshold on unbounded raw scores, (b) no ranking
  pressure on the scorer (saturation), (c) fixed minimum budget.

v3 fixes — one per requested research direction:
  1. Differentiable top-k     : per-image RELATIVE threshold = k-th largest
                                score; soft gate sigmoid((s - thr)/tau_T),
                                tau_T annealed 1.0 -> 0.15; straight-through
                                hard mask (hard forward, soft backward).
  2. Gumbel (stochastic)      : optional Gumbel-noise perturbation of the
                                scores before thresholding (exploration);
                                trained as an ablation variant.
  3. Top-k selection loss     : hinge margin pushing the k-th and (k+1)-th
                                order statistics apart => hard selection
                                converges to soft selection.
  4. Importance regularization: per-image z-normalization of scores (kills
                                scale saturation) + gate entropy bonus
                                (kills all-1 / all-0 collapse).
  5. Dynamic token budget      : small MLP on per-image score statistics
                                predicts k over {50, 98, 147, 196}; trained
                                with a DIFFERENTIABLE expected order
                                statistic threshold thr = sum_i p_i s_(k_i);
                                inference uses argmax p_i. Policy compared
                                against fixed budgets on VALIDATION only.

Sequence shortening is REAL: the eval path physically gathers the top-k
tokens and runs the remaining encoder layers on the shortened sequence;
wall-clock latency is measured (calibrate_dtp_v3.py), never assumed.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from research_models import DTPHybrid


class DTPv3Hybrid(DTPHybrid):
    def __init__(self, num_classes: int = 9, d_model: int = 128,
                 nhead: int = 4, num_encoder_layers: int = 3,
                 dim_feedforward: int = 256, grid: int = 14,
                 dropout: float = 0.1, prune_after_layer: int = 1,
                 min_keep: int = 25,
                 budget_choices=(50, 98, 147, 196),
                 total_train_steps: int = 7020, warmup_frac: float = 0.25,
                 anneal_end: float = 0.85, tau_init: float = 1.0,
                 tau_final: float = 0.15, margin: float = 1.0,
                 margin_w: float = 0.1, entropy_w: float = 0.005,
                 use_gumbel: bool = False, gumbel_sigma: float = 0.3,
                 dynamic_budget: bool = True, fixed_eval_k: int = 98):
        super().__init__(num_classes=num_classes, d_model=d_model,
                         nhead=nhead,
                         num_encoder_layers=num_encoder_layers,
                         dim_feedforward=dim_feedforward, grid=grid,
                         dropout=dropout,
                         prune_after_layer=prune_after_layer,
                         k_train_ratio=0.5, tau=0.5, min_keep=min_keep)
        self.budget_choices = list(budget_choices)
        self.n_choices = len(self.budget_choices)
        self.total_train_steps = int(total_train_steps)
        self.warmup_frac = warmup_frac
        self.anneal_end = anneal_end
        self.tau_init, self.tau_final = tau_init, tau_final
        self.margin, self.margin_w = margin, margin_w
        self.entropy_w = entropy_w
        self.use_gumbel = use_gumbel
        self.gumbel_sigma = gumbel_sigma
        self.dynamic_budget = dynamic_budget
        self.fixed_eval_k = fixed_eval_k
        # budget predictor: 4 score-statistics -> choice softmax
        self.budget_mlp = nn.Sequential(
            nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, self.n_choices))
        self.train_steps = 0
        self._aux = None
        self.last_budget_probs = None

    # ---------------------------------------------------------- helpers
    def aux_loss(self):
        return self._aux

    def progress(self):
        if not self.training:
            return 1.0
        return min(1.0, self.train_steps / max(1, self.total_train_steps))

    def _score_stats(self, s, cls):
        """4 per-image statistics feeding the budget predictor."""
        return torch.stack([s.mean(-1), s.max(-1).values, s.std(-1),
                            cls.squeeze(1).norm(dim=-1)], dim=-1)

    def _budget(self, s, cls):
        """Returns (probs, k_per_image_tensor_or_None)."""
        probs = F.softmax(self.budget_mlp(self._score_stats(s, cls)), -1)
        if not self.dynamic_budget:
            return probs, None
        k = torch.tensor([self.budget_choices[i] for i in
                          probs.argmax(-1).tolist()],
                         device=s.device, dtype=torch.long)
        return probs, k

    # ---------------------------------------------------------- pruning
    def _prune(self, x):
        cls, tokens = x[:, :1, :], x[:, 1:, :]
        raw = self.scorer(tokens).squeeze(-1)            # (B, N)
        mu = raw.mean(-1, keepdim=True)
        sd = raw.std(-1, keepdim=True) + 1e-6
        s = (raw - mu) / sd                              # fix 4a: z-norm
        self.last_scores = s.detach()
        N = s.shape[1]

        if self.training:
            self.train_steps += 1
            p = self.progress()
            if p < self.warmup_frac:
                # Phase A: full sequence, backbone warm-up
                self._aux = None
                self.last_retained_tokens = 1 + N
                return torch.cat([cls, tokens], dim=1)

            probs, _ = self._budget(s, cls)
            self.last_budget_probs = probs.detach()
            srt = s.sort(dim=-1, descending=True).values  # order stats
            # fix 5: differentiable EXPECTED order-statistic threshold
            kth = torch.stack([srt[:, k - 1] for k in self.budget_choices],
                             dim=-1)                      # (B, n_choices)
            thr = (probs * kth).sum(-1, keepdim=True)     # (B, 1)

            a = min(1.0, max(0.0, (p - self.warmup_frac)
                             / max(1e-9, self.anneal_end
                                   - self.warmup_frac)))
            tau = self.tau_init + (self.tau_final - self.tau_init) * a

            s_gate = s
            if self.use_gumbel:
                # fix 2: Gumbel-noise stochastic relaxation (ablation)
                u = torch.rand_like(s).clamp(1e-20, 1 - 1e-20)
                g = -torch.log(-torch.log(u))       # Gumbel(0,1), inverse CDF
                s_gate = s + self.gumbel_sigma * g

            gate = torch.sigmoid((s_gate - thr) / tau)   # fix 1: soft top-k
            hard = (s >= thr).float()
            gate_ste = hard + (gate - gate.detach())    # STE
            tokens = tokens * gate_ste.unsqueeze(-1)

            # fix 3: selection margin loss on the k-th order statistic
            margin_terms = []
            for i, k in enumerate(self.budget_choices):
                if k < N:
                    gap = srt[:, k - 1] - srt[:, k]
                    margin_terms.append(
                        F.relu(self.margin - gap) * probs[:, i])
            margin_loss = (torch.stack(margin_terms, -1).sum(-1).mean()
                          if margin_terms else s.new_zeros(()))
            # fix 4b: gate entropy bonus (anti-collapse)
            eps = 1e-6
            ent = -(gate * torch.log(gate + eps)
                    + (1 - gate) * torch.log(1 - gate + eps)).mean()
            self._aux = self.margin_w * margin_loss - self.entropy_w * ent

            self.last_retained_tokens = 1 + N  # training keeps full length
            return torch.cat([cls, tokens], dim=1)

        # ---------------- eval: REAL hard top-k with physical gather ----
        probs, k = self._budget(s, cls)
        self.last_budget_probs = probs.detach()
        if k is None:
            k = torch.full((s.shape[0],), self.fixed_eval_k,
                            device=s.device, dtype=torch.long)
        k = k.clamp(self.min_keep, N)

        if s.shape[0] == 1:
            kk = int(k[0].item())
            idx = torch.topk(s[0], kk, dim=-1).indices.sort().values
            gathered = tokens[0, idx]
            self.last_retained_tokens = 1 + kk
            return torch.cat([cls[0], gathered], dim=0).unsqueeze(0)

        kmax = int(k.max().item())
        idx = torch.topk(s, kmax, dim=-1).indices.sort(dim=-1).values
        gathered = torch.gather(tokens, 1, idx.unsqueeze(-1).expand(
            -1, -1, tokens.shape[-1]))
        valid = (torch.arange(kmax, device=s.device)[None, :] < k[:, None])
        gathered = gathered * valid.unsqueeze(-1)
        self.last_retained_tokens = 1 + kmax
        return torch.cat([cls, gathered], dim=1)


# registry entry used by trainer_p2
def build_dtp_v3(num_classes=9, **kw):
    return DTPv3Hybrid(num_classes=num_classes, **kw)