"""
dtp_v31.py — Task 4 iteration 2: DTP v3.1, repairing the v3 collapse.

EVIDENCE for the v3 failure (phase2/results/dtp_v3_history.csv):
  epochs 1-5 (warmup, gate=ones): val 0.870 -> 0.886 (backbone learns);
  epoch 6 (annealing starts, HARD STE forward + random budget predictor
  + margin loss on tiny gaps): val 0.342, train acc 0.314 — immediate
  collapse; epochs 6-20 never recover (oscillate 0.11-0.69, two
  divergence spikes). The Gumbel ablation collapsed identically
  (val 0.11-0.24 by epoch 8) => cause is the annealing-phase design,
  not the noise.

Root causes:
  (1) during warmup the scorer received ZERO gradient (gate=ones means
      its output is unused), so hard top-k pruning began with a RANDOM
      scorer — the exact v1 failure mode (destroy evidence before the
      scorer can rank);
  (2) the budget predictor was randomly initialised -> thr was a random
      mixture of order statistics;
  (3) the margin loss fired at full weight while adjacent order-stat
      gaps were tiny at init -> large distorting gradients.

v3.1 fixes:
  (1) Phase A (p < warmup_frac): v2-style SOFT multiplicative gate
      sigmoid(s/tau_warm) — smooth, scorer gets gradient from epoch 1,
      no evidence destroyed (v2 proved this reaches val 0.9886);
  (2) Phase B/C: SOFT->HARD ramp. Forward gate = alpha*hard +
      (1-alpha)*soft with STE residual so gradients ALWAYS flow through
      the soft path; alpha ramps 0->1 across annealing. tau anneals
      1.0 -> 0.3 (never fully crisp during the transition);
  (3) budget predictor initialised to keep-all (bias favours k=196) and
      driven by a small sparsity prior on E[k] so it only tightens
      when accuracy allows;
  (4) margin loss weight ramps with alpha (inactive while soft).

Eval path unchanged: real hard top-k gather, dynamic or fixed budget.
"""
import torch
import torch.nn.functional as F

from dtp_v3 import DTPv3Hybrid


class DTPv31Hybrid(DTPv3Hybrid):
    def __init__(self, *args, tau_warm: float = 1.0,
                 budget_prior_w: float = 0.005, **kwargs):
        super().__init__(*args, **kwargs)
        self.tau_warm = tau_warm
        self.budget_prior_w = budget_prior_w
        # keep-all init: softmax biases favour the largest budget
        with torch.no_grad():
            last = self.budget_mlp[-1]
            last.bias.copy_(torch.tensor(
                [-4.0, -2.0, 0.0, 3.0][:self.n_choices]))

    def _prune(self, x):
        cls, tokens = x[:, :1, :], x[:, 1:, :]
        raw = self.scorer(tokens).squeeze(-1)            # (B, N)
        mu = raw.mean(-1, keepdim=True)
        sd = raw.std(-1, keepdim=True) + 1e-6
        s = (raw - mu) / sd
        self.last_scores = s.detach()
        N = s.shape[1]

        if self.training:
            self.train_steps += 1
            p = self.progress()
            if p < self.warmup_frac:
                # Phase A: v2-style soft multiplicative gate (safe,
                # scorer gets gradient from step 1)
                gate = torch.sigmoid(s / self.tau_warm)
                tokens = tokens * gate.unsqueeze(-1)
                self._aux = None
                self.last_retained_tokens = 1 + N
                return torch.cat([cls, tokens], dim=1)

            # Phase B/C: soft->hard ramp
            probs, _ = self._budget(s, cls)
            self.last_budget_probs = probs.detach()
            srt = s.sort(dim=-1, descending=True).values
            kth = torch.stack([srt[:, kk - 1]
                                for kk in self.budget_choices], dim=-1)
            thr = (probs * kth).sum(-1, keepdim=True)     # (B, 1)

            a_anneal = min(1.0, max(0.0, (p - self.warmup_frac)
                                    / max(1e-9, self.anneal_end
                                          - self.warmup_frac)))
            tau = 1.0 + (0.3 - 1.0) * a_anneal           # 1.0 -> 0.3
            alpha = a_anneal                             # soft->hard ramp

            s_gate = s
            if self.use_gumbel:
                u = torch.rand_like(s).clamp(1e-20, 1 - 1e-20)
                g = -torch.log(-torch.log(u))
                s_gate = s + self.gumbel_sigma * g

            soft = torch.sigmoid((s_gate - thr) / tau)
            hard = (s >= thr).float().detach()
            # forward = alpha*hard + (1-alpha)*soft; gradient always via soft
            gate = (alpha * hard + (1 - alpha) * soft
                    + alpha * (soft - soft.detach()))
            tokens = tokens * gate.unsqueeze(-1)

            # margin loss, ramped with alpha (fix 4)
            margin_terms = []
            for i, kk in enumerate(self.budget_choices):
                if kk < N:
                    gap = srt[:, kk - 1] - srt[:, kk]
                    margin_terms.append(
                        F.relu(self.margin - gap) * probs[:, i])
            margin_loss = (torch.stack(margin_terms, -1).sum(-1).mean()
                          if margin_terms else s.new_zeros(()))
            eps = 1e-6
            ent = -(soft * torch.log(soft + eps)
                    + (1 - soft) * torch.log(1 - soft + eps)).mean()
            # budget sparsity prior: small pressure toward fewer tokens
            budget_prior = (probs * torch.tensor(
                self.budget_choices, device=s.device, dtype=s.dtype)
            ).sum(-1).mean() / 196.0
            self._aux = (self.margin_w * alpha * margin_loss
                        - self.entropy_w * ent
                        + self.budget_prior_w * budget_prior)

            self.last_retained_tokens = 1 + N
            return torch.cat([cls, tokens], dim=1)

        # ---- eval: identical to v3 (real hard top-k gather) ----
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