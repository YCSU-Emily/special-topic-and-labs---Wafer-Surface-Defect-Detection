"""
style_aug.py — Phase 3-D1: Fourier low-frequency amplitude jitter
(style augmentation) as a domain-generalization training transform.

Rationale: illumination/optics/sensor "style" differences act primarily
on the LOW-frequency amplitude of the image spectrum; high-frequency
structure (defect shape/texture) carries the class signal. Randomly
perturbing only the low-frequency amplitude forces the model to rely on
structure rather than style — a cheap, target-domain-free proxy for
style augmentation (FixStyle-style pairing needs a real target domain,
which Priority 4 established is unavailable; see
phase3/reports/domain_dataset_search_zh_TW.md).

Mechanics (per image, prob p):
  F  = rfft2(x)                      # (3,H,Wf) complex
  s  = exp(sigma * u * mask)        # u ~ N(0,1) per (channel, bin),
                                    # sigma ~ U[0, sigma_max],
                                    # mask = 1 for radial freq distance
                                    # from DC <= band * H, else 0
  x' = irfft2(F * s, n=H).clamp(0,1)
Phase is preserved; only low-frequency amplitude is jittered.

NOTE: applied to TENSORS (after ToTensor, input in [0,1]) — appended
AFTER the A-cycle augmentation chain (rotation, contrast jitter) so the
D1 recipe = ms_nose_rot_caug recipe + style jitter, nothing else changes.
"""
import torch


class StyleAmpJitter:
    def __init__(self, sigma_max=0.3, band=0.25, p=0.5):
        self.sigma_max = sigma_max
        self.band = band
        self.p = p
        self._mask_cache = {}

    def _lowpass_mask(self, H, Wf, device, dtype):
        key = (H, Wf)
        if key not in self._mask_cache:
            fy = torch.arange(H, dtype=torch.float32)
            fy = torch.where(fy <= H / 2, fy, fy - H)      # wrap negative
            fx = torch.arange(Wf, dtype=torch.float32)
            d = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
            # (1,H,Wf) — 3D so it broadcasts with u (3,H,Wf) WITHOUT
            # adding a batch dim (a (1,1,H,Wf) mask would silently make
            # the output 4D — caught by unit test before D1 rerun)
            mask = (d <= self.band * H).to(dtype)[None]
            self._mask_cache[key] = mask.to(device)
        return self._mask_cache[key]

    def __call__(self, x):
        """x: (3,H,W) float tensor in [0,1]. Torch RNG only (worker-seeded,
        reproducible under common.set_seed)."""
        if torch.rand(1).item() > self.p:
            return x
        sigma = float(torch.rand(1)) * self.sigma_max
        if sigma <= 0:
            return x
        H, W = x.shape[-2], x.shape[-1]
        Fc = torch.fft.rfft2(x)
        Wf = Fc.shape[-1]
        mask = self._lowpass_mask(H, Wf, x.device, x.dtype)
        u = torch.randn(Fc.shape, device=x.device, dtype=x.dtype)
        s = torch.exp(sigma * u * mask)
        xh = torch.fft.irfft2(Fc * s, s=(H, W))
        return xh.clamp(0, 1)

    def __repr__(self):
        return (f"StyleAmpJitter(sigma_max={self.sigma_max}, "
                f"band={self.band}, p={self.p})")