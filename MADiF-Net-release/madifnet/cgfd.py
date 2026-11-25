import torch
from torch import nn
from torch.nn import functional as F


def resample(low, offset):
    """Bilinearly samples a stride-16 map on the stride-4 grid shifted by `offset` (in stride-16 cells)."""
    h, w = offset.shape[-2:]
    low_h, low_w = low.shape[-2:]
    y = (torch.arange(h, device=low.device, dtype=low.dtype) + 0.5) * (2.0 / h) - 1.0
    x = (torch.arange(w, device=low.device, dtype=low.dtype) + 0.5) * (2.0 / w) - 1.0
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    base = torch.stack((xx, yy), -1)[None]
    scale = low.new_tensor((2.0 / low_w, 2.0 / low_h))
    grid = base + offset.permute(0, 2, 3, 1) * scale
    return F.grid_sample(low, grid, mode='bilinear', padding_mode='border', align_corners=False)


class PriorGuidedAlignment(nn.Module):
    """f_align,m in Eq. (10): predicts a spatial offset from the deep feature and the prior of the same modality,
    then resamples the deep feature bilinearly. The last layer is zero-initialised, so training starts without shift."""

    def __init__(self, width=64, hidden=32, max_shift=0.5):
        super().__init__()
        self.max_shift = max_shift
        self.offset = nn.Sequential(
            nn.Conv2d(2 * width, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, 2, 1),
        )
        nn.init.zeros_(self.offset[-1].weight)
        nn.init.zeros_(self.offset[-1].bias)

    def forward(self, low, prior):
        up = F.interpolate(low, scale_factor=4, mode='bilinear', align_corners=False)
        shift = self.max_shift * self.offset(torch.cat((up, prior), 1)).tanh()
        return resample(low, shift)


class CGFD(nn.Module):
    """Class-Guided Fine-scale Discrimination (Sec. 3.4, Fig. 5(b)).

    Pixel branch: T_m and P_m^(4) are projected to the same width, T_m is aligned by its own prior (Eq. 10), and the four
    maps are fused into the pixel embedding E. Query branch: the class condition C = (mu, z^c, D, pi) from CCDF gives
    D_bar_k (Eq. 11) and the queries q_kr (Eq. 12). Query-pixel matching gives S (Eq. 13), and Z = Z_base + alpha Up(S)
    (Eq. 14).
    """

    def __init__(self, prior_width=32, token_channels=1024, ccdf_width=32, pixel_width=64):
        super().__init__()
        self.pixel_o = nn.Conv2d(prior_width, pixel_width, 1, bias=False)
        self.pixel_s = nn.Conv2d(prior_width, pixel_width, 1, bias=False)
        self.semantic_o = nn.Conv2d(token_channels, pixel_width, 1, bias=False)
        self.semantic_s = nn.Conv2d(token_channels, pixel_width, 1, bias=False)
        self.alignment = nn.ModuleList([PriorGuidedAlignment(pixel_width) for _ in range(2)])
        self.pixel_fuse = nn.Sequential(nn.Conv2d(4 * pixel_width, pixel_width, 3, padding=1), nn.GELU(),
                                        nn.Conv2d(pixel_width, pixel_width, 1))
        self.proto_proj = nn.Linear(ccdf_width, pixel_width, bias=False)
        self.context_proj = nn.Linear(ccdf_width, pixel_width, bias=False)
        self.query_fuse = nn.Linear(2 * pixel_width, pixel_width)          # g_q in Eq. (12)
        self.logit_scale = nn.Parameter(torch.tensor(0.0))                 # log kappa in Eq. (13)
        self.write_gain = nn.Parameter(torch.tensor(0.0))                  # alpha in Eq. (14), zero-initialised

    def query(self, contrast, class_logits, prototypes):
        """q_kr from mu_kr and D_bar_k (Eqs. 11-12). The class condition is detached."""
        b = contrast.shape[0]
        mode_emb = self.proto_proj(F.normalize(prototypes.detach().float(), dim=-1))[None].expand(b, -1, -1, -1)
        probs = class_logits.detach().float().softmax(1).flatten(2).transpose(1, 2)           # p^c_ik
        pooled = (contrast.detach().float() * probs[..., None]).sum(1) / probs.sum(1).clamp_min(1e-6)[..., None]
        context = self.context_proj(F.normalize(pooled, dim=-1))[:, :, None].expand_as(mode_emb)
        return F.normalize(self.query_fuse(torch.cat((mode_emb, context), -1)), dim=-1)

    def pixels(self, prior_o, prior_s, tokens_o, tokens_s):
        """Pixel embedding E on the stride-4 grid (before L2 normalisation)."""
        po, ps = self.pixel_o(prior_o), self.pixel_s(prior_s)
        ao = self.alignment[0](self.semantic_o(tokens_o), po)
        as_ = self.alignment[1](self.semantic_s(tokens_s), ps)
        return self.pixel_fuse(torch.cat((po, ps, ao, as_), 1))

    def forward(self, base, prior_o, prior_s, tokens_o, tokens_s, ccdf, prototypes, mode_logprior):
        """base: Z_base [B, K, H, W]; prior_m: P_m^(4); tokens_m: T_m; ccdf: CCDFOutput. Returns Z."""
        query = self.query(ccdf.contrast, ccdf.class_logits, prototypes)
        unit = F.normalize(self.pixels(prior_o, prior_s, tokens_o, tokens_s), dim=1)
        prior = mode_logprior.detach().float().log_softmax(-1)                               # log pi_kr
        similarity = torch.einsum('bkme,behw->bkmhw', query, unit)
        score = torch.logsumexp(similarity * self.logit_scale.exp() + prior[None, :, :, None, None], dim=2)
        return base + self.write_gain * F.interpolate(score, size=base.shape[-2:], mode='bilinear',
                                                      align_corners=False)
