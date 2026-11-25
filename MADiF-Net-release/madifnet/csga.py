import torch
from torch import nn
from torch.nn import functional as F


def split_bands(x):
    """Eq. (2): [B, C, H, W] -> [B, 3, C, H, W], low / mid / high bands with r = max(|f_y|, |f_x|)
    split at 1/8 and 1/4; the inverse transform keeps the real part."""
    fy = torch.fft.fftfreq(x.shape[-2], device=x.device).abs()
    fx = torch.fft.fftfreq(x.shape[-1], device=x.device).abs()
    radius = torch.maximum(fy[:, None], fx[None, :])
    masks = torch.stack((radius < 0.125, (radius >= 0.125) & (radius < 0.25), radius >= 0.25))
    spectrum = torch.fft.fft2(x.float(), norm='ortho')
    return torch.fft.ifft2(spectrum[:, None] * masks[None, :, None], norm='ortho').real.to(x.dtype)


def band_fractions(bands):
    """[B, 3, C, H, W] -> [B, 3, H, W]: energy share of each band in a 3x3 neighbourhood."""
    energy = F.avg_pool2d(bands.square().mean(2), 3, stride=1, padding=1, count_include_pad=False)
    return energy / (energy.sum(1, keepdim=True) + 1e-6)


def relative(a, b):
    return (a - b) / (a + b + 1e-6)


class ModalitySelector(nn.Module):
    """Per-modality parts of CSGA: U_m^l (LayerNorm + 1x1 + GELU), V_m (1x1 + GELU), the three dilated depthwise
    candidates, the selector g_m shared across layers (Eq. 3) and the zero-initialised write-back W_m^l (Eq. 4)."""

    def __init__(self, channels, prior_width, width, hidden, depths):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(depths)])
        self.current = nn.Conv2d(channels, width, 1)
        self.prior = nn.Conv2d(prior_width, width, 1)
        self.fields = nn.ModuleList([
            nn.Conv2d(width, width, 3, padding=d, dilation=d, groups=width) for d in (1, 2, 3)
        ])
        self.gate = nn.Sequential(
            nn.Conv2d(2 * width + 18 + depths, hidden, 1), nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden), nn.GELU(),
            nn.Conv2d(hidden, 6, 1),
        )
        self.writes = nn.ModuleList([nn.Conv2d(width, channels, 1, bias=False) for _ in range(depths)])
        for write in self.writes:
            nn.init.zeros_(write.weight)

    def describe(self, tokens, index):
        normed = self.norms[index](tokens.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        return F.gelu(self.current(normed))


class StatisticGuidedSelection(nn.Module):
    """Candidate construction and cross-modal guided selection (Sec. 3.2, Eqs. 2-4).

    Six candidates per position: three frequency bands of V_m and three dilated views of U_m^l. The condition c_m^l
    holds the band shares of the prior and the encoder feature of both modalities and their relative differences;
    it is computed without gradient, so the other modality enters only through these statistics."""

    def __init__(self, channels, prior_width, width, hidden, depths):
        super().__init__()
        self.depths = tuple(depths)
        self.modalities = nn.ModuleList([
            ModalitySelector(channels, prior_width, width, hidden, len(self.depths)) for _ in range(2)
        ])

    def prepare(self, prior_optical, prior_sar):
        prepared = []
        for selector, prior in zip(self.modalities, (prior_optical, prior_sar)):
            p = F.gelu(selector.prior(prior))
            bands = split_bands(p)
            prepared.append((p, bands, band_fractions(bands.detach())))
        return prepared

    def forward(self, depth, optical, sar, prepared):
        index = self.depths.index(depth)
        maps = (optical, sar)
        current = [s.describe(x, index) for s, x in zip(self.modalities, maps)]
        token_fraction = [band_fractions(split_bands(u.detach())) for u in current]
        b, _, h, w = optical.shape
        code = torch.zeros(b, len(self.depths), h, w, device=optical.device, dtype=optical.dtype)
        code[:, index] = 1
        out = []
        for m in range(2):
            selector, other = self.modalities[m], 1 - m
            p, bands, prior_fraction = prepared[m]
            condition = torch.cat((
                prior_fraction, token_fraction[m], prepared[other][2], token_fraction[other],
                relative(prior_fraction, token_fraction[m]), relative(token_fraction[other], token_fraction[m]),
            ), 1)
            fields = torch.stack([F.gelu(conv(current[m])) for conv in selector.fields], 1)
            candidates = torch.cat((bands, fields), 1)
            weights = selector.gate(torch.cat((current[m], p, condition, code), 1)).softmax(1)
            selected = (weights[:, :, None] * candidates).sum(1)
            out.append(maps[m] + selector.writes[index](selected))
        return out[0], out[1]


class CrossModalExchange(nn.Module):
    """Cross-modal feature exchange at layers 12 and 18 (Eq. 5).

    128-channel descriptors U_m,ex; the joint gate gives beta_o, beta_s (softmax over the two modalities); the
    zero-initialised W_m,ex writes the other modality into the current one. The auxiliary classifiers on the two
    descriptors are supervised by L_branch, and the gate by L_rel (Sec. 3.5)."""

    def __init__(self, channels, num_classes, width=128):
        super().__init__()
        self.norms = nn.ModuleList([nn.LayerNorm(channels) for _ in range(2)])
        self.projects = nn.ModuleList([nn.Conv2d(channels, width, 1) for _ in range(2)])
        self.gate = nn.Sequential(nn.Conv2d(2 * width, width, 1), nn.GELU(), nn.Conv2d(width, 2, 1))
        self.writes = nn.ModuleList([nn.Conv2d(width, channels, 1, bias=False) for _ in range(2)])
        for write in self.writes:
            nn.init.zeros_(write.weight)
        self.heads = nn.ModuleList([nn.Conv2d(width, num_classes, 1) for _ in range(2)])

    def forward(self, optical, sar):
        maps = (optical, sar)
        descriptors = [F.gelu(project(norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)))
                       for x, norm, project in zip(maps, self.norms, self.projects)]
        gate = self.gate(torch.cat(descriptors, dim=1))
        weights = gate.softmax(1)
        exchanged = tuple(x + self.writes[m](descriptors[1 - m]) * weights[:, 1 - m:2 - m]
                          for m, x in enumerate(maps))
        aux = dict(optical=self.heads[0](descriptors[0]), sar=self.heads[1](descriptors[1]), gate=gate)
        return exchanged, aux


class CSGA(nn.Module):
    """Cross-modal Statistics-Guided Adaptation inside the frozen encoder (Sec. 3.2, Fig. 4).

    Depths are 0-based block indices: (5, 11, 17, 23) are layers 6, 12, 18 and 24, and (11, 17) are layers 12 and 18."""

    def __init__(self, channels=1024, num_classes=7, prior_width=32, width=32, hidden=32,
                 select_depths=(5, 11, 17, 23), exchange_depths=(11, 17), exchange_width=128):
        super().__init__()
        self.select = StatisticGuidedSelection(channels, prior_width, width, hidden, select_depths)
        self.exchange = nn.ModuleDict({str(d): CrossModalExchange(channels, num_classes, exchange_width)
                                       for d in exchange_depths})
        self.depths = set(select_depths) | set(exchange_depths)

    def applies_to(self, depth):
        return depth in self.depths

    def prepare(self, prior_optical, prior_sar):
        return dict(prepared=self.select.prepare(prior_optical, prior_sar), aux={})

    def forward(self, depth, optical, sar, state):
        if depth in self.select.depths:
            optical, sar = self.select(depth, optical, sar, state['prepared'])
        if str(depth) in self.exchange:
            (optical, sar), aux = self.exchange[str(depth)](optical, sar)
            state['aux'][depth] = aux
        return optical, sar
