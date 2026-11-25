from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CCDFOutput(NamedTuple):
    delta: Tensor          # W_Delta[D_1; ...; D_K], added to the fused feature: F = F_0 + delta (Eq. 9)
    class_logits: Tensor   # z^c [B, K, h, w]
    contrast: Tensor       # D [B, N, K, width]


def relation_rows(q, temperature):
    """A^m: cosine similarity between positions, the position itself excluded, softmax over the others."""
    q = F.normalize(q.float(), dim=-1, eps=1e-6)
    scores = torch.bmm(q, q.transpose(1, 2)) / temperature
    diagonal = torch.eye(q.shape[1], device=q.device, dtype=torch.bool)[None]
    return scores.masked_fill(diagonal, -torch.inf).softmax(-1)


def class_mode_contexts(affinity, mode_prob, within_class_mode, values, eps=1e-6):
    """C_ik in Eq. (7): relation-weighted, class-assigned average of the centred values v_bar, mixed over modes by gamma."""
    b, n, k, m = mode_prob.shape
    d = values.shape[-1]
    centered = values - values.mean(1, keepdim=True)
    assignment = mode_prob.reshape(b, n, k * m)
    mass = torch.bmm(affinity, assignment)
    weighted = (assignment[..., None] * centered[:, :, None, :]).reshape(b, n, k * m * d)
    numerator = torch.bmm(affinity, weighted).reshape(b, n, k * m, d)
    mode_context = (numerator / mass.clamp_min(eps)[..., None]).reshape(b, n, k, m, d)
    return (within_class_mode[..., None] * mode_context).sum(-2)


def competitive_contexts(context, class_logits):
    """D_ik in Eq. (8): C_ik minus the context of the competing classes, weighted by softmax of z^c over t != k."""
    k = class_logits.shape[-1]
    scores = class_logits.unsqueeze(-2).expand(*class_logits.shape[:-1], k, k)
    diagonal = torch.eye(k, device=scores.device, dtype=torch.bool)
    rival_weight = scores.masked_fill(diagonal, -torch.inf).softmax(-1)
    rivals = torch.einsum('bnck,bnkd->bncd', rival_weight, context)
    return context - rivals


class CCDF(nn.Module):
    """Class-Context Difference Fusion on the two stride-32 features F_o and F_s (Sec. 3.3, Fig. 5(a)).

    Position relation: A = (A^o + A^s) / 2. Feature content: v from the concatenated features, centred over positions.
    Class information: R = 3 prototypes mu_kr per class, matched with temperature tau_p = 0.2 and mode prior pi (Eq. 6),
    giving z^c (log-sum-exp over modes), a (softmax over all K x R) and gamma (softmax within each class).
    The zero-initialised W_Delta writes the class differences back. F_0, the scale adapter's weighted sum of F_o and
    F_s, is formed outside this module."""

    def __init__(self, channels=1024, width=32, num_classes=7, modes=3, temperature=0.2, prototype_temperature=0.2):
        super().__init__()
        self.classes, self.modes = num_classes, modes
        self.temperature, self.prototype_temperature = temperature, prototype_temperature
        self.norm = nn.LayerNorm(channels)
        self.relation = nn.Linear(channels, width, bias=False)
        self.semantic = nn.Linear(2 * channels, width, bias=False)
        self.value = nn.Linear(2 * channels, width, bias=False)
        self.prototypes = nn.Parameter(torch.randn(num_classes, modes, width) * 0.02)
        self.mode_logprior = nn.Parameter(torch.zeros(num_classes, modes))
        self.write = nn.Linear(num_classes * width, channels, bias=False)
        nn.init.zeros_(self.write.weight)

    def forward(self, fo, fs):
        no = self.norm(fo.flatten(2).transpose(1, 2))
        ns = self.norm(fs.flatten(2).transpose(1, 2))
        packed = torch.cat((no, ns), -1)
        embedding = self.semantic(packed)
        values = self.value(packed)
        b, n, _ = embedding.shape
        with torch.autocast(device_type=fo.device.type, enabled=False):
            ao = relation_rows(self.relation(no), self.temperature)
            ass = relation_rows(self.relation(ns), self.temperature)
            embedding = F.normalize(embedding.float(), dim=-1, eps=1e-6)
            mu = F.normalize(self.prototypes.float(), dim=-1, eps=1e-6)
            prior = self.mode_logprior.float().log_softmax(-1)
            scores = torch.einsum('bnd,kmd->bnkm', embedding, mu) / self.prototype_temperature + prior[None, None]
            class_logits = scores.logsumexp(-1)
            mode_prob = scores.flatten(-2).softmax(-1).reshape(b, n, self.classes, self.modes)
            affinity = (ao + ass) * 0.5
            contexts = class_mode_contexts(affinity, mode_prob, scores.softmax(-1), values.float())
            contrast = competitive_contexts(contexts, class_logits)
        delta = self.write(contrast.flatten(-2).to(packed.dtype)).to(fo.dtype).transpose(1, 2).reshape_as(fo)
        class_map = class_logits.transpose(1, 2).reshape(b, self.classes, *fo.shape[-2:])
        return CCDFOutput(delta, class_map, contrast)
