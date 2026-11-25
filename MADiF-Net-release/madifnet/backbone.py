import os
import sys

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def load_dinov3(name, weights, repo='facebookresearch/dinov3'):
    if os.path.isdir(repo):
        sys.path.insert(0, os.path.abspath(repo))
        from dinov3.hub import backbones
        backbone = getattr(backbones, name)(pretrained=False, weights=weights)
    else:
        backbone = torch.hub.load(repo, name, source='github', trust_repo=True, pretrained=False, weights=weights)
    if weights:
        state = torch.load(weights, map_location='cpu', weights_only=True)
        backbone.load_state_dict(state, strict=True)
    backbone.requires_grad_(False)
    return backbone


class DualStreamEncoder(nn.Module):
    """Runs both modalities through one frozen DINOv3 and lets an adapter rewrite the patch tokens after selected blocks."""

    def __init__(self, backbone, grad_checkpointing=True):
        super().__init__()
        self.backbone = backbone
        self.grad_checkpointing = grad_checkpointing
        self.embed_dim = backbone.embed_dim
        self.prefix = 1 + backbone.n_storage_tokens

    def _block(self, block, x, rope):
        if self.grad_checkpointing and x.requires_grad:
            return checkpoint(block, x, rope, use_reentrant=False)
        return block(x, rope)

    def forward(self, optical, sar, adapter, adapter_state):
        vit = self.backbone
        tokens = []
        for image in (optical, sar):
            x, (h, w) = vit.prepare_tokens_with_masks(image)
            tokens.append(x)
        p = self.prefix
        for index, block in enumerate(vit.blocks):
            tokens = [self._block(block, x, vit.rope_embed(H=h, W=w)) for x in tokens]
            if adapter.applies_to(index):
                maps = [x[:, p:].transpose(1, 2).reshape(x.shape[0], -1, h, w) for x in tokens]
                maps = adapter(index, maps[0], maps[1], adapter_state)
                tokens = [torch.cat((x[:, :p], y.flatten(2).transpose(1, 2)), 1) for x, y in zip(tokens, maps)]
        return [vit.norm(x[:, p:]).transpose(1, 2).reshape(x.shape[0], -1, h, w) for x in tokens]
