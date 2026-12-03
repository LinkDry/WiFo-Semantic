"""Small channel-conditioned residuals on the frozen C48 codec bottleneck."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .overnight import VARIANCE
from .stage2_baseband import link


class ChannelAlignment(nn.Module):
    def __init__(self, channels=48, width=64, heads=4, grid=(8, 16)):
        super().__init__()
        self.grid = grid
        self.query = nn.Sequential(nn.LayerNorm(channels), nn.Linear(channels, width))
        self.tone = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.LayerNorm(width))
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.output = nn.Linear(width, 2 * channels)
        self.local = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        nn.init.zeros_(self.local.weight)
        nn.init.zeros_(self.local.bias)

    def forward(self, latent, condition, valid=None):
        if latent.ndim != 4 or condition.ndim != 3 or condition.shape[0] != latent.shape[0] or condition.shape[1] == 0:
            raise ValueError("expected latent [batch,channel,height,width] and condition [batch,tone,3]")
        if valid is not None and (valid.dtype != torch.bool or valid.shape != condition.shape[:2] or not valid.any(dim=1).all()):
            raise ValueError("each image must have one or more valid tone tokens")
        batch, channels, height, width = latent.shape
        grid = tuple(min(dim, maximum) for dim, maximum in zip((height, width), self.grid, strict=True))
        pooled = F.adaptive_avg_pool2d(latent, grid).flatten(2).transpose(1, 2)
        queries = self.query(pooled)
        key_values = self.tone(condition)
        attended = self.attention(queries, key_values, key_values, key_padding_mask=None if valid is None else ~valid,
                                  need_weights=False)[0]
        modulation = self.output(attended + queries).transpose(1, 2).reshape(batch, 2*channels, *grid)
        gain, offset = F.interpolate(modulation.float(), size=(height, width), mode="bilinear", align_corners=False).chunk(2, dim=1)
        return latent.float() + 0.25 * (gain.tanh() * latent.float() + offset.tanh() + self.local(latent).float().tanh())


class CodecAlignment(nn.Module):
    def __init__(self):
        super().__init__()
        self.tx = ChannelAlignment()
        self.rx = ChannelAlignment()

    def encode(self, latent, tokens):
        return self.tx(latent, tokens).clamp(-1, 1)

    def decode(self, received, tokens):
        return self.rx(received, tokens)


def snr_tokens(predicted, device):
    if predicted.ndim != 3 or predicted.shape[1] == 0:
        raise ValueError("expected predicted CSI [batch,tone,transmit antenna]")
    quality = 10*np.log10(np.maximum(np.sum(abs(predicted)**2, axis=-1) / VARIANCE, 1e-10))
    relative = quality - quality.mean(axis=1, keepdims=True)
    coord = np.linspace(-1, 1, predicted.shape[1], dtype=np.float32) if predicted.shape[1]>1 else np.zeros(1, np.float32)
    features = np.stack((np.clip(quality, -20, 60)/20, np.clip(relative, -30, 30)/15,
                         np.broadcast_to(coord, quality.shape)), axis=-1)
    return torch.as_tensor(features, dtype=torch.float32, device=device)


class _StraightThrough(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sent, hard_received):
        return hard_received

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


def hard_link_ste(sent, actual, predicted, noise, mapping):
    features = sent.detach().float().flatten(1).cpu().numpy()
    received = link(features, actual, predicted, noise, mapping=mapping).received
    hard = torch.as_tensor(received.reshape(sent.shape), device=sent.device, dtype=sent.dtype)
    return _StraightThrough.apply(sent, hard)
