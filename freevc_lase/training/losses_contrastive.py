"""Supervised contrastive (SupCon) loss + MoCo-style key queue for stage 2.

Queries (online adapter, with gradient) are pulled toward same-speaker keys
(momentum adapter + queue, no gradient) and away from different-speaker keys.
This realizes language-agnostic speaker embeddings: synthetic cross-lingual
voice-converted samples and real utterances of the same speaker are positives
regardless of language.
"""

import copy
from typing import Tuple

import torch
import torch.nn as nn


def supcon_loss(
    query: torch.Tensor,
    query_labels: torch.Tensor,
    keys: torch.Tensor,
    key_labels: torch.Tensor,
    temperature: float = 0.07,
    eps: float = 1e-8,
) -> torch.Tensor:
    """SupCon (L_out). query/keys are expected L2-normalized.

    query: [Q, D], query_labels: [Q]
    keys:  [K, D], key_labels:  [K]   (the contrast set: momentum batch + queue)
    """
    logits = (query @ keys.t()) / temperature                      # [Q, K]
    logits = logits - logits.max(dim=1, keepdim=True).values.detach()
    exp_logits = torch.exp(logits)
    denom = exp_logits.sum(dim=1, keepdim=True)                    # over all keys
    log_prob = logits - torch.log(denom + eps)

    pos_mask = (query_labels.unsqueeze(1) == key_labels.unsqueeze(0)).float()  # [Q, K]
    pos_count = pos_mask.sum(dim=1)
    per_query = -(log_prob * pos_mask).sum(dim=1) / pos_count.clamp(min=1.0)

    valid = pos_count > 0
    if valid.sum() == 0:
        return query.new_tensor(0.0)
    return per_query[valid].mean()


class MoCoQueue:
    """FIFO queue of (embedding, label) pairs used as extra SupCon negatives."""

    def __init__(self, dim: int, size: int, device: torch.device) -> None:
        self.dim = dim
        self.size = size
        self.device = device
        self.feats = torch.zeros(size, dim, device=device)
        self.labels = torch.full((size,), -1, dtype=torch.long, device=device)
        self.ptr = 0
        self.filled = 0

    @torch.no_grad()
    def enqueue(self, feats: torch.Tensor, labels: torch.Tensor) -> None:
        n = feats.size(0)
        if n == 0:
            return
        feats = feats.detach()
        labels = labels.detach()
        for i in range(n):
            self.feats[self.ptr] = feats[i]
            self.labels[self.ptr] = labels[i]
            self.ptr = (self.ptr + 1) % self.size
            self.filled = min(self.filled + 1, self.size)

    @torch.no_grad()
    def get(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.filled < self.size:
            return self.feats[: self.filled], self.labels[: self.filled]
        return self.feats, self.labels


class MomentumModule:
    """EMA copy of a module (the adapter). Provides no-grad key embeddings."""

    def __init__(self, module: nn.Module, momentum: float = 0.999) -> None:
        self.module = copy.deepcopy(module)
        self.module.requires_grad_(False)
        self.module.eval()
        self.momentum = momentum

    @torch.no_grad()
    def update(self, online: nn.Module) -> None:
        m = self.momentum
        for ep, op in zip(self.module.parameters(), online.parameters()):
            ep.mul_(m).add_(op.detach(), alpha=1.0 - m)
        for eb, ob in zip(self.module.buffers(), online.buffers()):
            eb.copy_(ob)

    def to(self, device):
        self.module.to(device)
        return self
