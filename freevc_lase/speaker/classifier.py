"""Speaker classification head: a 3-layer projection + AAM-Softmax (ArcFace).

Used by stage1_exp2. Structure (per request):
    g (gin_channels) -> Linear(hidden) -> Linear(hidden) -> AAM-Softmax(hidden -> num_speakers)
i.e. two hidden 256-d layers followed by the additive-angular-margin output layer.

AAM-Softmax (ArcFace, Deng et al. 2019) replaces plain softmax: features and
class weights are L2-normalized, an additive angular margin ``m`` is applied to
the target-class angle, and logits are scaled by ``s`` before cross-entropy.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AAMSoftmax(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_classes: int,
        margin: float = 0.2,
        scale: float = 30.0,
        easy_margin: bool = False,
    ) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embed_dim))
        nn.init.xavier_normal_(self.weight)
        self.margin = margin
        self.scale = scale
        self.easy_margin = easy_margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def forward(self, x: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """x: [B, embed_dim], label: [B] -> margin-adjusted scaled logits [B, num_classes].

        Feed the returned logits to cross-entropy. At inference (no margin) use
        ``cosine`` directly via :meth:`logits`.
        """
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        sine = torch.sqrt((1.0 - cosine.pow(2)).clamp(min=1e-9))
        phi = cosine * self.cos_m - sine * self.sin_m  # cos(theta + m)
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1.0)
        output = one_hot * phi + (1.0 - one_hot) * cosine
        return output * self.scale

    @torch.no_grad()
    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Margin-free scaled cosine logits for evaluation."""
        cosine = F.linear(F.normalize(x), F.normalize(self.weight))
        return cosine * self.scale


class SpeakerClassifier(nn.Module):
    def __init__(
        self,
        embed_dim: int = 256,
        num_classes: int = 1000,
        hidden_dim: int = 256,
        num_hidden_layers: int = 2,
        margin: float = 0.2,
        scale: float = 30.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layers = []
        in_dim = embed_dim
        for _ in range(num_hidden_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)
        self.aam = AAMSoftmax(in_dim, num_classes, margin=margin, scale=scale)

    def forward(self, x: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        """x: [B, embed_dim], label: [B] -> logits [B, num_classes] (feed to cross-entropy)."""
        return self.aam(self.mlp(x), label)
