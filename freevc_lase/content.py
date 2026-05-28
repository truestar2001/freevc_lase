"""WavLM content extractor (frozen), matching FreeVC's ``utils.get_content``.

FreeVC precomputes WavLM features offline (optionally with SR augmentation). Here
we provide an on-the-fly frozen extractor so the pipeline is runnable without a
separate preprocessing pass. The SR (spectrogram-resize) augmentation that FreeVC
uses for content/speaker disentanglement requires a vocoder and is done offline;
``sr_time_perturb`` below is a lightweight on-the-fly *approximation* (time-domain
resample) and is NOT identical to the paper's SR. For faithful SR, precompute
features with the FreeVC preprocessing and load them instead.
"""

import random
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .wavlm import WavLM, WavLMConfig


class WavLMContent(nn.Module):
    def __init__(self, ckpt_path: str):
        super().__init__()
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        self.cfg = WavLMConfig(checkpoint["cfg"])
        self.model = WavLM(self.cfg)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.model.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.model.eval()
        return self

    @torch.no_grad()
    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] (16 kHz, [-1, 1]) -> content [B, 1024, T']."""
        c = self.model.extract_features(wav)[0]  # [B, T', 1024]
        return c.transpose(1, 2)  # [B, 1024, T']


def sr_time_perturb(
    wav: torch.Tensor,
    sample_rate: int = 16000,
    min_ratio: float = 0.85,
    max_ratio: float = 1.15,
) -> torch.Tensor:
    """Lightweight on-the-fly speaking-rate-ish perturbation by resampling.

    Approximation of FreeVC's offline SR augmentation. Operates per-sample on a
    [B, T] batch and pads/crops back to the original length.
    """
    import torchaudio.functional as AF

    out = torch.zeros_like(wav)
    for i in range(wav.size(0)):
        ratio = random.uniform(min_ratio, max_ratio)
        new_sr = int(round(sample_rate * ratio))
        x = AF.resample(wav[i : i + 1], sample_rate, new_sr)
        x = AF.resample(x, new_sr, sample_rate)
        t = min(x.size(-1), wav.size(-1))
        out[i, :t] = x[0, :t]
    return out
