"""Shared builders and feature computation for stage-1 and stage-2 trainers."""

from typing import Tuple

import torch

from ..config import HParams
from ..content import WavLMContent
from ..mel_processing import spectrogram_torch, spec_to_mel_torch, mel_spectrogram_torch
from ..models import SynthesizerTrn, MultiPeriodDiscriminator
from ..speaker.speaker_module import SpeakerModule


def build_speaker_module(hps: HParams) -> SpeakerModule:
    sp = hps.speaker
    spk = SpeakerModule(
        gin_channels=hps.model.gin_channels,
        ecapa_feat_dim=sp.get("ecapa_feat_dim", 80),
        ecapa_embed_dim=sp.get("ecapa_embed_dim", 192),
        ecapa_global_context_att=sp.get("ecapa_global_context_att", True),
        adapter_hidden_dim=sp.get("adapter_hidden_dim", 512),
        adapter_num_layers=sp.get("adapter_num_layers", 2),
        adapter_dropout=sp.get("adapter_dropout", 0.0),
        freeze_ecapa=sp.get("freeze_ecapa", True),
        fbank_dither=sp.get("fbank_dither", 0.0),
        sample_rate=hps.data.sample_rate,
    )
    ckpt = sp.get("ecapa_ckpt")
    if ckpt:
        spk.load_ecapa_checkpoint(ckpt, prefix_strip=sp.get("ecapa_ckpt_prefix_strip"))
    return spk


def build_synthesizer(hps: HParams, speaker: SpeakerModule) -> SynthesizerTrn:
    spec_channels = hps.data.filter_length // 2 + 1
    segment_frames = hps.train.segment_size // hps.data.hop_length
    m = hps.model
    return SynthesizerTrn(
        spec_channels=spec_channels,
        segment_size=segment_frames,
        inter_channels=m.inter_channels,
        hidden_channels=m.hidden_channels,
        filter_channels=m.filter_channels,
        n_heads=m.n_heads,
        n_layers=m.n_layers,
        kernel_size=m.kernel_size,
        p_dropout=m.p_dropout,
        resblock=m.resblock,
        resblock_kernel_sizes=m.resblock_kernel_sizes,
        resblock_dilation_sizes=m.resblock_dilation_sizes,
        upsample_rates=m.upsample_rates,
        upsample_initial_channel=m.upsample_initial_channel,
        upsample_kernel_sizes=m.upsample_kernel_sizes,
        gin_channels=m.gin_channels,
        ssl_dim=m.ssl_dim,
        speaker=speaker,
    )


def build_wavlm(hps: HParams, device: torch.device) -> WavLMContent:
    return WavLMContent(hps.content.wavlm_ckpt).to(device)


def compute_spec(hps: HParams, wav: torch.Tensor) -> torch.Tensor:
    """wav: [B, T] -> linear spectrogram [B, filter_length//2+1, frames]."""
    return spectrogram_torch(
        wav,
        hps.data.filter_length,
        hps.data.sample_rate,
        hps.data.hop_length,
        hps.data.win_length,
        center=False,
    )


def compute_content_and_spec(
    hps: HParams,
    wavlm: WavLMContent,
    wav: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Returns (content c [B,1024,T], spec [B,F,T], wav_cropped [B, T*hop]).

    content and spec are length-aligned (KL requires m_p length == z_p length).
    """
    spec = compute_spec(hps, wav)              # [B, F, Ts]
    c = wavlm(wav)                             # [B, 1024, Tc]
    lmin = min(c.size(-1), spec.size(-1))
    c = c[..., :lmin]
    spec = spec[..., :lmin]
    wav_cropped = wav[..., : lmin * hps.data.hop_length]
    return c, spec, wav_cropped


def spec_to_mel(hps: HParams, spec: torch.Tensor) -> torch.Tensor:
    return spec_to_mel_torch(
        spec,
        hps.data.filter_length,
        hps.data.n_mel_channels,
        hps.data.sample_rate,
        hps.data.mel_fmin,
        hps.data.mel_fmax,
    )


def wav_to_mel(hps: HParams, wav: torch.Tensor) -> torch.Tensor:
    return mel_spectrogram_torch(
        wav,
        hps.data.filter_length,
        hps.data.n_mel_channels,
        hps.data.sample_rate,
        hps.data.hop_length,
        hps.data.win_length,
        hps.data.mel_fmin,
        hps.data.mel_fmax,
    )
