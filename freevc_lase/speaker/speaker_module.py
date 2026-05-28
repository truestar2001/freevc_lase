"""Speaker module: frozen WeSpeaker ECAPA-TDNN + trainable adapter.

Replaces FreeVC's d-vector speaker encoder. The ECAPA-TDNN is the WeSpeaker
``ecapa-tdnn512`` architecture (channels=512, ASTP global-context pooling,
80-dim kaldi fbank input, 192-dim embedding) and is loaded from the
VoxCeleb2-dev-only checkpoint, then frozen. A small adapter maps the 192-dim
embedding to FreeVC's ``gin_channels`` (default 256) and is the only trainable
part of the speaker path.

Fbank extraction mirrors baselines/ECAPA-TDNN/inference.py exactly (kaldi fbank,
hamming window, per-utterance mean normalization) so the frozen weights see the
input distribution they were trained on. ``dither=0.0`` keeps it deterministic
and differentiable, which matters for the stage-2 cycle where gradient flows
through fbank(C) -> ECAPA(frozen) -> adapter.
"""

from typing import Optional

import torch
import torch.nn as nn
import torchaudio.compliance.kaldi as kaldi

from .ecapa_tdnn import ECAPA_TDNN_GLOB_c512, ECAPA_TDNN_c512


def compute_fbank(
    wav: torch.Tensor,
    sample_rate: int = 16000,
    num_mel_bins: int = 80,
    frame_length: float = 25.0,
    frame_shift: float = 10.0,
    dither: float = 0.0,
    window_type: str = "hamming",
    cmn: bool = True,
) -> torch.Tensor:
    """wav: [B, T] float in [-1, 1] -> fbank [B, T', num_mel_bins].

    Computed per-sample (kaldi.fbank is single-utterance) then right-padded to
    the batch max length. Use fixed-length inputs to avoid padded frames leaking
    into ECAPA's attentive pooling.
    """
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    feats = []
    for i in range(wav.size(0)):
        feat = kaldi.fbank(
            wav[i : i + 1],
            num_mel_bins=num_mel_bins,
            frame_length=frame_length,
            frame_shift=frame_shift,
            sample_frequency=sample_rate,
            window_type=window_type,
            dither=dither,
        )  # [T', num_mel_bins]
        if cmn:
            feat = feat - feat.mean(dim=0, keepdim=True)
        feats.append(feat)

    max_t = max(f.size(0) for f in feats)
    padded = wav.new_zeros(len(feats), max_t, num_mel_bins)
    for i, f in enumerate(feats):
        padded[i, : f.size(0)] = f
    return padded


class Adapter(nn.Module):
    """Basic MLP adapter on top of the frozen ECAPA embedding.

    Intentionally a plain residual MLP for the first experiments; richer
    variants (e.g. a transformer block) can be swapped in later behind the same
    interface.
    """

    def __init__(
        self,
        in_dim: int = 192,
        out_dim: int = 256,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("Adapter requires num_layers >= 1")

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        blocks = []
        for i in range(num_layers):
            blocks.append(nn.Linear(dims[i], dims[i + 1]))
            if i < num_layers - 1:
                blocks.append(nn.LayerNorm(dims[i + 1]))
                blocks.append(nn.GELU())
                if dropout > 0:
                    blocks.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*blocks)
        # Residual projection so the adapter starts close to a linear map of the
        # ECAPA embedding rather than a random reprojection.
        self.skip = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class SpeakerModule(nn.Module):
    def __init__(
        self,
        gin_channels: int = 256,
        ecapa_feat_dim: int = 80,
        ecapa_embed_dim: int = 192,
        ecapa_global_context_att: bool = True,
        adapter_hidden_dim: int = 512,
        adapter_num_layers: int = 2,
        adapter_dropout: float = 0.0,
        freeze_ecapa: bool = True,
        fbank_dither: float = 0.0,
        sample_rate: int = 16000,
    ) -> None:
        super().__init__()
        ctor = ECAPA_TDNN_GLOB_c512 if ecapa_global_context_att else ECAPA_TDNN_c512
        self.ecapa = ctor(feat_dim=ecapa_feat_dim, embed_dim=ecapa_embed_dim)
        self.adapter = Adapter(
            in_dim=ecapa_embed_dim,
            out_dim=gin_channels,
            hidden_dim=adapter_hidden_dim,
            num_layers=adapter_num_layers,
            dropout=adapter_dropout,
        )
        self.gin_channels = gin_channels
        self.ecapa_feat_dim = ecapa_feat_dim
        self.fbank_dither = fbank_dither
        self.sample_rate = sample_rate
        self.freeze_ecapa = freeze_ecapa
        if freeze_ecapa:
            self.ecapa.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen ECAPA (and its BatchNorm running stats) in eval mode.
        if self.freeze_ecapa:
            self.ecapa.eval()
        return self

    def extract_ecapa(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] -> ECAPA embedding [B, ecapa_embed_dim].

        No explicit no_grad here: ECAPA params are frozen (requires_grad=False)
        so they never update, but autograd still propagates *through* ECAPA when
        the input waveform requires grad. This is required for the stage-2 cycle
        (gradient: C -> fbank -> ECAPA(frozen) -> adapter). For constant inputs
        (real ref_wav) no graph is built, so it stays cheap.
        """
        feat = compute_fbank(
            wav,
            sample_rate=self.sample_rate,
            num_mel_bins=self.ecapa_feat_dim,
            dither=self.fbank_dither,
        )
        return self.ecapa(feat)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, T] -> speaker embedding g [B, gin_channels]."""
        emb = self.extract_ecapa(wav)
        return self.adapter(emb)

    @torch.no_grad()
    def load_ecapa_checkpoint(
        self,
        ckpt_path: str,
        prefix_strip: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        """Load VoxCeleb2-dev WeSpeaker ECAPA weights into self.ecapa.

        Handles common wrappers ({'state_dict': ...} / {'model': ...}) and an
        optional key prefix to strip (e.g. 'module.' or 'speaker_model.'). Uses
        strict=False and prints diagnostics; inspect missing/unexpected keys if
        the WeSpeaker key layout differs from this port.
        """
        payload = torch.load(ckpt_path, map_location="cpu")
        if isinstance(payload, dict) and "state_dict" in payload:
            state_dict = payload["state_dict"]
        elif isinstance(payload, dict) and "model" in payload:
            state_dict = payload["model"]
        else:
            state_dict = payload

        if prefix_strip:
            state_dict = {
                (k[len(prefix_strip) :] if k.startswith(prefix_strip) else k): v
                for k, v in state_dict.items()
            }

        missing, unexpected = self.ecapa.load_state_dict(state_dict, strict=False)
        if verbose:
            print(f"[speaker] loaded ECAPA from {ckpt_path}")
            if missing:
                print(f"[speaker] missing keys ({len(missing)}): {missing[:10]}{' ...' if len(missing) > 10 else ''}")
            if unexpected:
                print(f"[speaker] unexpected keys ({len(unexpected)}): {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}")
