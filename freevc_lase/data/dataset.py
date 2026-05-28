"""Fixed-length-clip dataset over a JSONL manifest.

Returns raw waveforms; spectrogram / WavLM content / ECAPA features are computed
on-GPU in the trainer (the frozen extractors are GPU modules). Two waveforms per
item:
  - ``wav``: fixed-length clip used for spec + WavLM content + reconstruction
  - ``ref_wav``: fixed-length (usually longer) clip used for the ECAPA speaker
    embedding (utterance-level identity)
Both are cropped from the same utterance in stage-1 (self-reconstruction).
"""

import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
import torchaudio
import torchaudio.functional as AF
from torch.utils.data import Dataset

from .manifest import load_manifest


def load_audio_16k_mono(path: str, target_sr: int = 16000) -> torch.Tensor:
    # .wav -> soundfile; compressed (.m4a/aac, .mp3, ...) -> ffmpeg backend
    # (requires system FFmpeg/libav, which torchaudio dlopens).
    backend = "soundfile" if Path(path).suffix.lower() == ".wav" else "ffmpeg"
    wav, sr = torchaudio.load(path, backend=backend)  # [C, T] float in [-1, 1]
    if wav.size(0) > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != target_sr:
        wav = AF.resample(wav, sr, target_sr)
    return wav.squeeze(0)  # [T]


def fixed_length_crop(wav: torch.Tensor, length: int, random_crop: bool = True) -> torch.Tensor:
    t = wav.size(-1)
    if t == length:
        return wav
    if t < length:
        repeat = math.ceil(length / max(1, t))
        wav = wav.repeat(repeat)[:length]
        return wav
    start = random.randint(0, t - length) if random_crop else 0
    return wav[start : start + length]


class AudioManifestDataset(Dataset):
    def __init__(
        self,
        manifest_path: str,
        sample_rate: int = 16000,
        hop_length: int = 320,
        clip_frames: int = 128,
        ref_seconds: float = 3.0,
        audio_key: str = "audio_filepath",
        speaker_id_key: str = "speaker_id",
        language_key: str = "language",
        speaker_id_to_idx: Optional[Dict[str, int]] = None,
        language_to_idx: Optional[Dict[str, int]] = None,
        random_crop: bool = True,
    ) -> None:
        self.entries = load_manifest(manifest_path)
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.clip_samples = clip_frames * hop_length
        self.ref_samples = int(ref_seconds * sample_rate)
        self.audio_key = audio_key
        self.speaker_id_key = speaker_id_key
        self.language_key = language_key
        self.speaker_id_to_idx = speaker_id_to_idx
        self.language_to_idx = language_to_idx
        self.random_crop = random_crop

    def __len__(self) -> int:
        return len(self.entries)

    def speaker_label(self, entry: Dict[str, Any]) -> int:
        if self.speaker_id_to_idx is None:
            return -1
        sid = str(entry[self.speaker_id_key])
        return self.speaker_id_to_idx[sid]

    def language_label(self, entry: Dict[str, Any]) -> int:
        if self.language_to_idx is None:
            return -1
        lang = entry.get(self.language_key)
        if lang is None:
            return -1
        return self.language_to_idx.get(str(lang), -1)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        entry = self.entries[index]
        wav = load_audio_16k_mono(entry[self.audio_key], self.sample_rate)
        clip = fixed_length_crop(wav, self.clip_samples, self.random_crop)
        ref = fixed_length_crop(wav, self.ref_samples, self.random_crop)
        return {
            "wav": clip,
            "ref_wav": ref,
            "speaker_label": self.speaker_label(entry),
            "language_label": self.language_label(entry),
            "speaker_id": str(entry.get(self.speaker_id_key, "")),
        }


def collate_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    wav = torch.stack([b["wav"] for b in batch], dim=0)          # [B, clip_samples]
    ref_wav = torch.stack([b["ref_wav"] for b in batch], dim=0)  # [B, ref_samples]
    speaker_label = torch.LongTensor([b["speaker_label"] for b in batch])
    language_label = torch.LongTensor([b["language_label"] for b in batch])
    return {
        "wav": wav,
        "ref_wav": ref_wav,
        "speaker_label": speaker_label,
        "language_label": language_label,
        "speaker_id": [b["speaker_id"] for b in batch],
    }


class SpeakerBatchSampler(torch.utils.data.Sampler):
    """Yields batches of ``n_speakers`` x ``n_utts_per_speaker`` indices.

    Used for stage-2 SupCon so each batch has multiple utterances per speaker.
    If ``cross_language`` is set, prefers speakers whose sampled utterances span
    different language pseudo-labels (best-effort; falls back when unavailable).
    """

    def __init__(
        self,
        entries: List[Dict[str, Any]],
        n_speakers: int,
        n_utts_per_speaker: int,
        speaker_id_key: str = "speaker_id",
        num_batches: Optional[int] = None,
        seed: int = 1234,
    ) -> None:
        self.n_speakers = n_speakers
        self.n_utts = n_utts_per_speaker
        self.seed = seed
        self.epoch = 0

        self.speaker_to_indices: Dict[str, List[int]] = {}
        for idx, entry in enumerate(entries):
            sid = str(entry.get(speaker_id_key, ""))
            self.speaker_to_indices.setdefault(sid, []).append(idx)
        # Only speakers with enough utterances to fill a group.
        self.eligible = [s for s, idxs in self.speaker_to_indices.items() if len(idxs) >= n_utts_per_speaker]
        if len(self.eligible) < n_speakers:
            raise ValueError(
                f"Need >= {n_speakers} speakers with >= {n_utts_per_speaker} utts, "
                f"only {len(self.eligible)} eligible."
            )
        total = len(entries)
        self.num_batches = num_batches or (total // (n_speakers * n_utts_per_speaker))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        for _ in range(self.num_batches):
            speakers = rng.sample(self.eligible, self.n_speakers)
            batch: List[int] = []
            for sid in speakers:
                idxs = self.speaker_to_indices[sid]
                chosen = rng.sample(idxs, self.n_utts) if len(idxs) >= self.n_utts else \
                    [rng.choice(idxs) for _ in range(self.n_utts)]
                batch.extend(chosen)
            yield batch

    def __len__(self) -> int:
        return self.num_batches
