"""On-the-fly speaker-verification evaluation for stage-1 and stage-2 training.

Extracts ECAPA + adapter embeddings from VoxCeleb1-b utterances, scores all
trial pairs with cosine similarity, and reports EER / minDCF to W&B.

Config keys consumed (all under hps.train):
    sv_trial_list   (str) – path to vox1-b_trial_list.txt
    sv_audio_dir    (str) – root directory containing VoxCeleb1 audio files
                            (relative paths in trial list are appended here)
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import wandb

from scipy.interpolate import interp1d
from scipy.optimize import brentq
from sklearn.metrics import roc_curve

from ..config import HParams
from ..data.dataset import load_audio_16k_mono


# ---------------------------------------------------------------------------
# Trial-list parsing
# ---------------------------------------------------------------------------

def _parse_trials(path: str) -> List[Tuple[int, str, str]]:
    trials = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label_str, rel1, rel2 = line.split()
            trials.append((int(label_str), rel1, rel2))
    return trials


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _compute_eer(labels: np.ndarray, scores: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    return float(eer)


def _compute_min_dcf(
    labels: np.ndarray,
    scores: np.ndarray,
    p_target: float = 0.01,
    c_miss: float = 1.0,
    c_fa: float = 1.0,
) -> float:
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    fnr = 1.0 - tpr
    c_det = c_miss * fnr * p_target + c_fa * fpr * (1.0 - p_target)
    c_def = min(c_miss * p_target, c_fa * (1.0 - p_target))
    return float(np.min(c_det) / c_def)


# ---------------------------------------------------------------------------
# Audio loading with .m4a fallback
# ---------------------------------------------------------------------------

def _load_wav(audio_root: Path, rel_path: str, sr: int) -> torch.Tensor:
    """Load audio; try the rel_path as-is, then with .m4a suffix."""
    p = audio_root / rel_path
    if not p.exists() and p.suffix.lower() == ".wav":
        m4a = p.with_suffix(".m4a")
        if m4a.exists():
            p = m4a
    return load_audio_16k_mono(str(p), sr)  # [T]


# ---------------------------------------------------------------------------
# Main evaluation entry-point
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_sv_eval(
    hps: HParams,
    net_g,
    device: torch.device,
    global_step: int,
) -> None:
    """Extract ECAPA+adapter embeddings and evaluate speaker verification.

    Results logged to W&B:
        sv/eer_percent  – Equal Error Rate (lower is better)
        sv/minDCF       – minimum Detection Cost Function (lower is better)

    Both the frozen ECAPA baseline and the ECAPA+adapter output are logged so
    adapter training progress is visible relative to the frozen baseline.
    """
    trial_list = hps.train.get("sv_trial_list")
    audio_dir  = hps.train.get("sv_audio_dir")

    if not trial_list or not audio_dir:
        return

    sr         = hps.data.sample_rate
    audio_root = Path(audio_dir)

    print(f"[sv_eval] step={global_step}  parsing {trial_list} …")
    trials = _parse_trials(trial_list)

    unique_wavs: List[str] = sorted({r for _, r1, r2 in trials for r in (r1, r2)})
    print(f"[sv_eval] {len(trials)} trials  |  {len(unique_wavs)} unique utterances")

    # ── Embedding extraction ──────────────────────────────────────────────────
    # Process one utterance at a time so that ECAPA's attentive pooling
    # is not affected by padding artefacts (see compute_fbank docstring).

    was_training = net_g.training
    net_g.eval()

    ecapa_embs:   Dict[str, np.ndarray] = {}
    adapter_embs: Dict[str, np.ndarray] = {}

    for idx, rel_wav in enumerate(unique_wavs):
        wav = _load_wav(audio_root, rel_wav, sr).unsqueeze(0).to(device)  # [1, T]

        # Raw ECAPA embedding (192-dim) — no normalization before adapter,
        # matching stage-2 training which passes raw ECAPA into the adapter.
        ecapa_raw   = net_g.speaker.extract_ecapa(wav)         # [1, 192]
        adapter_out = net_g.speaker.adapter(ecapa_raw)         # [1, 256]

        # L2-normalise only for cosine-similarity scoring (same as evaluation.py).
        ecapa_embs[rel_wav]   = F.normalize(ecapa_raw,   dim=1)[0].cpu().float().numpy()
        adapter_embs[rel_wav] = F.normalize(adapter_out, dim=1)[0].cpu().float().numpy()

        if (idx + 1) % 500 == 0:
            print(f"[sv_eval]   {idx + 1}/{len(unique_wavs)} embedded")

    net_g.train(was_training)

    # ── Scoring ───────────────────────────────────────────────────────────────
    labels  = np.array([lbl for lbl, _, _ in trials], dtype=np.int32)

    def _scores(emb_dict: Dict[str, np.ndarray]) -> np.ndarray:
        return np.array(
            [float(np.dot(emb_dict[r1], emb_dict[r2])) for _, r1, r2 in trials],
            dtype=np.float32,
        )

    ecapa_scores   = _scores(ecapa_embs)
    adapter_scores = _scores(adapter_embs)

    # ── Metrics ───────────────────────────────────────────────────────────────
    ecapa_eer     = _compute_eer(labels, ecapa_scores)
    ecapa_dcf     = _compute_min_dcf(labels, ecapa_scores)
    adapter_eer   = _compute_eer(labels, adapter_scores)
    adapter_dcf   = _compute_min_dcf(labels, adapter_scores)

    print(
        f"[sv_eval] step={global_step}\n"
        f"  ECAPA (frozen) : EER={ecapa_eer*100:.3f}%  minDCF={ecapa_dcf:.4f}\n"
        f"  ECAPA+adapter  : EER={adapter_eer*100:.3f}%  minDCF={adapter_dcf:.4f}"
    )

    wandb.log(
        {
            "sv/ecapa_eer_pct":    ecapa_eer   * 100.0,
            "sv/ecapa_minDCF":     ecapa_dcf,
            "sv/adapter_eer_pct":  adapter_eer * 100.0,
            "sv/adapter_minDCF":   adapter_dcf,
        },
        step=global_step,
    )
