"""W&B logging helpers shared by stage-1 and stage-2 trainers.

Provides:
  init_wandb(hps)        – initialise a W&B run from HParams
  log_val_samples(...)   – log reconstruction + VC audio/mel at validation

Config keys consumed (all under hps.train):
  wandb_project     (str,  default "freevc-lase")
  wandb_run_name    (str,  default = basename of out_dir)
  wandb_entity      (str,  default None)
  val_num_recon     (int,  default 4) – reconstruction examples per validation
  val_num_vc        (int,  default 2) – voice-conversion pairs per validation

Audio is logged as individual wandb.Audio keys (not inside a Table) so that
the wandb Media panel shows a playable player for each clip.
"""

import io
import re
from pathlib import Path

import numpy as np
import torch
import wandb
from PIL import Image as PILImage

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..config import HParams
from ..data.dataset import AudioManifestDataset, collate_batch
from .common import compute_content_and_spec, wav_to_mel


# ---------------------------------------------------------------------------
# Run initialisation
# ---------------------------------------------------------------------------

def init_wandb(hps: HParams, out_dir: Path, resume_step: int = 0) -> None:
    """Initialise a W&B run, forking at resume_step when resuming from a checkpoint.

    First run (resume_step=0): creates a run with a deterministic ID derived from
    the experiment name and saves the ID to <out_dir>/.wandb_run_id.

    Resumed run (resume_step>0): calls fork_from to branch the existing run at the
    checkpoint step, so that stale history beyond resume_step is discarded and new
    logs flow in from resume_step+1. The new forked run ID is saved for the next
    potential resume.
    """
    project  = hps.train.get("wandb_project",  "freevc-lase")
    run_name = hps.train.get("wandb_run_name") or Path(hps.train.out_dir).name
    entity   = hps.train.get("wandb_entity",   None)
    base_id  = re.sub(r"[^a-zA-Z0-9_\-]", "-", run_name)

    out_dir  = Path(out_dir)
    id_file  = out_dir / ".wandb_run_id"
    saved_id = id_file.read_text().strip() if id_file.exists() else None

    if saved_id:
        # Any non-first start: fork from the saved run at resume_step.
        #   resume_step=0  → clean restart; no inherited history, no step conflict
        #   resume_step>0  → inherit history [0, resume_step], discard stale steps after
        try:
            wandb.init(
                project=project,
                name=run_name,
                entity=entity,
                config=hps.to_dict(),
                fork_from=f"{saved_id}?_step={resume_step}",
            )
            print(f"[wandb] forked from {saved_id} at step {resume_step} → {wandb.run.id}")
        except Exception as e:
            print(f"[wandb] fork_from failed ({e}), starting fresh run")
            wandb.init(
                project=project,
                name=run_name,
                entity=entity,
                config=hps.to_dict(),
            )
    else:
        # First-ever run: deterministic ID so accidental double-starts don't create duplicates.
        wandb.init(
            project=project,
            name=run_name,
            id=base_id,
            entity=entity,
            config=hps.to_dict(),
            resume="allow",
        )

    # Persist the active run ID so the next resume can fork from it.
    id_file.write_text(wandb.run.id)


# ---------------------------------------------------------------------------
# Media helpers
# ---------------------------------------------------------------------------

def _mel_image(mel: torch.Tensor) -> wandb.Image:
    """mel: [C, T] → wandb.Image (magma heatmap, low freq at bottom)."""
    arr = mel.cpu().float().numpy()
    fig, ax = plt.subplots(figsize=(5, 2))
    ax.imshow(arr, aspect="auto", origin="lower", interpolation="nearest", cmap="magma")
    ax.set_axis_off()
    plt.tight_layout(pad=0.1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=80)
    plt.close(fig)
    buf.seek(0)
    return wandb.Image(np.array(PILImage.open(buf)))


def _wav_audio(wav: torch.Tensor, sr: int) -> wandb.Audio:
    """wav: [T] float32 → wandb.Audio (mono)."""
    arr = wav.detach().cpu().float().clamp(-1.0, 1.0).numpy()
    return wandb.Audio(arr, sample_rate=sr)


# ---------------------------------------------------------------------------
# Validation sample logger
# ---------------------------------------------------------------------------

@torch.no_grad()
def log_val_samples(
    hps: HParams,
    wavlm,
    net_g,
    device: torch.device,
    global_step: int,
) -> None:
    """Log reconstruction and voice-conversion audio + mel images to W&B.

    Logged keys (each is a playable wandb.Audio or viewable wandb.Image):

      val/recon/00_source          val/recon/00_reconstruction
      val/recon/00_source_mel      val/recon/00_recon_mel
      ...

      val/vc/00_source             val/vc/00_reference    val/vc/00_conversion
      val/vc/00_source_mel         val/vc/00_ref_mel      val/vc/00_vc_mel
      ...

    Source clips are always drawn from the first N entries of valid_manifest
    (random_crop=False) so the same clips are used every validation call.
    """
    if not hps.data.get("valid_manifest"):
        return

    sr      = hps.data.sample_rate
    n_recon = hps.train.get("val_num_recon", 4)
    n_vc    = hps.train.get("val_num_vc",    2)
    n_total = max(n_recon, n_vc * 2)

    ds = AudioManifestDataset(
        hps.data.valid_manifest,
        sample_rate=sr,
        hop_length=hps.data.hop_length,
        clip_frames=hps.data.get("clip_frames",       128),
        ref_seconds=hps.data.get("ref_seconds",       3.0),
        audio_key=hps.data.get("audio_key",           "audio_filepath"),
        speaker_id_key=hps.data.get("speaker_id_key", "speaker_id"),
        language_key=hps.data.get("language_key",     "language"),
        random_crop=False,
    )
    n_total = min(n_total, len(ds))
    if n_total == 0:
        return

    batch   = collate_batch([ds[i] for i in range(n_total)])
    wav     = batch["wav"].to(device)      # [N, clip_samples]
    ref_wav = batch["ref_wav"].to(device)  # [N, ref_samples]

    was_training = net_g.training
    net_g.eval()

    c, _spec, wav_cropped = compute_content_and_spec(hps, wavlm, wav)

    log_dict = {}

    # ── Reconstruction ────────────────────────────────────────────────────────
    for i in range(min(n_recon, n_total)):
        y_hat   = net_g.infer(c[i:i+1], ref_wav=ref_wav[i:i+1])  # [1, 1, T]
        src_mel = wav_to_mel(hps, wav_cropped[i:i+1])              # [1, 80, T]
        rec_mel = wav_to_mel(hps, y_hat[:, 0, :])

        p = f"val/recon/{i:02d}"
        log_dict[f"{p}_source"]         = _wav_audio(wav_cropped[i], sr)
        log_dict[f"{p}_reconstruction"] = _wav_audio(y_hat[0, 0],   sr)
        log_dict[f"{p}_source_mel"]     = _mel_image(src_mel[0])
        log_dict[f"{p}_recon_mel"]      = _mel_image(rec_mel[0])

    # ── Voice conversion ──────────────────────────────────────────────────────
    # source : indices 0 … n_vc-1
    # reference (different speaker): indices n_vc … 2*n_vc-1
    for i in range(min(n_vc, n_total // 2)):
        src_i = i
        ref_i = n_vc + i
        y_vc  = net_g.infer(c[src_i:src_i+1], ref_wav=ref_wav[ref_i:ref_i+1])
        src_mel = wav_to_mel(hps, wav_cropped[src_i:src_i+1])
        ref_mel = wav_to_mel(hps, wav_cropped[ref_i:ref_i+1])
        vc_mel  = wav_to_mel(hps, y_vc[:, 0, :])

        p = f"val/vc/{i:02d}"
        log_dict[f"{p}_source"]     = _wav_audio(wav_cropped[src_i], sr)
        log_dict[f"{p}_reference"]  = _wav_audio(wav_cropped[ref_i], sr)
        log_dict[f"{p}_conversion"] = _wav_audio(y_vc[0, 0],         sr)
        log_dict[f"{p}_source_mel"] = _mel_image(src_mel[0])
        log_dict[f"{p}_ref_mel"]    = _mel_image(ref_mel[0])
        log_dict[f"{p}_vc_mel"]     = _mel_image(vc_mel[0])

    wandb.log(log_dict, step=global_step)

    net_g.train(was_training)
