"""Stage-1 trainer: cold-start FreeVC with frozen ECAPA + trainable adapter.

exp1: reconstruction VITS training (mel + KL + adversarial + feature matching).
exp2: exp1 + speaker classification loss on the speaker embedding g.

Single-GPU + AMP. The ECAPA-TDNN is frozen and loaded from the VoxCeleb2-dev
checkpoint; the adapter and the whole FreeVC backbone (enc_p/enc_q/flow/dec) are
trained from scratch.
"""

import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import wandb
from torch.amp import autocast, GradScaler
from torch.utils.data import DataLoader

from .. import commons
from ..config import HParams
from ..data.dataset import AudioManifestDataset, collate_batch
from ..data.manifest import build_speaker_label_map
from ..losses import generator_loss, discriminator_loss, feature_loss, kl_loss
from .common import (
    build_speaker_module,
    build_synthesizer,
    build_wavlm,
    compute_content_and_spec,
    spec_to_mel,
    wav_to_mel,
)
from ..models import MultiPeriodDiscriminator
from ..speaker.classifier import SpeakerClassifier
from .wandb_utils import init_wandb, log_val_samples
from .sv_eval import run_sv_eval


def _trainable(params):
    return [p for p in params if p.requires_grad]


def _find_latest_checkpoint(out_dir: Path) -> Optional[Path]:
    ckpts = sorted((out_dir / "checkpoints").glob("step_*.pt"))
    return ckpts[-1] if ckpts else None


def _load_checkpoint(
    path: Path,
    net_g, net_d, optim_g, optim_d,
    scheduler_g, scheduler_d,
    spk_classifier,
) -> int:
    payload = torch.load(path, map_location="cpu")
    net_g.load_state_dict(payload["net_g"])
    net_d.load_state_dict(payload["net_d"])
    optim_g.load_state_dict(payload["optim_g"])
    optim_d.load_state_dict(payload["optim_d"])
    if "scheduler_g" in payload:
        scheduler_g.load_state_dict(payload["scheduler_g"])
    if "scheduler_d" in payload:
        scheduler_d.load_state_dict(payload["scheduler_d"])
    if spk_classifier is not None and "spk_classifier" in payload:
        spk_classifier.load_state_dict(payload["spk_classifier"])
    return payload["global_step"]


def train_stage1(hps: HParams) -> None:
    torch.manual_seed(hps.get("seed", 1234))
    device = torch.device(hps.train.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(hps.train.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    use_spk_cls = bool(hps.train.get("speaker_classification", False))
    speaker_id_to_idx = None
    num_speakers = 0
    if use_spk_cls:
        manifests = [hps.data.train_manifest]
        if hps.data.get("valid_manifest"):
            manifests.append(hps.data.valid_manifest)
        speaker_id_to_idx, num_speakers = build_speaker_label_map(
            manifests, hps.data.get("speaker_id_key", "speaker_id")
        )
        print(f"[stage1] speaker_classification on, num_speakers={num_speakers}")

    train_set = AudioManifestDataset(
        hps.data.train_manifest,
        sample_rate=hps.data.sample_rate,
        hop_length=hps.data.hop_length,
        clip_frames=hps.data.get("clip_frames", 128),
        ref_seconds=hps.data.get("ref_seconds", 3.0),
        audio_key=hps.data.get("audio_key", "audio_filepath"),
        speaker_id_key=hps.data.get("speaker_id_key", "speaker_id"),
        language_key=hps.data.get("language_key", "language"),
        speaker_id_to_idx=speaker_id_to_idx,
    )
    train_loader = DataLoader(
        train_set,
        batch_size=hps.train.batch_size,
        shuffle=True,
        num_workers=hps.train.get("num_workers", 8),
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_batch,
    )

    wavlm = build_wavlm(hps, device)
    speaker = build_speaker_module(hps)
    net_g = build_synthesizer(hps, speaker).to(device)
    net_d = MultiPeriodDiscriminator(hps.model.get("use_spectral_norm", False)).to(device)

    spk_classifier = None
    if use_spk_cls:
        spk_classifier = SpeakerClassifier(
            embed_dim=hps.model.gin_channels,
            num_classes=num_speakers,
            hidden_dim=hps.train.get("spk_cls_hidden_dim", 256),
            num_hidden_layers=hps.train.get("spk_cls_num_hidden_layers", 2),
            margin=hps.train.get("spk_cls_margin", 0.2),
            scale=hps.train.get("spk_cls_scale", 30.0),
            dropout=hps.train.get("spk_cls_dropout", 0.0),
        ).to(device)

    g_params = _trainable(net_g.parameters())
    if spk_classifier is not None:
        g_params += list(spk_classifier.parameters())

    optim_g = torch.optim.AdamW(g_params, hps.train.learning_rate,
                                betas=hps.train.betas, eps=hps.train.eps)
    optim_d = torch.optim.AdamW(_trainable(net_d.parameters()), hps.train.learning_rate,
                                betas=hps.train.betas, eps=hps.train.eps)
    scheduler_g = torch.optim.lr_scheduler.ExponentialLR(optim_g, gamma=hps.train.lr_decay)
    scheduler_d = torch.optim.lr_scheduler.ExponentialLR(optim_d, gamma=hps.train.lr_decay)
    scaler = GradScaler('cuda', enabled=hps.train.get("fp16_run", True) and device.type == "cuda")

    segment_size = hps.train.segment_size
    hop = hps.data.hop_length
    segment_frames = segment_size // hop
    c_mel = hps.train.get("c_mel", 45)
    c_kl = hps.train.get("c_kl", 1.0)
    c_spk = hps.train.get("c_spk_cls", 1.0)
    max_steps = hps.train.get("max_steps", 900000)
    log_interval = hps.train.get("log_interval", 200)
    save_interval = hps.train.get("save_interval", 10000)
    val_interval = hps.train.get("val_interval", save_interval)

    # Resume from the latest checkpoint if one exists.
    global_step = 0
    start_epoch = 0
    latest_ckpt = _find_latest_checkpoint(out_dir)
    if latest_ckpt:
        global_step = _load_checkpoint(
            latest_ckpt, net_g, net_d, optim_g, optim_d,
            scheduler_g, scheduler_d, spk_classifier,
        )
        start_epoch = global_step // max(1, len(train_loader))
        print(f"[stage1] resumed from {latest_ckpt.name}  step={global_step}  epoch≈{start_epoch}")
    else:
        print("[stage1] no checkpoint found – training from scratch")

    # Init wandb AFTER checkpoint load so we know resume_step for fork_from.
    init_wandb(hps, out_dir, resume_step=global_step)

    net_g.train()
    net_d.train()
    if spk_classifier is not None:
        spk_classifier.train()

    for epoch in range(start_epoch, hps.train.get("epochs", 10000)):
        for batch in train_loader:
            wav = batch["wav"].to(device, non_blocking=True)
            ref_wav = batch["ref_wav"].to(device, non_blocking=True)
            speaker_label = batch["speaker_label"].to(device, non_blocking=True)

            c, spec, wav_cropped = compute_content_and_spec(hps, wavlm, wav)
            mel = spec_to_mel(hps, spec)

            with autocast('cuda', enabled=scaler.is_enabled()):
                y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), g = net_g(
                    c, spec, ref_wav
                )
                y_mel = commons.slice_segments(mel, ids_slice, segment_frames)
                # Compute STFT-based mel in fp32: cuFFT rejects non-power-of-two
                # n_fft (1280) under half precision, so keep it out of AMP.
                with autocast('cuda', enabled=False):
                    y_hat_mel = wav_to_mel(hps, y_hat.squeeze(1).float())
                y = commons.slice_segments(
                    wav_cropped.unsqueeze(1), ids_slice * hop, segment_size
                )

                # Discriminator
                y_d_hat_r, y_d_hat_g, _, _ = net_d(y, y_hat.detach())
                with autocast('cuda', enabled=False):
                    loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
            optim_d.zero_grad()
            scaler.scale(loss_disc).backward()
            scaler.unscale_(optim_d)
            commons.clip_grad_value_(net_d.parameters(), None)
            scaler.step(optim_d)

            with autocast('cuda', enabled=scaler.is_enabled()):
                y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y, y_hat)
                with autocast('cuda', enabled=False):
                    loss_mel = F.l1_loss(y_mel, y_hat_mel) * c_mel
                    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * c_kl
                    loss_fm = feature_loss(fmap_r, fmap_g)
                    loss_gen, _ = generator_loss(y_d_hat_g)
                    loss_spk = y.new_tensor(0.0)
                    if spk_classifier is not None:
                        logits = spk_classifier(g.squeeze(-1).float(), speaker_label)
                        loss_spk = F.cross_entropy(logits, speaker_label) * c_spk
                    loss_gen_all = loss_gen + loss_fm + loss_mel + loss_kl + loss_spk
            optim_g.zero_grad()
            scaler.scale(loss_gen_all).backward()
            scaler.unscale_(optim_g)
            commons.clip_grad_value_(net_g.parameters(), None)
            scaler.step(optim_g)
            scaler.update()

            if global_step % log_interval == 0:
                lr = optim_g.param_groups[0]["lr"]
                print(
                    f"[stage1] epoch={epoch} step={global_step} "
                    f"mel={loss_mel.item():.3f} kl={loss_kl.item():.3f} "
                    f"fm={loss_fm.item():.3f} gen={loss_gen.item():.3f} "
                    f"disc={loss_disc.item():.3f} spk={float(loss_spk):.3f} lr={lr:.6f}"
                )
                wandb.log(
                    {
                        "train/loss_mel":       loss_mel.item(),
                        "train/loss_kl":        loss_kl.item(),
                        "train/loss_fm":        loss_fm.item(),
                        "train/loss_gen":       loss_gen.item(),
                        "train/loss_disc":      loss_disc.item(),
                        "train/loss_spk":       float(loss_spk),
                        "train/loss_gen_total": loss_gen_all.item(),
                        "train/lr":             lr,
                    },
                    step=global_step,
                )

            if global_step % val_interval == 0 and global_step > 0:
                try:
                    log_val_samples(hps, wavlm, net_g, device, global_step)
                except Exception as e:
                    print(f"[stage1] wandb audio validation failed: {e}")
                finally:
                    net_g.train()
                    net_d.train()
                    if spk_classifier is not None:
                        spk_classifier.train()

                try:
                    run_sv_eval(hps, net_g, device, global_step)
                except Exception as e:
                    print(f"[stage1] sv_eval failed: {e}")
                finally:
                    net_g.train()
                    net_d.train()
                    if spk_classifier is not None:
                        spk_classifier.train()

            if global_step % save_interval == 0 and global_step > 0:
                _save(out_dir, global_step, net_g, net_d, optim_g, optim_d, scheduler_g, scheduler_d, spk_classifier, hps)

            global_step += 1
            if global_step >= max_steps:
                _save(out_dir, global_step, net_g, net_d, optim_g, optim_d, scheduler_g, scheduler_d, spk_classifier, hps)
                print(f"[stage1] done at max_steps={max_steps}")
                return

        scheduler_g.step()
        scheduler_d.step()


def _save(out_dir, step, net_g, net_d, optim_g, optim_d, scheduler_g, scheduler_d,
          spk_classifier, hps) -> None:
    payload = {
        "global_step": step,
        "net_g": net_g.state_dict(),
        "net_d": net_d.state_dict(),
        "optim_g": optim_g.state_dict(),
        "optim_d": optim_d.state_dict(),
        "scheduler_g": scheduler_g.state_dict(),
        "scheduler_d": scheduler_d.state_dict(),
        "config": hps.to_dict(),
    }
    if spk_classifier is not None:
        payload["spk_classifier"] = spk_classifier.state_dict()
    path = out_dir / "checkpoints" / f"step_{step:08d}.pt"
    torch.save(payload, path)
    print(f"[stage1] saved {path}")
