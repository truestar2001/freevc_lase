#!/usr/bin/env python3
"""Toy end-to-end check: random-noise wavs -> forward + backward for stage1/stage2.

Validates the data format and that gradients flow to the intended parameters,
WITHOUT the real pretrained checkpoints:
  - WavLM content is stubbed (random [B, 1024, T]); the rest of the pipeline is real.
  - ECAPA is randomly initialized (no checkpoint) but kept frozen.

Run:
    PYTHONPATH=. .venv/bin/python tests/toy_forward_backward.py
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from freevc_lase.config import load_hparams
from freevc_lase import commons
from freevc_lase.data.dataset import AudioManifestDataset, collate_batch
from freevc_lase.data.manifest import build_speaker_label_map
from freevc_lase.training.common import (
    build_speaker_module, build_synthesizer, compute_content_and_spec,
    spec_to_mel, wav_to_mel,
)
from freevc_lase.models import MultiPeriodDiscriminator
from freevc_lase.losses import generator_loss, discriminator_loss, feature_loss, kl_loss
from freevc_lase.speaker.classifier import SpeakerClassifier
from freevc_lase.training.losses_contrastive import supcon_loss, MoCoQueue, MomentumModule

DEVICE = torch.device("cpu")
torch.manual_seed(0)
np.random.seed(0)


class ToyContent(nn.Module):
    """Stub WavLM: wav [B,T] -> random content [B, 1024, T//hop]."""

    def __init__(self, hop: int, dim: int = 1024):
        super().__init__()
        self.hop = hop
        self.dim = dim

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        t = wav.shape[-1] // self.hop
        return torch.randn(wav.shape[0], self.dim, t, device=wav.device)


def make_toy_data(root: Path, n_speakers=3, n_utts=2, seconds=3.0, sr=16000):
    langs = ["en", "de", "fr"]
    manifest = root / "toy_manifest.jsonl"
    rows = []
    for s in range(n_speakers):
        for u in range(n_utts):
            wav = (np.random.randn(int(seconds * sr)) * 0.1).astype(np.float32)
            p = root / f"id{s:05d}_{u}.wav"
            sf.write(str(p), wav, sr)
            rows.append({"audio_filepath": str(p), "speaker_id": f"id{s:05d}",
                         "language": langs[s % len(langs)]})
    with open(manifest, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return str(manifest)


def toy_hps(manifest: str):
    h = load_hparams("configs/base.json")
    h.data.train_manifest = manifest
    h.data.valid_manifest = None
    h.data.clip_frames = 64
    h.data.ref_seconds = 1.5
    h.content.wavlm_ckpt = None
    h.speaker.ecapa_ckpt = None
    h.train.device = "cpu"
    h.train.fp16_run = False
    h.train.batch_size = 2
    h.train.num_workers = 0
    h.train.max_steps = 2
    h.train.save_interval = 1
    h.train.log_interval = 1
    return h


def has_grad(module) -> bool:
    return any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
               for p in module.parameters())


def no_grad_all(module) -> bool:
    return all(p.grad is None for p in module.parameters())


def get_batch(hps, manifest, speaker_id_to_idx, n):
    ds = AudioManifestDataset(
        manifest, sample_rate=hps.data.sample_rate, hop_length=hps.data.hop_length,
        clip_frames=hps.data.clip_frames, ref_seconds=hps.data.ref_seconds,
        speaker_id_to_idx=speaker_id_to_idx, language_to_idx={"en": 0, "de": 1, "fr": 2},
    )
    return collate_batch([ds[i] for i in range(min(n, len(ds)))])


def check_stage1(hps, manifest):
    print("\n=== STAGE 1 (forward + backward + grad flow, incl AAM head) ===")
    spk_map, n_spk = build_speaker_label_map([manifest], "speaker_id")
    hop = hps.data.hop_length
    wavlm = ToyContent(hop)
    speaker = build_speaker_module(hps)
    net_g = build_synthesizer(hps, speaker).to(DEVICE); net_g.train()
    net_d = MultiPeriodDiscriminator(False).to(DEVICE); net_d.train()
    clf = SpeakerClassifier(embed_dim=hps.model.gin_channels, num_classes=n_spk,
                            hidden_dim=256, num_hidden_layers=2).to(DEVICE); clf.train()

    batch = get_batch(hps, manifest, spk_map, 6)
    wav = batch["wav"]; ref_wav = batch["ref_wav"]; spk_lab = batch["speaker_label"]
    print(f" data: wav={tuple(wav.shape)} ref_wav={tuple(ref_wav.shape)} labels={spk_lab.tolist()}")

    c, spec, wav_cropped = compute_content_and_spec(hps, wavlm, wav)
    mel = spec_to_mel(hps, spec)
    seg = hps.train.segment_size; seg_f = seg // hop
    print(f" content={tuple(c.shape)} spec={tuple(spec.shape)} mel={tuple(mel.shape)}")

    y_hat, ids_slice, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q), g = net_g(c, spec, ref_wav)
    print(f" y_hat={tuple(y_hat.shape)} g={tuple(g.shape)}")
    y_mel = commons.slice_segments(mel, ids_slice, seg_f)
    y_hat_mel = wav_to_mel(hps, y_hat.squeeze(1))
    y = commons.slice_segments(wav_cropped.unsqueeze(1), ids_slice * hop, seg)

    # discriminator step
    yr, yg, _, _ = net_d(y, y_hat.detach())
    loss_disc, _, _ = discriminator_loss(yr, yg)
    loss_disc.backward()
    assert has_grad(net_d), "discriminator got no grad"
    print(f" disc loss={loss_disc.item():.3f}  disc grad OK")
    net_d.zero_grad()

    # generator + AAM speaker-classification step
    yr, yg, fr, fg = net_d(y, y_hat)
    loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
    loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
    loss_fm = feature_loss(fr, fg)
    loss_gen, _ = generator_loss(yg)
    logits = clf(g.squeeze(-1).float(), spk_lab)
    loss_spk = F.cross_entropy(logits, spk_lab)
    total = loss_gen + loss_fm + loss_mel + loss_kl + loss_spk
    total.backward()
    print(f" gen total={total.item():.3f} (mel={loss_mel.item():.2f} kl={loss_kl.item():.2f} "
          f"fm={loss_fm.item():.2f} gen={loss_gen.item():.2f} aam_ce={loss_spk.item():.2f})")

    assert has_grad(speaker.adapter), "adapter got NO grad in stage1"
    assert no_grad_all(speaker.ecapa), "ECAPA got grad in stage1 (should be frozen)"
    assert has_grad(net_g.dec), "decoder (backbone) got no grad in stage1"
    assert has_grad(net_g.enc_q), "enc_q (backbone) got no grad in stage1"
    assert has_grad(clf), "AAM classifier got no grad"
    print(" grad flow: adapter=YES  ecapa=NONE(frozen)  backbone(dec,enc_q)=YES  aam=YES  -> OK")


def check_stage2(hps, manifest):
    print("\n=== STAGE 2 (in-graph VC cycle + SupCon/MoCo, adapter-only) ===")
    spk_map, n_spk = build_speaker_label_map([manifest], "speaker_id")
    hop = hps.data.hop_length
    wavlm = ToyContent(hop)
    speaker = build_speaker_module(hps)
    net_g = build_synthesizer(hps, speaker).to(DEVICE)

    # Freeze everything except the adapter.
    net_g.eval(); net_g.requires_grad_(False)
    adapter = net_g.speaker.adapter
    adapter.requires_grad_(True); adapter.train()
    momentum = MomentumModule(adapter, momentum=0.99).to(DEVICE)
    queue = MoCoQueue(dim=hps.model.gin_channels, size=64, device=DEVICE)

    batch = get_batch(hps, manifest, spk_map, 6)
    wav = batch["wav"]; ref_wav = batch["ref_wav"]; spk_lab = batch["speaker_label"]
    spk_list = spk_lab.tolist(); lang_list = batch["language_label"].tolist()

    with torch.no_grad():
        content = wavlm(wav)
        ecapa_ref = net_g.speaker.extract_ecapa(ref_wav)

    g_real = adapter(ecapa_ref)
    g_cond = g_real.unsqueeze(-1)

    # identity gen + recon
    c_id = net_g.convert(content, g_cond)
    id_spk = adapter(net_g.speaker.extract_ecapa(c_id.squeeze(1)))
    t = min(wav.size(-1), c_id.size(-1))
    recon = F.l1_loss(wav_to_mel(hps, wav[..., :t]), wav_to_mel(hps, c_id.squeeze(1)[..., :t]))

    # cross gen (different speaker content)
    partners = []
    for i in range(len(spk_list)):
        cand = [j for j in range(len(spk_list)) if spk_list[j] != spk_list[i]]
        partners.append(cand[0] if cand else i)
    c_cross = net_g.convert(content[torch.tensor(partners)], g_cond)
    cross_spk = adapter(net_g.speaker.extract_ecapa(c_cross.squeeze(1)))
    print(f" c_id={tuple(c_id.shape)} c_cross={tuple(c_cross.shape)} partners={partners}")

    query = F.normalize(torch.cat([g_real, id_spk, cross_spk], dim=0), dim=1)
    q_labels = torch.cat([spk_lab, spk_lab, spk_lab], dim=0)
    with torch.no_grad():
        g_key = F.normalize(momentum.module(ecapa_ref), dim=1)
    loss = supcon_loss(query, q_labels, g_key, spk_lab, 0.07) + recon
    loss.backward()
    print(f" loss={loss.item():.4f} (supcon+recon)  query={tuple(query.shape)} keys={tuple(g_key.shape)}")

    assert has_grad(adapter), "adapter got NO grad in stage2"
    assert no_grad_all(net_g.dec), "decoder got grad in stage2 (should be frozen)"
    assert no_grad_all(net_g.flow), "flow got grad in stage2 (should be frozen)"
    assert no_grad_all(net_g.enc_q), "enc_q got grad in stage2 (should be frozen)"
    assert no_grad_all(net_g.speaker.ecapa), "ECAPA got grad in stage2 (should be frozen)"
    print(" grad flow: adapter=YES  dec/flow/enc_q=NONE(frozen)  ecapa=NONE(frozen)  -> OK")

    momentum.update(adapter); queue.enqueue(g_key, spk_lab)
    print(f" momentum update + queue enqueue OK (queue.filled={queue.filled})")


def check_trainer_loops(hps, manifest):
    print("\n=== INTEGRATION: real trainer loops (2 steps each), WavLM stubbed ===")
    import freevc_lase.training.stage1_trainer as s1
    import freevc_lase.training.stage2_trainer as s2
    stub = ToyContent(hps.data.hop_length)
    s1.build_wavlm = lambda hps, device: stub
    s2.build_wavlm = lambda hps, device: stub

    # stage1_exp2 (with AAM classification)
    h1 = toy_hps(manifest)
    h1.train.stage = "stage1"; h1.train.exp = "exp2"
    h1.train.speaker_classification = True
    h1.train.out_dir = str(Path(manifest).parent / "out_stage1")
    s1.train_stage1(h1)
    ckpt = sorted((Path(h1.train.out_dir) / "checkpoints").glob("*.pt"))
    print(f" stage1 loop completed, checkpoints: {[p.name for p in ckpt]}")

    # stage2 from that checkpoint
    h2 = toy_hps(manifest)
    h2.train.stage = "stage2"; h2.train.exp = "exp1"
    h2.train.out_dir = str(Path(manifest).parent / "out_stage2")
    h2.stage2 = type(h1.train)(
        init_ckpt=str(ckpt[-1]), n_speakers=2, n_utts_per_speaker=2, num_batches=2,
        lr=1e-4, temperature=0.07, queue_size=64, momentum=0.99,
        c_supcon=1.0, c_recon=1.0, use_identity=True, use_cross=True, max_steps=2,
    )
    s2.train_stage2(h2)
    print(" stage2 loop completed")


def main():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        manifest = make_toy_data(root)
        hps = toy_hps(manifest)
        print(f"[toy] data at {root}, manifest={manifest}")
        check_stage1(hps, manifest)
        check_stage2(hps, manifest)
        check_trainer_loops(hps, manifest)
    print("\nALL TOY CHECKS PASSED ✓")


if __name__ == "__main__":
    main()
