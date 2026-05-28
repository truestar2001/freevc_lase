"""Stage-2 trainer: language-agnostic speaker embedding via SupCon + MoCo over an
in-graph FreeVC voice-conversion cycle.

Per step (batch = n_speakers x n_utts_per_speaker real utterances):
  - real query:     g_real_i = adapter(ECAPA(ref_i))                      (label i)
  - identity gen:   C_ii = convert(content_i, g_real_i); recon vs wav_i   (label i)
  - cross gen:      C_ij = convert(content_j, g_real_i), j: other speaker (label i)
  - re-encode generated waveforms: adapter(ECAPA(C))  -> queries
  - keys: momentum_adapter(ECAPA(ref)) for the batch + MoCo queue
  - SupCon pulls same-speaker queries/keys together across languages.

Only the adapter is trained. ECAPA, WavLM, and the FreeVC backbone are frozen;
gradient still flows through them (frozen params, no update) to reach the adapter
on both the generation side (g) and the re-encode side (C_spk).
"""

import random
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..config import HParams
from ..data.dataset import AudioManifestDataset, collate_batch, SpeakerBatchSampler
from ..data.manifest import build_speaker_label_map
from .common import build_speaker_module, build_synthesizer, build_wavlm, wav_to_mel
from .losses_contrastive import supcon_loss, MoCoQueue, MomentumModule


def _choose_partners(speaker_labels: List[int], language_labels: List[int]) -> List[int]:
    """For each i pick j != i with a different speaker, preferring a different
    language pseudo-label. Falls back to any different-speaker index."""
    n = len(speaker_labels)
    partners = []
    for i in range(n):
        diff_spk = [j for j in range(n) if speaker_labels[j] != speaker_labels[i]]
        if not diff_spk:
            partners.append(i)
            continue
        diff_lang = [j for j in diff_spk if language_labels[j] != language_labels[i]]
        pool = diff_lang if diff_lang else diff_spk
        partners.append(random.choice(pool))
    return partners


def _crop_min_mel(hps, a_wav, b_wav):
    t = min(a_wav.size(-1), b_wav.size(-1))
    return wav_to_mel(hps, a_wav[..., :t]), wav_to_mel(hps, b_wav[..., :t])


def train_stage2(hps: HParams) -> None:
    torch.manual_seed(hps.get("seed", 1234))
    device = torch.device(hps.train.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(hps.train.out_dir)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)

    st = hps.stage2
    speaker_id_to_idx, _ = build_speaker_label_map(
        [hps.data.train_manifest], hps.data.get("speaker_id_key", "speaker_id")
    )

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
    sampler = SpeakerBatchSampler(
        train_set.entries,
        n_speakers=st.get("n_speakers", 8),
        n_utts_per_speaker=st.get("n_utts_per_speaker", 2),
        speaker_id_key=hps.data.get("speaker_id_key", "speaker_id"),
        num_batches=st.get("num_batches"),
        seed=hps.get("seed", 1234),
    )
    train_loader = DataLoader(
        train_set,
        batch_sampler=sampler,
        num_workers=hps.train.get("num_workers", 8),
        pin_memory=True,
        collate_fn=collate_batch,
    )

    wavlm = build_wavlm(hps, device)
    speaker = build_speaker_module(hps)
    net_g = build_synthesizer(hps, speaker).to(device)

    init_ckpt = st.get("init_ckpt")
    if init_ckpt:
        payload = torch.load(init_ckpt, map_location="cpu")
        missing, unexpected = net_g.load_state_dict(payload["net_g"], strict=False)
        print(f"[stage2] loaded stage1 net_g from {init_ckpt} "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")
    else:
        print("[stage2] WARNING: no init_ckpt; training adapter on an untrained backbone")

    # Freeze everything except the adapter.
    net_g.eval()
    net_g.requires_grad_(False)
    adapter = net_g.speaker.adapter
    adapter.requires_grad_(True)
    adapter.train()

    momentum = MomentumModule(adapter, momentum=st.get("momentum", 0.999)).to(device)
    queue = MoCoQueue(dim=hps.model.gin_channels, size=st.get("queue_size", 8192), device=device)

    optim = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad],
        lr=st.get("lr", 1e-4),
        betas=hps.train.get("betas", [0.9, 0.999]),
        weight_decay=st.get("weight_decay", 0.0),
    )

    temperature = st.get("temperature", 0.07)
    c_supcon = st.get("c_supcon", 1.0)
    c_recon = st.get("c_recon", 1.0)
    use_identity = st.get("use_identity", True)
    use_cross = st.get("use_cross", True)
    max_steps = st.get("max_steps", 100000)
    log_interval = hps.train.get("log_interval", 100)
    save_interval = hps.train.get("save_interval", 10000)

    global_step = 0
    for epoch in range(hps.train.get("epochs", 100000)):
        sampler.set_epoch(epoch)
        for batch in train_loader:
            wav = batch["wav"].to(device, non_blocking=True)
            ref_wav = batch["ref_wav"].to(device, non_blocking=True)
            spk_lab = batch["speaker_label"].to(device, non_blocking=True)
            spk_list = batch["speaker_label"].tolist()
            lang_list = batch["language_label"].tolist()

            with torch.no_grad():
                content = wavlm(wav)                       # [B, 1024, T]
                ecapa_ref = net_g.speaker.extract_ecapa(ref_wav)  # [B, ecapa_dim]

            # Online real-speaker embedding (gradient to adapter); also conditions generation.
            g_real = adapter(ecapa_ref)                    # [B, gin]
            g_cond = g_real.unsqueeze(-1)                  # [B, gin, 1]

            queries = [g_real]
            q_labels = [spk_lab]

            recon_loss = wav.new_tensor(0.0)
            if use_identity:
                c_id = net_g.convert(content, g_cond)      # [B,1,T*hop]
                id_spk = net_g.speaker.adapter(net_g.speaker.extract_ecapa(c_id.squeeze(1)))
                queries.append(id_spk)
                q_labels.append(spk_lab)
                mel_t, mel_h = _crop_min_mel(hps, wav, c_id.squeeze(1))
                recon_loss = F.l1_loss(mel_t, mel_h)

            if use_cross:
                partners = _choose_partners(spk_list, lang_list)
                content_partner = content[torch.tensor(partners, device=device)]
                c_cross = net_g.convert(content_partner, g_cond)  # speaker=i, content=partner
                cross_spk = net_g.speaker.adapter(net_g.speaker.extract_ecapa(c_cross.squeeze(1)))
                queries.append(cross_spk)
                q_labels.append(spk_lab)

            query = F.normalize(torch.cat(queries, dim=0), dim=1)
            query_labels = torch.cat(q_labels, dim=0)

            # Keys: momentum embedding of real refs (anchor) + queue.
            with torch.no_grad():
                g_key = F.normalize(momentum.module(ecapa_ref), dim=1)
            q_feats, q_lbls = queue.get()
            if q_feats.size(0) > 0:
                keys = torch.cat([g_key, q_feats], dim=0)
                key_labels = torch.cat([spk_lab, q_lbls], dim=0)
            else:
                keys = g_key
                key_labels = spk_lab

            loss_supcon = supcon_loss(query, query_labels, keys, key_labels, temperature)
            loss = c_supcon * loss_supcon + c_recon * recon_loss

            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapter.parameters(), hps.train.get("clip_grad_norm", 5.0))
            optim.step()

            momentum.update(adapter)
            queue.enqueue(g_key, spk_lab)

            if global_step % log_interval == 0:
                print(f"[stage2] epoch={epoch} step={global_step} "
                      f"supcon={loss_supcon.item():.4f} recon={float(recon_loss):.4f} "
                      f"queue={queue.filled}")

            if global_step % save_interval == 0 and global_step > 0:
                _save(out_dir, global_step, net_g, optim, hps)

            global_step += 1
            if global_step >= max_steps:
                _save(out_dir, global_step, net_g, optim, hps)
                print(f"[stage2] done at max_steps={max_steps}")
                return


def _save(out_dir, step, net_g, optim, hps) -> None:
    payload = {
        "global_step": step,
        "net_g": net_g.state_dict(),
        "adapter": net_g.speaker.adapter.state_dict(),
        "optim": optim.state_dict(),
        "config": hps.to_dict(),
    }
    path = out_dir / "checkpoints" / f"step_{step:08d}.pt"
    torch.save(payload, path)
    print(f"[stage2] saved {path}")
