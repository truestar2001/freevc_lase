# FreeVC-LASE — Language-Agnostic Speaker Embedding

FreeVC voice-conversion backbone with its d-vector speaker encoder replaced by a
**frozen WeSpeaker ECAPA-TDNN + trainable adapter**, trained in two stages to
learn a language-agnostic speaker embedding.

This repo is self-contained: FreeVC's model code (`commons`, `modules`,
`mel_processing`, `losses`, `wavlm`) is vendored from `../FreeVC`, and the
ECAPA-TDNN is ported from `../BiCodec` (which uses the WeSpeaker architecture).
The original `../FreeVC` and `../BiCodec` are reference only.

## Architecture

```
content:  wav -> WavLM-Large (frozen) -> enc_p                  (speaker-independent)
speaker:  ref_wav -> ECAPA-TDNN (frozen) -> Adapter -> g (256)  (the only thing we train in stage 2)
synth:    enc_q(spec, g) -> flow(g) -> dec(g) -> waveform       (FreeVC / VITS backbone)
```

- `g` (256-dim) conditions enc_q, flow and dec (FreeVC `gin_channels=256`).
- ECAPA: WeSpeaker `ecapa-tdnn512` (80-dim kaldi fbank, ASTP, 192-dim embed),
  loaded from the VoxCeleb2-dev-only checkpoint, frozen.
- Adapter: a plain residual MLP (192→512→256). Richer variants (e.g. a
  transformer block) can be dropped in behind the same interface later.

## Experiments

| Exp | Stage | What |
|-----|-------|------|
| `stage1_exp1` | 1 | Cold-start FreeVC on VoxCeleb2-dev: frozen ECAPA + trainable adapter + full backbone. VITS losses (mel + KL + adversarial + feature-matching). |
| `stage1_exp2` | 1 | `stage1_exp1` + speaker-classification loss on `g`. |
| `stage2_exp1` | 2 | Contrastive (SupCon + MoCo + in-graph VC cycle). Backbone + ECAPA frozen, **only the adapter trains**. |

Stage 1 trains the FreeVC backbone to the FreeVC paper's training budget (set
`train.max_steps`), then stage 2 starts from that checkpoint.

### Stage-2 cycle (per step, batch = `n_speakers` × `n_utts_per_speaker`)
- real query:    `g_i = adapter(ECAPA(ref_i))`                         (label i)
- identity gen:  `C_ii = convert(content_i, g_i)`, recon vs `wav_i`     (label i)
- cross gen:     `C_ij = convert(content_j, g_i)`, j = other speaker    (label i)
- re-encode `C` with `adapter(ECAPA(C))` → queries
- keys = momentum-adapter(ECAPA(ref)) for the batch + a MoCo queue
- SupCon pulls same-speaker queries/keys together across languages; gradient
  reaches the adapter both on the generation side (`g`) and the re-encode side.

## Setup

```bash
cd freevc_lase
pip install -r requirements.txt
```

Place on the (GPU) server and edit paths in `configs/base.json`:
- `content.wavlm_ckpt` → `WavLM-Large.pt`
- `speaker.ecapa_ckpt` → VoxCeleb2-dev WeSpeaker ECAPA checkpoint (`avg_model.pt`)
- `data.train_manifest` / `data.valid_manifest`

## Data prep

```bash
# 1) Build a manifest from the VoxCeleb2-dev audio tree
python scripts/build_manifest.py \
  --audio-root /shared/NAS_HDD/yoon/lase/voxceleb2/audio/train/aac \
  --output data/manifests/voxceleb2_dev.jsonl \
  --valid-per-speaker 3 \
  --train-output data/manifests/voxceleb2_dev_train.jsonl \
  --valid-output data/manifests/voxceleb2_dev_valid.jsonl

# 2) Add language pseudo-labels (VoxLingua107 SLR, one language per video)
python scripts/lang_pseudo_label.py \
  --input  data/manifests/voxceleb2_dev_train.jsonl \
  --output data/manifests/voxceleb2_dev_train.jsonl
```

## Train

```bash
./train_stage1_exp1.sh      # stage 1, exp1
./train_stage1_exp2.sh      # stage 1, exp2
# set stage2.init_ckpt in configs/stage2_exp1.json to a stage-1 checkpoint, then:
./train_stage2_exp1.sh      # stage 2, exp1
```

## Assumptions & things to verify on the server

These are choices made without the data/checkpoints at hand — verify before long runs:

1. **ECAPA checkpoint keys.** `SpeakerModule.load_ecapa_checkpoint` uses
   `strict=False` and prints missing/unexpected keys. The WeSpeaker
   `wespeaker-ecapa-tdnn512-LM` weights should match this port (same WeSpeaker
   architecture), but confirm the file name (`avg_model.pt`) and whether a key
   `prefix_strip` (e.g. `"module."`) is needed by reading the diagnostics on the
   first run. The embedding must be 192-dim.
2. **WavLM content, on-the-fly.** Content is extracted live (frozen WavLM) rather
   than precomputed. **FreeVC's SR (spectrogram-resize) augmentation is NOT
   applied** — it needs an offline vocoder pass and is important for
   content/speaker disentanglement. `content.sr_time_perturb` is only a crude
   time-domain approximation and is off by default. For a faithful run, precompute
   SR-augmented WavLM features with FreeVC's `preprocess_sr.py` and load them.
3. **Single-GPU trainers.** No DDP yet. VoxCeleb2-dev is large; expect long
   stage-1 training. DDP can be added to the trainers later.
4. **Cold-start on VoxCeleb2.** FreeVC was trained on clean VCTK; VoxCeleb2 is
   noisy and multilingual. Cold-start quality is a research risk; monitor mel/KL.
5. **Fixed-length clips.** Training uses fixed `clip_frames` (128 ≈ 2.56 s) clips
   instead of FreeVC's length bucketing — simpler, slightly less data-efficient.
6. **fbank differentiability.** Stage-2 needs gradient through `fbank(C)`;
   `dither=0.0` keeps kaldi fbank deterministic/differentiable.
7. **Stage-2 trains only the adapter** (per design). ECAPA frozen → the adapter
   is the entire trainable speaker surface. If language invariance saturates,
   consider a richer adapter or unfreezing ECAPA in a later experiment.
8. **Language labels** are required for the stage-2 cross-lingual sampler's
   preference; without them it falls back to "different speaker" only.
```
