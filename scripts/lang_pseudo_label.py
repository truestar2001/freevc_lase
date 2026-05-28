#!/usr/bin/env python3
"""Add language pseudo-labels to a manifest using a VoxLingua107 SLR model.

Follows "Disentangled Representation Learning for Multilingual Speaker
Recognition" (arXiv:2211.00437): a Spoken Language Recognition model pretrained
on VoxLingua107 assigns a language pseudo-label, assuming one language per video
(one representative utterance is sampled per video and its label is propagated to
all utterances of that video).

Uses SpeechBrain's `speechbrain/lang-id-voxlingua107-ecapa` (ECAPA-TDNN, 107
languages). Requires `speechbrain` installed on the machine with the audio.

Usage:
    python scripts/lang_pseudo_label.py \
        --input data/manifests/voxceleb2_dev.jsonl \
        --output data/manifests/voxceleb2_dev.lang.jsonl \
        --source speechbrain/lang-id-voxlingua107-ecapa \
        --savedir /shared/NAS_HDD/yoon/lase/pretrained/voxlingua107_ecapa
"""

import argparse
import json
from collections import defaultdict


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--source", type=str, default="speechbrain/lang-id-voxlingua107-ecapa")
    parser.add_argument("--savedir", type=str, default="pretrained/voxlingua107_ecapa")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--utts-per-video", type=int, default=1,
                        help="How many utterances per video to classify (majority vote).")
    parser.add_argument("--speaker-key", type=str, default="speaker_id")
    parser.add_argument("--video-key", type=str, default="video_id")
    args = parser.parse_args()

    import torch
    from speechbrain.inference.classifiers import EncoderClassifier

    classifier = EncoderClassifier.from_hparams(
        source=args.source, savedir=args.savedir,
        run_opts={"device": args.device},
    )

    entries = load_jsonl(args.input)

    # Group utterance indices by (speaker, video).
    groups = defaultdict(list)
    for i, e in enumerate(entries):
        key = (e.get(args.speaker_key, ""), e.get(args.video_key, ""))
        groups[key].append(i)

    def classify(path: str) -> str:
        signal = classifier.load_audio(path)
        out = classifier.classify_batch(signal.unsqueeze(0))
        text_lab = out[3][0]  # e.g. "en: English"
        return str(text_lab).split(":")[0].strip()

    n_videos = len(groups)
    for vi, (key, idxs) in enumerate(groups.items(), 1):
        votes = defaultdict(int)
        for j in idxs[: max(1, args.utts_per_video)]:
            try:
                votes[classify(entries[j]["audio_filepath"])] += 1
            except Exception as exc:  # noqa: BLE001
                print(f"[lang] classify failed for {entries[j]['audio_filepath']}: {exc}")
        lang = max(votes.items(), key=lambda kv: kv[1])[0] if votes else "unk"
        for j in idxs:
            entries[j]["language"] = lang
        if vi % 1000 == 0:
            print(f"[lang] {vi}/{n_videos} videos labeled")

    with open(args.output, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[lang] wrote {len(entries)} entries with language labels to {args.output}")


if __name__ == "__main__":
    main()
