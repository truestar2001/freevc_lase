#!/usr/bin/env python3
"""Build a JSONL manifest from a VoxCeleb2-dev-style audio tree.

Expected layout (matches the paths in the repo's existing manifests)::

    <audio_root>/.../id#####/<video_id>/<segment>.wav

Each line: {"audio_filepath", "speaker_id", "video_id"}. Run
scripts/lang_pseudo_label.py afterward to add the "language" field.

Usage:
    python scripts/build_manifest.py \
        --audio-root /shared/NAS_HDD/yoon/lase/voxceleb2/audio/train/aac \
        --output data/manifests/voxceleb2_dev.jsonl \
        --ext wav \
        --valid-per-speaker 3 \
        --train-output data/manifests/voxceleb2_dev_train.jsonl \
        --valid-output data/manifests/voxceleb2_dev_valid.jsonl
"""

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

SPK_RE = re.compile(r"^id\d+$")


def parse_speaker_video(rel_parts):
    """Return (speaker_id, video_id) from path components, or (None, None)."""
    for i, part in enumerate(rel_parts):
        if SPK_RE.match(part):
            video_id = rel_parts[i + 1] if i + 1 < len(rel_parts) - 1 else "unknown"
            return part, video_id
    return None, None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audio-root", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--ext", type=str, default="m4a,wav",
                        help="Comma-separated audio extensions to scan (e.g. 'm4a' or 'm4a,wav').")
    parser.add_argument("--valid-per-speaker", type=int, default=0,
                        help="If >0, hold out this many utterances per speaker for validation.")
    parser.add_argument("--train-output", type=str, default=None)
    parser.add_argument("--valid-output", type=str, default=None)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    audio_root = Path(args.audio_root)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    exts = [e.strip().lstrip(".").lower() for e in args.ext.split(",") if e.strip()]
    audio_files = []
    for e in exts:
        audio_files.extend(audio_root.rglob(f"*.{e}"))

    entries = []
    n_skipped = 0
    for wav_path in sorted(audio_files):
        rel_parts = wav_path.relative_to(audio_root).parts
        speaker_id, video_id = parse_speaker_video((str(audio_root.name),) + rel_parts)
        if speaker_id is None:
            # fall back: speaker = first dir, video = second
            if len(rel_parts) >= 2:
                speaker_id, video_id = rel_parts[0], rel_parts[1]
            else:
                n_skipped += 1
                continue
        entries.append({
            "audio_filepath": str(wav_path),
            "speaker_id": speaker_id,
            "video_id": video_id,
        })

    with open(out_path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[manifest] wrote {len(entries)} entries to {out_path} (skipped {n_skipped})")

    if args.valid_per_speaker > 0 and args.train_output and args.valid_output:
        rng = random.Random(args.seed)
        by_spk = defaultdict(list)
        for e in entries:
            by_spk[e["speaker_id"]].append(e)
        train, valid = [], []
        for sid, items in by_spk.items():
            rng.shuffle(items)
            k = min(args.valid_per_speaker, max(0, len(items) - 1))
            valid.extend(items[:k])
            train.extend(items[k:])
        for path, data in [(args.train_output, train), (args.valid_output, valid)]:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                for e in data:
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"[manifest] split -> train={len(train)} valid={len(valid)}")


if __name__ == "__main__":
    main()
