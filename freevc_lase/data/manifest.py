"""JSONL manifest loading and speaker-label maps.

Manifest is one JSON object per line, e.g.::

    {"audio_filepath": "/abs/path.wav", "speaker_id": "id00012", "language": "en"}

``language`` is optional and is filled in by scripts/lang_pseudo_label.py.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def load_manifest(path: str) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def build_speaker_label_map(
    manifest_paths: List[str], speaker_id_key: str = "speaker_id"
) -> Tuple[Dict[str, int], int]:
    speaker_ids = set()
    for path in manifest_paths:
        for entry in load_manifest(path):
            sid = entry.get(speaker_id_key)
            if sid is not None:
                speaker_ids.add(str(sid))
    sorted_ids = sorted(speaker_ids)
    mapping = {sid: idx for idx, sid in enumerate(sorted_ids)}
    return mapping, len(mapping)


def build_language_label_map(
    manifest_paths: List[str], language_key: str = "language"
) -> Tuple[Dict[str, int], int]:
    langs = set()
    for path in manifest_paths:
        for entry in load_manifest(path):
            lang = entry.get(language_key)
            if lang is not None:
                langs.add(str(lang))
    sorted_langs = sorted(langs)
    mapping = {lang: idx for idx, lang in enumerate(sorted_langs)}
    return mapping, len(mapping)
