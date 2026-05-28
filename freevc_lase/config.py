"""Config loading for freevc_lase.

JSON configs with optional single-parent inheritance via a top-level
``"base"`` key (path relative to the child config). Child values are
deep-merged over the parent. Access is attribute-style (``hps.train.lr``)
to stay compatible with the vendored FreeVC code.
"""

import json
from pathlib import Path
from typing import Any, Dict


class HParams:
    def __init__(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if isinstance(value, dict):
                value = HParams(**value)
            self[key] = value

    def keys(self):
        return self.__dict__.keys()

    def items(self):
        return self.__dict__.items()

    def values(self):
        return self.__dict__.values()

    def get(self, key, default=None):
        return self.__dict__.get(key, default)

    def __len__(self):
        return len(self.__dict__)

    def __getitem__(self, key):
        return self.__dict__[key]

    def __setitem__(self, key, value):
        self.__dict__[key] = value

    def __contains__(self, key):
        return key in self.__dict__

    def __repr__(self):
        return self.__dict__.__repr__()

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for key, value in self.__dict__.items():
            out[key] = value.to_dict() if isinstance(value, HParams) else value
        return out


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config_dict(config_path: str) -> Dict[str, Any]:
    path = Path(config_path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    base_rel = cfg.pop("base", None)
    if base_rel is not None:
        base_path = (path.parent / base_rel).resolve()
        base_cfg = load_config_dict(str(base_path))
        cfg = _deep_merge(base_cfg, cfg)
    return cfg


def load_hparams(config_path: str) -> HParams:
    return HParams(**load_config_dict(config_path))
