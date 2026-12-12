"""YAML config loading with overlays, CLI overrides and a stable hash.

Undecided protocol values are stored as the string ``TBD``. Code must read them
through :func:`require`, which refuses to continue until a value is supplied by
an overlay file or a ``key.path=value`` override. Nothing is silently defaulted.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import yaml

TBD = "TBD"
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config" / "default.yaml"


class ConfigError(ValueError):
    pass


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _set(cfg: dict, dotted: str, value) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if not isinstance(node.get(k), dict):
            raise ConfigError(f"override '{dotted}': '{k}' is not an existing section")
        node = node[k]
    if keys[-1] not in node:
        raise ConfigError(f"override '{dotted}': unknown key (typo guard)")
    node[keys[-1]] = value


def load_config(files=None, overrides=None) -> dict:
    """Load default.yaml, then overlay ``files`` in order, then ``a.b=c`` overrides."""
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    for f in files or []:
        cfg = _merge(cfg, yaml.safe_load(Path(f).read_text(encoding="utf-8")) or {})
    for ov in overrides or []:
        if "=" not in ov:
            raise ConfigError(f"override must be key.path=value, got '{ov}'")
        k, v = ov.split("=", 1)
        _set(cfg, k.strip(), yaml.safe_load(v))
    return cfg


def get(cfg: dict, dotted: str):
    node = cfg
    for k in dotted.split("."):
        if not isinstance(node, dict) or k not in node:
            raise ConfigError(f"missing config key '{dotted}'")
        node = node[k]
    return node


def _has_tbd(v) -> bool:
    if isinstance(v, dict):
        return any(_has_tbd(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return any(_has_tbd(x) for x in v)
    return v == TBD


def require(cfg: dict, dotted: str):
    """Return a decided value; raise if it (or anything inside it) is still TBD."""
    v = get(cfg, dotted)
    if _has_tbd(v):
        raise ConfigError(
            f"'{dotted}' is undecided (TBD). Supply it with an overlay config "
            f"(-c file.yaml) or an override ({dotted}=<value>)."
        )
    return v


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def add_cli(parser) -> None:
    parser.add_argument("-c", "--config", action="append", default=[], help="overlay YAML (repeatable)")
    parser.add_argument("-o", "--override", action="append", default=[], help="key.path=value (repeatable)")
