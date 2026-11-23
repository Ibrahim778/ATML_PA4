"""Config loading and small file helpers shared by all tasks."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(*parts) -> Path:
    """Resolve a path relative to the repository root (absolute paths pass through)."""
    p = Path(*parts)
    return p if p.is_absolute() else REPO_ROOT / p


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_yaml(path) -> dict:
    """Load a YAML config; a `base_config` key is loaded first and deep-merged underneath."""
    with open(repo_path(path)) as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("base_config", None)
    return _deep_merge(load_yaml(base), cfg) if base else cfg


def config_hash(obj, n=10) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:n]


def ensure_dir(p) -> Path:
    p = repo_path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _open(path, mode):
    path = repo_path(path)
    return gzip.open(path, mode + "t", encoding="utf-8") if str(path).endswith(".gz") else open(path, mode, encoding="utf-8")


def read_jsonl(path):
    with _open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def iter_jsonl(path):
    with _open(path, "r") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path, rows, append=False):
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _open(path, "a" if append else "w") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(o):
    try:
        import numpy as np
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:
        pass
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path, obj):
    path = repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, default=_json_default)
    os.replace(tmp, path)


def read_json(path, default=None):
    path = repo_path(path)
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def course_file(cfg, *parts) -> Path:
    """Path inside the course data folder (data/atml-pa4-datasets/data/...)."""
    return repo_path(cfg["paths"]["course_data"], *parts)
