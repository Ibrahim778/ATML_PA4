"""Device, seeding, CUDA-synchronised timing, peak memory, environment record, model loading."""
import json
import os
import platform
import random
import subprocess
import time
from contextlib import contextmanager

import numpy as np
import torch

from common.io import read_json, repo_path


# ----------------------------------------------------------------------------- device / seeds
def get_device(cfg=None):
    want = (cfg or {}).get("device", "auto")
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ----------------------------------------------------------------------------- timing / memory
def sync(device=None):
    if torch.cuda.is_available() and (device is None or torch.device(device).type == "cuda"):
        torch.cuda.synchronize()


@contextmanager
def timed(store: dict, key: str, device=None, synchronize=True):
    """Accumulate wall time of the block into store[key] (seconds), CUDA-synchronised on both ends."""
    if synchronize:
        sync(device)
    t0 = time.perf_counter()
    yield
    if synchronize:
        sync(device)
    store[key] = store.get(key, 0.0) + time.perf_counter() - t0


def bench(fn, warmup=3, reps=10, device=None):
    """Run fn() warmup times, then time `reps` synchronised calls. Returns list of milliseconds."""
    for _ in range(warmup):
        fn()
    sync(device)
    out = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        out.append((time.perf_counter() - t0) * 1e3)
    return out


def summarize_ms(xs):
    a = np.asarray(xs, dtype=float)
    return {"unit": "ms", "n": int(a.size), "mean": float(a.mean()), "median": float(np.median(a)),
            "std": float(a.std(ddof=1)) if a.size > 1 else 0.0, "min": float(a.min()), "max": float(a.max())}


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_mem():
    """Peak allocated / reserved GPU memory since the last reset_peak(), in bytes (None off-CUDA)."""
    if not torch.cuda.is_available():
        return {"peak_allocated_bytes": None, "peak_reserved_bytes": None}
    return {"peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved())}


def free_cuda():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- environment record
def env_record(extra=None) -> dict:
    import transformers
    try:
        import huggingface_hub
        hub = huggingface_hub.__version__
    except ImportError:
        hub = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_path("."),
                                         stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        commit = None
    rec = {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "torch_cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "transformers": transformers.__version__, "huggingface_hub": hub,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "cuda_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "git_commit": commit, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hf_revisions": hf_revisions(),
    }
    if extra:
        rec.update(extra)
    return rec


# ----------------------------------------------------------------------------- model loading
_REV_KEYS = {"Qwen/Qwen2.5-1.5B": "model_base", "Qwen/Qwen2.5-1.5B-Instruct": "model_target",
             "Qwen/Qwen2.5-0.5B-Instruct": "model_draft"}


def hf_revisions():
    """Revisions locked by the course setup script (copied to ids/ by scripts.fetch_data)."""
    for p in ("ids/local_source_revisions.json", "data/atml-pa4-datasets/data/local_source_revisions.json"):
        obj = read_json(p)
        if obj:
            return obj.get("revisions", obj)
    return {}


def model_revision(model_id):
    return hf_revisions().get(_REV_KEYS.get(model_id, ""), None)


def load_tokenizer(model_id):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_id, revision=model_revision(model_id), use_fast=True)


def load_model(model_id, device, dtype=torch.float16, attn="sdpa", path=None):
    """Load a causal LM in eval mode. `path` (a local merged checkpoint) overrides the Hub id."""
    from transformers import AutoModelForCausalLM
    src = str(path) if path else model_id
    kw = {} if path else {"revision": model_revision(model_id)}
    # torch_dtype (not dtype) is the keyword the course setup script uses with transformers 4.57.1
    m = AutoModelForCausalLM.from_pretrained(src, torch_dtype=dtype, attn_implementation=attn, **kw)
    m.requires_grad_(False)          # frozen everywhere (LoRA adapters added later are trainable)
    return m.to(device).eval()


def model_provenance(model, tok=None):
    cfg = model.config
    return {"model_id": getattr(cfg, "_name_or_path", None), "revision": model_revision(getattr(cfg, "_name_or_path", "")),
            "dtype": str(next(model.parameters()).dtype), "attn_implementation": getattr(cfg, "_attn_implementation", None),
            "tokenizer": getattr(tok, "name_or_path", None)}


def dump(obj):
    return json.dumps(obj, indent=2, default=str)
