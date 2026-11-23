"""Calibration statistics from the unchanged FP16 model on the 128 x 512 C4 calibration manifest.

For every block and every distinct projection input (q/k/v share `attn_in`, gate/up share `mlp_in`):
  * col_sqnorm[j] = sum_t x_tj^2   (Wanda: ||X_j||_2 = sqrt(col_sqnorm[j]))
  * col_absmean[j] = mean_t |x_tj|  (AWQ activation statistic)
  * X: a fixed subsample of calibration token inputs (FP16, CPU) for layer-output error and the AWQ
    scale search. The token subsample (sequence, position) is drawn once with seed 6304 and saved.

All statistics come from ONE pass of the dense FP16 model (one-shot, not the layer-sequential
propagation through already-pruned layers used in the Wanda/AWQ reference code; see README).
"""
import time

import numpy as np
import torch

from common.io import repo_path, write_json
from task1_compress.compress import PROJ_INPUT, blocks, linear
from task1_compress.evaluate import load_sequences

# one hook per distinct projection input (q/k/v share attn_in, gate/up share mlp_in)
INPUT_OF = {"attn_in": "q_proj", "o_in": "o_proj", "mlp_in": "gate_proj", "down_in": "down_proj"}


@torch.no_grad()
def collect(model, cfg, device):
    seqs = load_sequences(cfg, "calibration")
    assert len(seqs) == 128 and all(len(s) == 512 for s in seqs)
    n_keep = cfg["calib"]["error_tokens"]
    rng = np.random.default_rng(cfg["seed"])
    flat = np.sort(rng.choice(len(seqs) * 512, size=n_keep, replace=False))
    keep_by_seq = {}
    for f in flat:
        keep_by_seq.setdefault(int(f // 512), []).append(int(f % 512))
    stats, hooks = {}, []
    cur = {"seq": None}

    def make_hook(layer, key):
        def hook(mod, inp):
            x = inp[0].detach()
            x2 = x.reshape(-1, x.shape[-1]).float()
            st = stats.setdefault((layer, key), {"sq": torch.zeros(x2.shape[1], device=x.device, dtype=torch.float64),
                                                 "abs": torch.zeros(x2.shape[1], device=x.device, dtype=torch.float64),
                                                 "n": 0, "X": []})
            st["sq"] += x2.pow(2).sum(0).double()
            st["abs"] += x2.abs().sum(0).double()
            st["n"] += x2.shape[0]
            for b, si in enumerate(cur["seq"]):
                pos = keep_by_seq.get(si)
                if pos:
                    st["X"].append(x[b, pos].half().cpu())
        return hook

    for li, _ in enumerate(blocks(model)):
        for key, proj in INPUT_OF.items():
            hooks.append(linear(model, li, proj).register_forward_pre_hook(make_hook(li, key)))
    t0 = time.perf_counter()
    bs = 8
    for i in range(0, len(seqs), bs):
        cur["seq"] = list(range(i, min(i + bs, len(seqs))))
        model(input_ids=torch.tensor(seqs[i:i + bs], device=device), use_cache=False)
    for h in hooks:
        h.remove()
    out = {}
    for (li, key), st in stats.items():
        out[f"{li}.{key}"] = {"col_sqnorm": st["sq"].float().cpu(), "col_absmean": (st["abs"] / st["n"]).float().cpu(),
                              "n_tokens": st["n"], "X": torch.cat(st["X"], 0)}
    elapsed = time.perf_counter() - t0
    meta = {"n_sequences": len(seqs), "tokens_per_sequence": 512, "n_tokens": len(seqs) * 512,
            "error_tokens": n_keep, "subsample_seed": cfg["seed"], "subsample_flat_index": flat.tolist(),
            "calibration_forward_seconds": elapsed, "source": cfg["data"]["calibration"]}
    return out, meta


def load_or_collect(model, cfg, device):
    p = repo_path(cfg["calib"]["stats_file"])
    if p.exists():
        obj = torch.load(p, map_location="cpu", weights_only=False)
        return obj["stats"], obj["meta"]
    stats, meta = collect(model, cfg, device)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"stats": stats, "meta": meta}, p)
    write_json("results/task1/calibration_meta.json", meta)
    return stats, meta


def input_key(layer, proj):
    return f"{layer}.{PROJ_INPUT[proj]}"
