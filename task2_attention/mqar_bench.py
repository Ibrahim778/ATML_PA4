"""Part B forward-only inference sweep of the MQAR attention operators (kernel cost, not learnability).

python -m task2_attention.mqar_bench --config configs/task2_attention.yaml

Random FP32 q/k/v (fixed seed) with matched B, H, d_head = 32 at T in {256, 1024, 4096, 8192}; times
the attention operator alone (no projections), records peak allocated memory, and states how each
operator is implemented (dense boolean masks / cumulative prefix tensors are materialised explicitly).
Also writes the theoretical pair counts and state bytes at T = 256 (results/task2/mqar_theoretical.json).
"""
import argparse

import torch
import torch.nn.functional as F

from common.io import load_yaml, write_json, write_jsonl
from common.runtime import bench, env_record, free_cuda, get_device, peak_mem, reset_peak, summarize_ms
from task2_attention.mqar_model import (delta_attention, dilated_mask, linear_attention, theoretical_costs,
                                        topk_attention, window_mask)

IMPL = {
    "dense": "SDPA is_causal (fused kernel when available)",
    "window": "SDPA with an explicit dense (T, T) boolean mask",
    "dilated": "SDPA with an explicit dense (H, T, T) boolean mask",
    "topk": "full T x T scores, topk per row, masked softmax (dense)",
    "linear": "cumulative-sum prefix tensor (B, H, T, d, d) materialised",
    "delta": "Python loop over T (sequential recurrence, state (B, H, d, d))",
}


def op(name, c):
    def f(q, k, v, beta):
        T = q.shape[2]
        if name == "dense":
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if name == "window":
            return F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, c["window"], q.device))
        if name == "dilated":
            m = dilated_mask(T, c["window"], c["dilation"], c["dilated_positions"], q.shape[1], q.device)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
        if name == "topk":
            return topk_attention(q, k, v, c["topk"])
        if name == "linear":
            return linear_attention(q, k, v)
        return delta_attention(q, k, v, beta)
    return f


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task2_attention.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    c, bc = cfg["mqar"], cfg["mqar"]["bench"]
    device = get_device(cfg)
    H, dh = c["n_heads"], c["d_model"] // c["n_heads"]
    write_json("results/task2/mqar_theoretical.json", {f"T{T}": theoretical_costs(c, T) for T in [c["T"], *bc["lengths"]]})
    rows = []
    for T in bc["lengths"]:
        g = torch.Generator().manual_seed(cfg["seed"] + T)
        q, k, v = (torch.randn(bc["B"], H, T, dh, generator=g).to(device) for _ in range(3))
        beta = torch.sigmoid(torch.randn(bc["B"], H, T, generator=g)).to(device)
        for name in IMPL:
            f = op(name, c)
            row = {"op": name, "T": T, "B": bc["B"], "H": H, "d_head": dh, "dtype": "float32", "implementation": IMPL[name]}
            try:
                free_cuda(); reset_peak()
                f(q, k, v, beta)
                row["peak"] = peak_mem()
                reps = bc["reps"] if not (name == "delta" and T > 1024) else 3
                row["fwd_ms"] = summarize_ms(bench(lambda: f(q, k, v, beta), bc["warmup"] if reps > 3 else 1, reps))
                row["status"] = "ok"
            except torch.OutOfMemoryError as e:
                row.update({"status": "oom", "msg": str(e)[:200]})
            rows.append(row)
            print(f"[mqar_bench] T={T} {name}: {row['status']} {row.get('fwd_ms', {}).get('mean')}", flush=True)
        del q, k, v
        free_cuda()
    write_jsonl("results/task2/mqar_bench.jsonl", rows)
    write_json("results/task2/mqar_bench_env.json", env_record())


if __name__ == "__main__":
    main()
