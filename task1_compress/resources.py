"""Measured execution cost of a (dense FP16) model: prefill / decode latency and peak GPU memory.

Every Task 1 condition executes as a dense FP16 model (zeros and fake-quantized weights are stored in
ordinary FP16 tensors and use the same dense kernels), so these numbers measure the dense execution
path; packed / sparse storage is a separately computed estimate (compress.sparse_bytes / quant_bytes).
"""
import time

import torch

from common.runtime import bench, peak_mem, reset_peak, summarize_ms, sync


def _prompt(seqs, L):
    flat = [t for s in seqs for t in s]
    return torch.tensor(flat[:L])[None]


@torch.no_grad()
def measure(model, seqs, cfg, device):
    rc = cfg["resources"]
    out = {"batch_size": 1, "dtype": "float16", "path": "dense FP16 (no sparse / low-bit kernels)"}
    for L in rc["prefill_lengths"]:
        ids = _prompt(seqs, L).to(device)
        reset_peak()
        ms = bench(lambda: model(input_ids=ids, use_cache=True), warmup=rc["warmup"], reps=rc["reps"])
        out[f"prefill_{L}"] = {**summarize_ms(ms), **peak_mem()}
    ids = _prompt(seqs, 512).to(device)
    T = rc["decode_tokens"]

    def decode():
        o = model(input_ids=ids, use_cache=True)
        past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        t0 = time.perf_counter()
        for _ in range(T):
            o = model(input_ids=nxt, past_key_values=past, use_cache=True)
            past, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        sync()
        return (time.perf_counter() - t0) * 1e3

    for _ in range(rc["warmup"]):
        decode()
    reset_peak()
    ms = [decode() for _ in range(rc["reps"])]
    out[f"decode_{T}_after_512"] = {**summarize_ms(ms), "ms_per_token_mean": float(sum(ms) / len(ms) / T), **peak_mem()}
    return out
