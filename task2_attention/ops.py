"""Exact causal attention operators on (B, H, L, d) tensors.

dense_attention  explicit Q K^T scores, causal mask, max-subtracted softmax, multiply by V (materialises L x L)
tiled_attention  exact blockwise forward with an online softmax (FlashAttention recurrence); never
                 materialises more than a (block_q x block_k) score tile per (B, H). Pure PyTorch: the
                 backward pass is ordinary autograd through the loop, which stores every tile's
                 intermediates -- it is a numerical reference, NOT a fused FlashAttention kernel.
sdpa_attention   torch.nn.functional.scaled_dot_product_attention, optionally forcing one backend.
"""
import math
from contextlib import nullcontext

import torch
import torch.nn.functional as F

NEG = float("-inf")


def dense_attention(q, k, v, causal=True, key_mask=None):
    """key_mask: optional (B, L) bool, False = key unavailable. Fully masked rows return 0 (not NaN)."""
    L, S = q.shape[-2], k.shape[-2]
    s = (q @ k.transpose(-1, -2)) * (1.0 / math.sqrt(q.shape[-1]))
    mask = torch.ones(L, S, dtype=torch.bool, device=q.device)
    if causal:
        mask = torch.tril(mask, diagonal=S - L)
    mask = mask[None, None]
    if key_mask is not None:
        mask = mask & key_mask[:, None, None, :]
    s = s.masked_fill(~mask, NEG)
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))       # all-masked rows
    p = torch.exp(s - m)
    den = p.sum(-1, keepdim=True)
    p = p / torch.where(den > 0, den, torch.ones_like(den))
    return p @ v


def tiled_attention(q, k, v, block_q=128, block_k=128, causal=True):
    """Online-softmax tiled forward. Accumulates m, l, o in FP32 (FP64 if the inputs are FP64)."""
    B, H, L, d = q.shape
    S = k.shape[-2]
    scale = 1.0 / math.sqrt(d)
    acc = torch.promote_types(q.dtype, torch.float32)
    out = torch.empty_like(q)
    off = S - L
    for i0 in range(0, L, block_q):
        i1 = min(i0 + block_q, L)
        qi = q[:, :, i0:i1].to(acc) * scale
        m = torch.full((B, H, i1 - i0, 1), NEG, device=q.device, dtype=acc)
        l = torch.zeros((B, H, i1 - i0, 1), device=q.device, dtype=acc)
        o = torch.zeros((B, H, i1 - i0, d), device=q.device, dtype=acc)
        j_end = min(S, i1 + off) if causal else S
        for j0 in range(0, j_end, block_k):
            j1 = min(j0 + block_k, S)
            s = qi @ k[:, :, j0:j1].to(acc).transpose(-1, -2)
            if causal and j1 - 1 > i0 + off:                          # tile crosses the diagonal
                qi_idx = torch.arange(i0, i1, device=q.device)[:, None] + off
                kj_idx = torch.arange(j0, j1, device=q.device)[None, :]
                s = s.masked_fill(kj_idx > qi_idx, NEG)
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)                              # exp(-inf) = 0 on the first tile
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, j0:j1].to(acc)
            m = m_new
        out[:, :, i0:i1] = (o / torch.where(l > 0, l, torch.ones_like(l))).to(q.dtype)
    return out


def tiled_peak_intermediate_bytes(B, H, block_q, block_k, d):
    """FP32 per-tile temporaries of the forward (s, p tile + m, l, o accumulators)."""
    return 4 * B * H * (2 * block_q * block_k + block_q * (d + 2))


def dense_intermediate_bytes(B, H, L, elt):
    """Score + probability matrices materialised by dense_attention."""
    return 2 * B * H * L * L * elt


BACKENDS = ["FLASH_ATTENTION", "EFFICIENT_ATTENTION", "CUDNN_ATTENTION", "MATH"]


def sdpa_context(backend):
    if backend is None:
        return nullcontext()
    from torch.nn.attention import SDPBackend, sdpa_kernel
    return sdpa_kernel([getattr(SDPBackend, backend)])


def sdpa_attention(q, k, v, backend=None):
    with sdpa_context(backend):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def detect_sdpa_backend(q, k, v):
    """Name the kernel the default SDPA dispatcher actually launched (from profiler kernel names)."""
    from torch.profiler import ProfilerActivity, profile
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if q.is_cuda else [])
    with profile(activities=acts) as prof:
        F.scaled_dot_product_attention(q, k, v, is_causal=True)
        if q.is_cuda:
            torch.cuda.synchronize()
    keys = [e.key for e in prof.key_averages()]
    aten = {"aten::_scaled_dot_product_flash_attention": "FLASH_ATTENTION",
            "aten::_scaled_dot_product_flash_attention_for_cpu": "FLASH_ATTENTION_CPU",
            "aten::_scaled_dot_product_efficient_attention": "EFFICIENT_ATTENTION",
            "aten::_scaled_dot_product_cudnn_attention": "CUDNN_ATTENTION",
            "aten::_scaled_dot_product_attention_math": "MATH"}
    for k, name in aten.items():
        if k in keys:
            return name, [x for x in keys if "attention" in x.lower() or "fmha" in x.lower() or "flash" in x.lower()][:20]
    return "UNKNOWN", keys[:20]
