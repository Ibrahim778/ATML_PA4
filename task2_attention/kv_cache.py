"""Part C cache machinery for Qwen2.5 (transformers 4.57.1 DynamicCache): editing, KV quantization with
real bit packing, byte accounting, and retention policies.

Shapes: per layer K, V are (B, H_kv, L, d_h) FP16 with RoPE already applied (Qwen2 caches rotated keys),
so a retained key keeps its ORIGINAL absolute rotary position whatever its new physical index is.
New tokens are fed with position_ids = original absolute positions and cache_position = physical
indices (arange(P, P + n)), which keeps the causal mask consistent with the physical cache length.

Quantization (fixed for every method): asymmetric b-bit, groups of 64 elements, per group an FP16 scale
s = (max - min) / (2^b - 1) and an FP16 offset o = min (a floating zero-point, no integer zero-point);
q = clip(round((x - o) / s), 0, 2^b - 1) with round-half-to-even, x_hat = q * s + o computed from the
stored FP16 s, o. Codes are packed LSB-first into uint8 (8/b codes per byte).
Layouts: token-wise = groups along d_h for each token (both K and V in `int4_tokenwise`, V always);
channel-wise = groups of 64 consecutive tokens for each (head, channel) (K in `int4_ck_tv` and hybrid).
Only complete 64-token blocks are quantized; the trailing L mod 64 tokens stay FP16 for K and V.

Byte model (per method; C = n_layers * H_kv * d_h channels per tensor):
  FP16 token (K+V, all layers)     4 C
  INT-b 64-token block (K+V)       2 C (64 b / 8 + 4)
  sink+recent position set         2 int32 boundaries per layer (8 n_layers)
  question-aware / hybrid set      ceil(L / 8)-byte bitmask per layer
"""
import math

import torch

from transformers import DynamicCache

G = 64


# ----------------------------------------------------------------------------- cache helpers
def cache_tensors(cache):
    return [(l.keys, l.values) for l in cache.layers]


def make_cache(kv):
    c = DynamicCache()
    for i, (k, v) in enumerate(kv):
        c.update(k, v, i)
    return c


def clone_cache(cache):
    return make_cache([(k.clone(), v.clone()) for k, v in cache_tensors(cache)])


def gather_cache(cache, idx_per_layer):
    """New cache keeping positions idx_per_layer[l] (sorted LongTensor) of every layer."""
    out = []
    for (k, v), idx in zip(cache_tensors(cache), idx_per_layer):
        out.append((k.index_select(2, idx), v.index_select(2, idx)))
    return make_cache(out)


def phys_len(cache):
    return cache.layers[0].keys.shape[2]


@torch.no_grad()
def forward_append(model, cache, ids, abs_start, **kw):
    """Feed `ids` (1, n) whose ORIGINAL absolute positions start at abs_start onto a (possibly edited) cache."""
    P, n = phys_len(cache), ids.shape[1]
    dev = ids.device
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(abs_start, abs_start + n, device=dev)[None],
                 cache_position=torch.arange(P, P + n, device=dev), **kw)


# ----------------------------------------------------------------------------- quantization
def _quant(x, bits):
    """x: (..., 64) -> codes uint8, scale fp16, offset fp16 (one per group)."""
    qmax = 2 ** bits - 1
    xf = x.float()
    mn, mx = xf.amin(-1, keepdim=True), xf.amax(-1, keepdim=True)
    s = ((mx - mn) / qmax).clamp(min=1e-6).half()
    o = mn.half()
    q = torch.clamp(torch.round((xf - o.float()) / s.float()), 0, qmax).to(torch.uint8)
    return q, s, o


def _dequant(q, s, o):
    return (q.float() * s.float() + o.float()).half()


def pack(q, bits):
    per = 8 // bits
    q = q.reshape(-1, per).to(torch.int32)
    shifts = torch.arange(per, device=q.device, dtype=torch.int32) * bits
    return (q << shifts).sum(-1).to(torch.uint8)


def unpack(buf, bits, n):
    per = 8 // bits
    shifts = torch.arange(per, device=buf.device, dtype=torch.int32) * bits
    return ((buf.to(torch.int32)[:, None] >> shifts) & (2 ** bits - 1)).reshape(-1)[:n].to(torch.uint8)


class Packed:
    """Serialized INT-b groups of one tensor block: payload (uint8), scale, offset (FP16)."""

    def __init__(self, x, bits, layout):
        # x: (B, H, Lq, d) with Lq % 64 == 0 for channel layout, d % 64 == 0 for token layout
        self.shape, self.bits, self.layout = tuple(x.shape), bits, layout
        g = self._grouped(x)
        q, self.scale, self.offset = _quant(g, bits)
        self.n = q.numel()
        self.payload = pack(q, bits)

    def _grouped(self, x):
        B, H, L, d = x.shape
        if self.layout == "token":
            return x.reshape(B, H, L, d // G, G)
        return x.transpose(2, 3).reshape(B, H, d, L // G, G)          # channel-wise: 64 tokens per group

    def decode(self):
        B, H, L, d = self.shape
        q = unpack(self.payload, self.bits, self.n)
        if self.layout == "token":
            return _dequant(q.view(B, H, L, d // G, G), self.scale, self.offset).reshape(B, H, L, d)
        return _dequant(q.view(B, H, d, L // G, G), self.scale, self.offset).reshape(B, H, d, L).transpose(2, 3)

    @property
    def nbytes(self):
        return self.payload.numel() + 2 * self.scale.numel() + 2 * self.offset.numel()


def quantize_block(k, v, bits, k_layout):
    """Quantize one K/V block (all tokens complete groups). Returns (k_hat, v_hat, serialized bytes)."""
    pk, pv = Packed(k, bits, k_layout), Packed(v, bits, "token")
    return pk.decode(), pv.decode(), pk.nbytes + pv.nbytes


# ----------------------------------------------------------------------------- byte formulas
def channels(model):
    c = model.config
    return c.num_hidden_layers * c.num_key_value_heads * (c.hidden_size // c.num_attention_heads)


def bytes_fp16(C, n_tok):
    return 4 * C * n_tok


def bytes_quant(C, L, bits):
    """Assignment formula M_b(L): complete 64-token groups at b bits + FP16 trailing tokens."""
    return 2 * C * ((L // G) * (G * bits // 8 + 4) + 2 * (L % G))


def bitmask_bytes(n_layers, L):
    return n_layers * math.ceil(L / 8)


def eviction_keep(C, n_layers, L, budget, index_bytes):
    return max(0, min(L, (budget - index_bytes) // (4 * C)))


def hybrid_fp16_count(C, n_layers, L, budget, low_bits, min_fp16):
    """Largest FP16 count n_f (>= min_fp16) with (L - n_f) % 64 == 0 whose bytes fit the budget."""
    mask = bitmask_bytes(n_layers, L)
    best = None
    for n_f in range(L, min_fp16 - 1, -1):
        if (L - n_f) % G:
            continue
        b = 4 * C * n_f + 2 * C * ((L - n_f) // G) * (G * low_bits // 8 + 4) + mask
        if b <= budget:
            best = (n_f, b)
            break
    return best


# ----------------------------------------------------------------------------- retention sets
def sink_recent_set(L, n_keep, sink):
    n_keep = min(n_keep, L)
    s = min(sink, n_keep)
    idx = list(range(s)) + list(range(L - (n_keep - s), L))
    return sorted(set(idx))


def ranked_set(scores, n_keep, sink, recent):
    """scores: (L,) importance; always keeps sink + recent, fills the rest with top scores."""
    L = scores.shape[0]
    forced = set(range(min(sink, L))) | set(range(max(0, L - recent), L))
    n_keep = max(n_keep, len(forced))
    s = scores.clone().float()
    s[list(forced)] = float("inf")
    return torch.topk(s, min(n_keep, L)).indices.sort().values


# ----------------------------------------------------------------------------- rotary + scoring
def rotate_half(x):
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


class QueryCapture:
    """Forward hooks on every q_proj (and o_proj input for validation) during the question-suffix pass."""

    def __init__(self, model):
        self.q, self.o_in, self.h = {}, {}, []
        for i, layer in enumerate(model.model.layers):
            self.h.append(layer.self_attn.q_proj.register_forward_hook(self._hq(i)))
            self.h.append(layer.self_attn.o_proj.register_forward_pre_hook(self._ho(i)))

    def _hq(self, i):
        def f(mod, inp, out):
            self.q[i] = out.detach()
        return f

    def _ho(self, i):
        def f(mod, inp):
            self.o_in[i] = inp[0].detach()
        return f

    def remove(self):
        for h in self.h:
            h.remove()


@torch.no_grad()
def question_scores(model, cap, full_kv, L, abs_start, validate_layer=None):
    """FP32 attention mass from every question-suffix query onto every context position, per layer.

    full_kv: per-layer (K, V) AFTER the suffix pass (context L positions + Lq suffix positions).
    Returns (n_layers, L) scores and, optionally, the max |recomputed attention output - SDPA o_proj input|
    for `validate_layer`, which checks the recomputed queries/RoPE/mask against the model's own SDPA path.
    """
    cfg = model.config
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    dh = cfg.hidden_size // nh
    out, val = [], None
    for l, (K, V) in enumerate(full_kv):
        q = cap.q[l]                                                   # (1, Lq, nh*dh) pre-RoPE
        Lq = q.shape[1]
        q = q.view(1, Lq, nh, dh).transpose(1, 2)
        pos = torch.arange(abs_start, abs_start + Lq, device=q.device)[None]
        cos, sin = model.model.rotary_emb(q, pos)
        q = (q * cos[:, None] + rotate_half(q) * sin[:, None]).float()
        Kf = K.float().repeat_interleave(nh // nkv, dim=1)            # (1, nh, L+Lq, dh)
        s = (q @ Kf.transpose(-1, -2)) / math.sqrt(dh)
        S = Kf.shape[2]
        i = torch.arange(Lq, device=q.device)[:, None] + (S - Lq)
        j = torch.arange(S, device=q.device)[None, :]
        s = s.masked_fill(j > i, float("-inf"))
        p = torch.softmax(s, -1)
        out.append(p[..., :L].sum(dim=(0, 1, 2)))                     # sum over heads and question tokens
        if validate_layer is not None and l == validate_layer:
            o = (p @ V.float().repeat_interleave(nh // nkv, dim=1)).transpose(1, 2).reshape(1, Lq, nh * dh)
            val = (o - cap.o_in[l].float()).abs().max().item()
    return torch.stack(out), val
