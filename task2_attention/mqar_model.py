"""Small decoder-only Transformer for MQAR with interchangeable causal attention operators.

Architecture (identical for every operator): learned token embeddings (vocab 256) + sinusoidal
positions, 2 pre-LayerNorm blocks (d=128, 4 heads x 32, GELU MLP 4x), final LayerNorm, linear head
to the 64 value classes. Only `attn` changes:

  dense    causal softmax attention (PyTorch SDPA, is_causal)
  window   causal sliding window, keys j in [i-W+1, i]   (explicit dense boolean mask)
  dilated  heads 0-1: window W; heads 2-3: offsets i-j in {0, 4, ..., 252} (64 positions); boolean mask
  topk     causal softmax restricted to the k largest scores per query (test-time control; computes
           all T x T scores first)
  linear   causal ELU+1 linear attention: S_t = S_{t-1} + phi(k_t) v_t^T, z_t = z_{t-1} + phi(k_t),
           out = phi(q_t)^T S_t / (phi(q_t)^T z_t + eps); implemented with a cumulative-sum prefix
           tensor (B, H, T, d, d) -- materialised explicitly, not a fused recurrent kernel
  delta    B3 intervention: delta-rule state S_t = S_{t-1} + beta_t k_t (v_t - S_{t-1}^T k_t)^T with
           L2-normalised keys/queries (identity feature map) and beta_t = sigmoid(w^T x_t) per head; out = S_t^T q_t.
           Sequential loop over T (reference implementation).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EPS = 1e-6


def sinusoidal(T, d):
    pos = torch.arange(T, dtype=torch.float32)[:, None]
    i = torch.arange(0, d, 2, dtype=torch.float32)[None, :]
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


def window_mask(T, W, device):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (i - j < W)


def dilated_mask(T, W, dil, n_pos, n_heads, device):
    """(H, T, T) boolean mask: first half of the heads local window, second half dilated offsets."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    off = i - j
    local = (off >= 0) & (off < W)
    dil_m = (off >= 0) & (off % dil == 0) & (off <= dil * (n_pos - 1))
    h_local = n_heads // 2
    return torch.stack([local] * h_local + [dil_m] * (n_heads - h_local))


def linear_attention(q, k, v):
    fq, fk = F.elu(q) + 1, F.elu(k) + 1
    S = torch.cumsum(fk[..., :, None] * v[..., None, :], dim=2)          # (B,H,T,d,d)
    z = torch.cumsum(fk, dim=2)                                           # (B,H,T,d)
    num = torch.einsum("bhtd,bhtde->bhte", fq, S)
    den = (fq * z).sum(-1, keepdim=True) + EPS
    return num / den


def delta_attention(q, k, v, beta):
    """beta: (B,H,T). Sequential delta-rule recurrence."""
    B, H, T, d = q.shape
    # identity feature map + L2 normalisation (as in DeltaNet): unlike strictly positive ELU+1
    # features, normalised keys can be (near-)orthogonal, so overwriting one key disturbs others little
    fq = F.normalize(q, dim=-1)
    fk = F.normalize(k, dim=-1)
    S = q.new_zeros(B, H, d, d)
    outs = []
    for t in range(T):
        kt, vt, bt = fk[:, :, t], v[:, :, t], beta[:, :, t, None]
        pred = torch.einsum("bhd,bhde->bhe", kt, S)
        S = S + torch.einsum("bhd,bhe->bhde", kt, bt * (vt - pred))
        outs.append(torch.einsum("bhd,bhde->bhe", fq[:, :, t], S))
    return torch.stack(outs, dim=2)


def topk_attention(q, k, v, kk):
    T = q.shape[2]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(q.shape[-1])
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=q.device))
    s = s.masked_fill(~causal, float("-inf"))
    kth = s.topk(min(kk, T), dim=-1).values[..., -1:]
    s = s.masked_fill(s < kth, float("-inf"))
    return torch.softmax(s, -1) @ v


class Attention(nn.Module):
    def __init__(self, cfg, attn):
        super().__init__()
        d, H = cfg["d_model"], cfg["n_heads"]
        self.H, self.dh, self.cfg, self.attn = H, d // H, cfg, attn
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        if attn == "delta":
            self.beta = nn.Linear(d, H)

    def forward(self, x, attn=None):
        attn = attn or self.attn
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        c = self.cfg
        if attn == "dense":
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        elif attn == "window":
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=window_mask(T, c["window"], x.device))
        elif attn == "dilated":
            m = dilated_mask(T, c["window"], c["dilation"], c["dilated_positions"], self.H, x.device)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
        elif attn == "topk":
            o = topk_attention(q, k, v, c["topk"])
        elif attn == "linear":
            o = linear_attention(q, k, v)
        elif attn == "delta":
            o = delta_attention(q, k, v, torch.sigmoid(self.beta(x)).transpose(1, 2))
        else:
            raise ValueError(attn)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, cfg, attn):
        super().__init__()
        d = cfg["d_model"]
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(cfg, attn)
        self.mlp = nn.Sequential(nn.Linear(d, cfg["mlp_mult"] * d), nn.GELU(), nn.Linear(cfg["mlp_mult"] * d, d))

    def forward(self, x, attn=None):
        x = x + self.attn(self.ln1(x), attn)
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, cfg, attn):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg["vocab"], cfg["d_model"])
        self.register_buffer("pos", sinusoidal(cfg["T"], cfg["d_model"]), persistent=False)
        self.blocks = nn.ModuleList([Block(cfg, attn) for _ in range(cfg["n_layers"])])
        self.ln_f = nn.LayerNorm(cfg["d_model"])
        self.head = nn.Linear(cfg["d_model"], cfg["n_classes"])

    def forward(self, tokens, attn=None):
        x = self.emb(tokens) + self.pos[: tokens.shape[1]]
        for b in self.blocks:
            x = b(x, attn)
        return self.head(self.ln_f(x))


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def theoretical_costs(cfg, T=None):
    """Attended (query, key) pairs per head per layer and persistent decode-time state per layer (FP32 bytes)."""
    T = T or cfg["T"]
    W, dil, npos, H = cfg["window"], cfg["dilation"], cfg["dilated_positions"], cfg["n_heads"]
    dh = cfg["d_model"] // H
    dense = T * (T + 1) // 2
    win = sum(min(i + 1, W) for i in range(T))
    dilh = sum(min(i // dil + 1, npos) for i in range(T))
    kv_bytes = lambda n: 2 * n * cfg["d_model"] * 4
    return {
        "T": T,
        "dense": {"pairs_per_head": dense, "keys_per_query_max": T, "state_bytes_per_layer_at_T": kv_bytes(T)},
        "window": {"pairs_per_head": win, "keys_per_query_max": W, "state_bytes_per_layer_at_T": kv_bytes(min(W, T))},
        "dilated": {"pairs_per_head_local": win, "pairs_per_head_dilated": dilh, "pairs_mean_over_heads": (win + dilh) / 2,
                    "keys_per_query_max": W, "receptive_offsets_dilated_heads": dil * (npos - 1),
                    "state_bytes_per_layer_at_T": kv_bytes(min(T, dil * (npos - 1) + 1))},
        "topk": {"pairs_per_head": sum(min(i + 1, cfg["topk"]) for i in range(T)), "scores_computed_per_head": dense,
                 "state_bytes_per_layer_at_T": kv_bytes(T)},
        "linear": {"state_floats_per_head": dh * dh + dh, "state_bytes_per_layer": H * (dh * dh + dh) * 4},
        "delta": {"state_floats_per_head": dh * dh, "state_bytes_per_layer": H * dh * dh * 4},
        "receptive_field_2_layers_window": 2 * (W - 1),
    }
