"""Task 1 compression primitives: eligible-weight enumeration, storage accounting, pruning masks,
the group-wise asymmetric weight quantizer (with real bit packing), and AWQ-style scaling.

Conventions (fixed for Q1/Q2/Q3):
  * groups of `g` = 128 consecutive input columns per output row; input columns are zero-padded to a
    multiple of g (no padding is needed for Qwen2.5-1.5B: 1536 and 8960 are multiples of 128);
  * s = (wmax - wmin) / (2^b - 1), computed in FP32 and stored as FP16 (the FP16 value is used for
    reconstruction); s is clamped to >= 1e-5 so FP16 never stores 0;
  * integer zero-point z = round(-wmin / s) clipped to [0, 2^b - 1], stored as one uint8 per group;
  * q = clip(round(w / s) + z, 0, 2^b - 1) with round-half-to-even (torch.round); w_hat = s (q - z);
  * packing: per matrix, row-major, LSB-first bitstream of b-bit codes (np.packbits bitorder=little),
    padded to a whole byte. Packed bytes = ceil(n_codes * b / 8) + n_groups * (2 + 1).
"""
import math

import numpy as np
import torch

ATTN_IN, O_IN, MLP_IN, DOWN_IN = "attn_in", "o_in", "mlp_in", "down_in"
PROJ_INPUT = {"q_proj": ATTN_IN, "k_proj": ATTN_IN, "v_proj": ATTN_IN, "o_proj": O_IN,
              "gate_proj": MLP_IN, "up_proj": MLP_IN, "down_proj": DOWN_IN}
AWQ_GROUPS = {"qkv": ["q_proj", "k_proj", "v_proj"], "o": ["o_proj"], "gate_up": ["gate_proj", "up_proj"],
              "down": ["down_proj"]}
GROUP_INPUT = {"qkv": ATTN_IN, "o": O_IN, "gate_up": MLP_IN, "down": DOWN_IN}


# ----------------------------------------------------------------------------- enumeration
def blocks(model):
    return model.model.layers


def linear(model, layer, proj):
    blk = blocks(model)[layer]
    return getattr(blk.self_attn if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else blk.mlp, proj)


def eligible(model, names):
    """[(layer, proj, nn.Linear)] for every eligible projection, in block order."""
    return [(i, p, linear(model, i, p)) for i in range(len(blocks(model))) for p in names]


def eligible_report(model, names):
    """Counts used by the enumeration test and every storage calculation."""
    el = eligible(model, names)
    ptrs = {m.weight.data_ptr() for _, _, m in el}
    assert len(ptrs) == len(el), "eligible weights must be distinct tensors"
    emb = model.get_input_embeddings().weight
    head = model.get_output_embeddings().weight
    tied = emb.data_ptr() == head.data_ptr()
    elig_ids = {id(m.weight) for _, _, m in el}
    # named_parameters() de-duplicates shared tensors, so tied embeddings are counted once.
    other = [(n, p) for n, p in model.named_parameters() if id(p) not in elig_ids]
    return {
        "n_layers": len(blocks(model)), "n_eligible_matrices": len(el),
        "n_eligible_weights": int(sum(m.weight.numel() for _, _, m in el)),
        "n_uncompressed_params": int(sum(p.numel() for _, p in other)),
        "uncompressed_bytes_fp16": int(sum(p.numel() * 2 for _, p in other)),
        "tied_embeddings": bool(tied),
        "n_total_params_dedup": int(sum(p.numel() for _, p in model.named_parameters())),
        "shapes": {p: list(linear(model, 0, p).weight.shape) for p in names},
    }


# ----------------------------------------------------------------------------- storage formulas
def sparse_bytes(numel, nnz):
    """One mask bit per eligible weight (byte-aligned per matrix) + 16 bits per nonzero."""
    return math.ceil(numel / 8) + 2 * nnz


def quant_bytes(dout, din, bits, g=128):
    din_p = din + (-din) % g
    n_groups = dout * din_p // g
    payload = math.ceil(dout * din_p * bits / 8)
    return {"payload": payload, "meta": n_groups * 3, "total": payload + n_groups * 3, "n_groups": n_groups}


# ----------------------------------------------------------------------------- pruning
def wanda_score(W, col_sqnorm):
    return W.abs().float() * col_sqnorm.to(W.device).float().sqrt()[None, :]


def row_counts(dout, din, zeros):
    """Split `zeros` pruned weights over rows as evenly as possible (k or k+1 per row)."""
    base, extra = divmod(int(zeros), dout)
    assert base + (extra > 0) <= din
    k = torch.full((dout,), base, dtype=torch.long)
    k[:extra] += 1
    return k


def rowwise_mask(score, zeros):
    """Keep-mask (bool) zeroing the lowest-scored weights in each output row; exact total `zeros`."""
    dout, din = score.shape
    k = row_counts(dout, din, zeros).to(score.device)
    order = score.argsort(dim=1)                       # ascending
    prune_sorted = torch.arange(din, device=score.device)[None, :] < k[:, None]
    keep = torch.ones_like(score, dtype=torch.bool)
    keep.scatter_(1, order, ~prune_sorted)
    return keep


def nm_mask(score, n=2, m=4):
    """2:4 keep-mask: retain the n highest-scored of each m contiguous input columns."""
    dout, din = score.shape
    assert din % m == 0
    s = score.view(dout, din // m, m)
    top = s.topk(n, dim=-1).indices
    keep = torch.zeros_like(s, dtype=torch.bool).scatter_(-1, top, True)
    return keep.view(dout, din)


def integer_split(total, weights_real):
    """Round a real allocation to integers summing exactly to `total` (largest-remainder)."""
    w = np.asarray(weights_real, float)
    fl = np.floor(w).astype(np.int64)
    rest = int(total - fl.sum())
    order = np.argsort(-(w - fl), kind="stable")
    if rest >= 0:
        fl[order[:rest]] += 1
    else:
        fl[order[::-1][:(-rest)]] -= 1
    assert fl.sum() == total
    return fl


# ----------------------------------------------------------------------------- quantizer
def quantize(W, bits, g=128):
    """Group-wise asymmetric fake quantization. Returns (W_hat FP16, codes uint8, scale FP16, zero uint8)."""
    dout, din = W.shape
    pad = (-din) % g
    Wf = torch.nn.functional.pad(W.float(), (0, pad)).view(dout, -1, g)
    qmax = 2 ** bits - 1
    wmin, wmax = Wf.amin(-1, keepdim=True), Wf.amax(-1, keepdim=True)
    s = ((wmax - wmin) / qmax).clamp(min=1e-5).half().float()
    z = torch.round(-wmin / s).clamp(0, qmax)
    q = torch.clamp(torch.round(Wf / s) + z, 0, qmax)
    W_hat = (s * (q - z)).view(dout, -1)[:, :din].to(W.dtype)
    return W_hat, q.view(dout, -1).to(torch.uint8), s.squeeze(-1).half(), z.squeeze(-1).to(torch.uint8)


def pack_codes(codes, bits):
    """LSB-first bitstream of b-bit codes -> bytes (numpy uint8)."""
    c = codes.flatten().cpu().numpy().astype(np.uint8)
    bitarr = ((c[:, None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8).reshape(-1)
    return np.packbits(bitarr, bitorder="little")


def unpack_codes(buf, bits, n):
    bitarr = np.unpackbits(buf, bitorder="little")[: n * bits].reshape(n, bits)
    return (bitarr << np.arange(bits, dtype=np.uint8)).sum(1).astype(np.uint8)


def serialize_matrix(W, bits, g=128):
    """Actual serialized bytes of one quantized matrix (payload + FP16 scales + uint8 zeros)."""
    _, codes, s, z = quantize(W, bits, g)
    payload = pack_codes(codes, bits)
    return payload.nbytes + s.numel() * 2 + z.numel()


def rel_output_error(X, W, W_new, chunk=1024):
    """(||X W^T - X W_new^T||_F^2, ||X W^T||_F^2) on calibration inputs X (tokens x din)."""
    num = den = 0.0
    W, W_new = W.float(), W_new.float()
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk].to(W.device).float()
        y = x @ W.T
        num += (y - x @ W_new.T).pow(2).sum().item()
        den += y.pow(2).sum().item()
    return num, den


# ----------------------------------------------------------------------------- AWQ-style scaling
def kv_tied_stat(x_mean_o, n_heads, n_kv, head_dim):
    """Average o_proj input |x| over the query heads sharing each KV head -> one value per v channel."""
    rep = n_heads // n_kv
    return x_mean_o.view(n_kv, rep, head_dim).mean(1).reshape(-1)


def expand_kv(s_kv, n_heads, n_kv, head_dim):
    rep = n_heads // n_kv
    return s_kv.view(n_kv, 1, head_dim).expand(n_kv, rep, head_dim).reshape(-1)


def awq_candidate_scale(x_mean, alpha):
    s = x_mean.float().clamp(min=1e-4).pow(alpha)
    return s / (s.max() * s.min()).sqrt()


def awq_search(X, weights, x_mean, alphas, bits, g=128, expand=None):
    """Grid search over alpha minimising sum_p ||X W_p^T - (X/s) Q(W_p diag(s))^T||^2.

    X: calibration inputs to the group (tokens x din); weights: list of FP16 matrices sharing X;
    x_mean: per-channel mean |x| used for the scale (for o_proj: per v channel, expanded by `expand`).
    alpha = 0 gives s = 1, i.e. exactly the Q1 quantizer, so the chosen scale never has a larger
    calibration error than Q1. Returns (best_alpha, best_scale, per-alpha table).
    """
    table = []
    best = None
    dev = weights[0].device
    Xs = X.to(dev).float()
    ref = [Xs @ W.float().T for W in weights]
    for a in alphas:
        s_raw = awq_candidate_scale(x_mean.to(dev), a)
        s = expand(s_raw) if expand else s_raw
        err = 0.0
        per, abs_e, energy = [], [], []
        for W, y in zip(weights, ref):
            Wq = quantize(W.float() * s[None, :], bits, g)[0].float()
            e = (y - (Xs / s[None, :]) @ Wq.T).pow(2).sum().item()
            E = y.pow(2).sum().item()
            per.append(e / max(E, 1e-30))
            abs_e.append(e)
            energy.append(E)
            err += e
        table.append({"alpha": a, "err": err, "rel_err_per_proj": per, "err_per_proj": abs_e, "energy_per_proj": energy})
        if best is None or err < best[0]:
            best = (err, a, s_raw)
    return best[1], best[2], table
