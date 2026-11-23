"""Apply one Task 1 compression condition to a fresh FP16 model (in place) and report what was done.

Pruning (P1 magnitude, P2 Wanda, P3 nonuniform Wanda, 2:4 Wanda) and quantization (Q1 uniform,
Q2 AWQ-style, Q3 mixed precision AWQ-style). Every function also returns per-projection
calibration output error ||X W^T - X W_eff^T||^2 / ||X W^T||^2, where X are the dense-model
calibration inputs and W_eff is the compressed projection expressed in the ORIGINAL input/output
coordinates (AWQ scales undone), so errors are comparable across all methods.
"""
import time

import torch

from common.io import read_json, repo_path
from common.runtime import sync
from task1_compress import compress as C
from task1_compress.calib import input_key


def _proj_error(stats, li, proj, W, W_eff):
    num, den = C.rel_output_error(stats[input_key(li, proj)]["X"], W, W_eff)
    return {"layer": li, "proj": proj, "err": num, "energy": den, "rel_err": num / max(den, 1e-30)}


# ----------------------------------------------------------------------------- pruning
def prune(model, cfg, stats, method, sparsity=None, block_sparsity=None, nm=False):
    """method: 'magnitude' | 'wanda'. block_sparsity: per-block s_l (P3) -> exact integer counts."""
    names = cfg["eligible"]
    el = C.eligible(model, names)
    N = sum(m.weight.numel() for _, _, m in el)
    t0 = time.perf_counter()
    # exact integer zero counts per matrix
    if nm:
        zeros = {(li, p): m.weight.numel() // 2 for li, p, m in el}
    elif block_sparsity is None:
        zeros = {(li, p): m.weight.shape[0] * int(round(sparsity * m.weight.shape[1])) for li, p, m in el}
    else:
        n_blk = len(C.blocks(model))
        sizes = [sum(m.weight.numel() for l2, _, m in el if l2 == li) for li in range(n_blk)]
        Z = int(round(sparsity * N))
        Zb = C.integer_split(Z, [s * n for s, n in zip(block_sparsity, sizes)])
        zeros = {}
        for li in range(n_blk):
            mats = [(p, m) for l2, p, m in el if l2 == li]
            zp = C.integer_split(int(Zb[li]), [block_sparsity[li] * m.weight.numel() for _, m in mats])
            zeros.update({(li, p): int(z) for (p, _), z in zip(mats, zp)})
    errors, nnz = [], 0
    for li, p, m in el:
        W = m.weight.data
        if method == "magnitude":
            score = W.abs().float()
        else:
            score = C.wanda_score(W, stats[input_key(li, p)]["col_sqnorm"])
        keep = C.nm_mask(score) if nm else C.rowwise_mask(score, zeros[(li, p)])
        W_new = W * keep
        errors.append(_proj_error(stats, li, p, W, W_new))
        m.weight.data.copy_(W_new)
        nnz += int(keep.sum().item())
        del score, keep
    sync()
    return {"compression_seconds": time.perf_counter() - t0, "n_eligible": N, "nnz": nnz,
            "achieved_sparsity": 1 - nnz / N, "target_zeros": int(sum(zeros.values())),
            "zeros": N - nnz, "layer_errors": errors}


# ----------------------------------------------------------------------------- AWQ scales
def awq_scales(model, cfg, stats, bits):
    """Search (or load) AWQ alpha / scales for every (block, group) at `bits` on calibration data only."""
    path = repo_path(f"outputs/task1/awq_scales_b{bits}.pt")
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    g = cfg["quant"]["group_size"]
    alphas = cfg["quant"]["awq"]["alphas"]
    mc = model.config
    nh, nkv, hd = mc.num_attention_heads, mc.num_key_value_heads, mc.hidden_size // mc.num_attention_heads
    out, t0 = {}, time.perf_counter()
    for li in range(len(C.blocks(model))):
        for grp, projs in C.AWQ_GROUPS.items():
            st = stats[f"{li}.{C.GROUP_INPUT[grp]}"]
            Ws = [C.linear(model, li, p).weight.data for p in projs]
            if grp == "o":   # fold into v_proj rows: scales tied across query heads of one KV head
                xm = C.kv_tied_stat(st["col_absmean"], nh, nkv, hd)
                expand = lambda s: C.expand_kv(s, nh, nkv, hd)
            else:
                xm, expand = st["col_absmean"], None
            a, s, table = C.awq_search(st["X"], Ws, xm, alphas, bits, g, expand)
            out[(li, grp)] = {"alpha": a, "scale": s.cpu(), "table": table}
    sync()
    obj = {"bits": bits, "units": out, "search_seconds": time.perf_counter() - t0, "alphas": alphas}
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)
    return obj


@torch.no_grad()
def _fold(model, li, grp, s, nh, nkv, hd, track):
    """Apply diag(s) to the group's input columns and fold diag(1/s) into the preceding op."""
    blk = C.blocks(model)[li]
    s = s.to(blk.input_layernorm.weight.device).float()
    dt = blk.input_layernorm.weight.dtype          # FP16 for the real model (FP32 in unit tests)
    def scale_cols(m, c):
        m.weight.data = (m.weight.data.float() * c[None, :]).to(dt)
    if grp == "qkv":
        blk.input_layernorm.weight.data = (blk.input_layernorm.weight.data.float() / s).to(dt)
        for p in ("q_proj", "k_proj", "v_proj"):
            scale_cols(getattr(blk.self_attn, p), s)
            track[(li, p)]["c"] = track[(li, p)]["c"] * s
    elif grp == "o":
        v = blk.self_attn.v_proj
        v.weight.data = (v.weight.data.float() / s[:, None]).to(dt)
        if v.bias is not None:
            v.bias.data = (v.bias.data.float() / s).to(dt)
        track[(li, "v_proj")]["r"] = track[(li, "v_proj")]["r"] * s
        se = C.expand_kv(s, nh, nkv, hd)
        scale_cols(blk.self_attn.o_proj, se)
        track[(li, "o_proj")]["c"] = track[(li, "o_proj")]["c"] * se
    elif grp == "gate_up":
        blk.post_attention_layernorm.weight.data = (blk.post_attention_layernorm.weight.data.float() / s).to(dt)
        for p in ("gate_proj", "up_proj"):
            scale_cols(getattr(blk.mlp, p), s)
            track[(li, p)]["c"] = track[(li, p)]["c"] * s
    elif grp == "down":
        up = blk.mlp.up_proj
        up.weight.data = (up.weight.data.float() / s[:, None]).to(dt)
        if up.bias is not None:
            up.bias.data = (up.bias.data.float() / s).to(dt)
        track[(li, "up_proj")]["r"] = track[(li, "up_proj")]["r"] * s
        scale_cols(blk.mlp.down_proj, s)
        track[(li, "down_proj")]["c"] = track[(li, "down_proj")]["c"] * s


@torch.no_grad()
def quantize_model(model, cfg, stats, bits_by_unit, awq=None, check_ids=None):
    """bits_by_unit: {(layer, group): bits}. awq: {bits: awq_scales object} or None (Q1).

    With AWQ, all scales are folded first and the full-precision rescaled model is checked against
    the original on `check_ids` BEFORE rounding; then each projection is quantized with the same Q1
    quantizer at its unit's bit width.
    """
    g = cfg["quant"]["group_size"]
    names = cfg["eligible"]
    mc = model.config
    nh, nkv, hd = mc.num_attention_heads, mc.num_key_value_heads, mc.hidden_size // mc.num_attention_heads
    el = C.eligible(model, names)
    dev = el[0][2].weight.device
    orig = {(li, p): m.weight.data.clone() for li, p, m in el}
    track = {(li, p): {"r": torch.ones(m.weight.shape[0], device=dev), "c": torch.ones(m.weight.shape[1], device=dev)}
             for li, p, m in el}
    t0 = time.perf_counter()
    info = {}
    if awq is not None:
        ref = model(input_ids=check_ids).logits.float() if check_ids is not None else None
        alphas = {}
        for (li, grp), b in bits_by_unit.items():
            u = awq[b]["units"][(li, grp)]
            _fold(model, li, grp, u["scale"], nh, nkv, hd, track)
            alphas[f"{li}.{grp}"] = u["alpha"]
        if ref is not None:
            new = model(input_ids=check_ids).logits.float()
            info["rescale_check"] = {"max_abs_logit_diff": (new - ref).abs().max().item(),
                                     "mean_abs_logit_diff": (new - ref).abs().mean().item(),
                                     "ref_logit_absmax": ref.abs().max().item(),
                                     "argmax_agreement": (new.argmax(-1) == ref.argmax(-1)).float().mean().item()}
            del ref, new
        info["alphas"] = alphas
    bits_of = {(li, p): bits_by_unit[(li, grp)] for (li, grp) in bits_by_unit for p in C.AWQ_GROUPS[grp]}
    errors, packed = [], 0
    for li, p, m in el:
        b = bits_of[(li, p)]
        W_hat = C.quantize(m.weight.data, b, g)[0]
        m.weight.data.copy_(W_hat)
        tr = track[(li, p)]
        W_eff = W_hat.float() * tr["r"][:, None] / tr["c"][None, :]
        errors.append({**_proj_error(stats, li, p, orig[(li, p)], W_eff), "bits": b})
        packed += C.quant_bytes(*m.weight.shape, b, g)["total"]
    sync()
    N = sum(m.weight.numel() for _, _, m in el)
    info.update({"compression_seconds": time.perf_counter() - t0, "layer_errors": errors,
                 "eligible_packed_bytes": packed, "n_eligible": N,
                 "nominal_bits_per_weight": sum(bits_of[(li, p)] * m.weight.numel() for li, p, m in el) / N,
                 "bits_by_unit": {f"{li}.{grp}": b for (li, grp), b in bits_by_unit.items()}})
    return info


def uniform_units(model, bits):
    return {(li, grp): bits for li in range(len(C.blocks(model))) for grp in C.AWQ_GROUPS}


def load_allocation(name):
    obj = read_json(f"results/task1/alloc_{name}.json")
    if obj is None:
        raise FileNotFoundError(f"results/task1/alloc_{name}.json missing: run task1_compress.allocate first")
    return obj
