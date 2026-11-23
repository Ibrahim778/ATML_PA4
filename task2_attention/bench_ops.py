"""Part A (A1-A3): correctness, numerical checks and benchmarks of dense / tiled / SDPA causal attention.

python -m task2_attention.bench_ops --config configs/task2_attention.yaml

Outputs
  results/task2/ops_checks.json     A1 causality + edge cases, A2 tile-size sweep, detected SDPA backends
  results/task2/ops_bench.jsonl     one row per (method, dtype, L): output/grad error vs dense FP32
                                    reference, forward-only and forward+backward latency (ms, `reps`
                                    synchronised repetitions after `warmup`), peak allocated/reserved
                                    memory, status (ok / oom / unsupported / skipped + reason)
"""
import argparse
import math

import torch

from common.io import load_yaml, write_json, write_jsonl
from common.runtime import bench, env_record, free_cuda, get_device, peak_mem, reset_peak, set_seed, summarize_ms
from task2_attention import ops

DT = {"float16": torch.float16, "float32": torch.float32}


def make_inputs(B, H, L, d, dtype, device, seed):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v, go = (torch.randn(B, H, L, d, generator=g) for _ in range(4))
    return [t.to(device=device, dtype=dtype) for t in (q, k, v, go)]


def err(a, b):
    a, b = a.float(), b.float()
    return {"max_abs": (a - b).abs().max().item(), "mean_abs": (a - b).abs().mean().item(),
            "rel_fro": ((a - b).norm() / b.norm().clamp(min=1e-30)).item()}


def fwd_bwd(fn, q, k, v, go):
    q, k, v = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    o = fn(q, k, v)
    o.backward(go)
    return o.detach(), q.grad, k.grad, v.grad


def methods(cfg):
    t = cfg["ops"]["bench_tile"]
    m = {"dense": ops.dense_attention, f"tiled_{t}": lambda q, k, v: ops.tiled_attention(q, k, v, t, t),
         "sdpa_default": lambda q, k, v: ops.sdpa_attention(q, k, v)}
    for b in ops.BACKENDS:
        m[f"sdpa_{b.lower()}"] = (lambda b: lambda q, k, v: ops.sdpa_attention(q, k, v, b))(b)
    return m


def classify(e):
    s = str(e).lower()
    if isinstance(e, torch.OutOfMemoryError) or "out of memory" in s:
        return "oom"
    if "no available kernel" in s or "not supported" in s or "unsupported" in s:
        return "unsupported"
    return "error"


@torch.no_grad()
def checks(cfg, device):
    c = cfg["ops"]
    out = {}
    q, k, v, _ = make_inputs(1, 2, 256, c["d"], torch.float32, device, cfg["seed"])
    # A1 causality: perturb keys/values after position t; outputs at <= t must not change
    t = 100
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t + 1:] += 10 * torch.randn_like(k2[:, :, t + 1:])
    v2[:, :, t + 1:] += 10 * torch.randn_like(v2[:, :, t + 1:])
    out["causality"] = {}
    for name, fn in [("dense", ops.dense_attention), ("tiled_64", lambda a, b, c_: ops.tiled_attention(a, b, c_, 64, 64)),
                     ("sdpa_default", ops.sdpa_attention)]:
        d0 = (fn(q, k, v)[:, :, :t + 1] - fn(q, k2, v2)[:, :, :t + 1]).abs().max().item()
        d1 = (fn(q, k, v)[:, :, t + 1:] - fn(q, k2, v2)[:, :, t + 1:]).abs().max().item()
        out["causality"][name] = {"max_change_at_or_before_t": d0, "max_change_after_t": d1, "t": t, "pass": d0 == 0.0}
    # edge cases: fully masked rows (key padding) and extreme scores
    km = torch.ones(1, 256, dtype=torch.bool, device=device)
    km[:, :50] = False                                   # queries 0..49 see no key at all
    o = ops.dense_attention(q, k, v, key_mask=km)
    out["all_masked_rows"] = {"finite": bool(torch.isfinite(o).all()), "masked_rows_zero": bool((o[:, :, :50] == 0).all())}
    ext = {}
    for scale in (1e1, 1e2, 1e3):
        for dname, dt in DT.items():
            qe, ke, ve = (x.to(dt) for x in (q * scale, k, v))
            ref = ops.dense_attention(q.double() * scale, k.double(), v.double())
            r = {}
            for name, fn in [("dense", ops.dense_attention), ("tiled_64", lambda a, b, c_: ops.tiled_attention(a, b, c_, 64, 64)),
                             ("sdpa_default", ops.sdpa_attention)]:
                try:
                    o = fn(qe, ke, ve)
                    r[name] = {"finite": bool(torch.isfinite(o).all()), **err(o, ref)}
                except Exception as e:  # noqa: BLE001
                    r[name] = {"status": classify(e), "msg": str(e)[:200]}
            ext[f"q_scale_{scale:g}_{dname}"] = r
    out["extreme_scores"] = ext
    # A2 tile sweep vs dense FP32 reference (incl. tiles that do not divide L)
    sweep = []
    for L in (256, 1000, 1024):
        for dname, dt in DT.items():
            q, k, v, _ = make_inputs(c["B"], c["H"], L, c["d"], dt, device, cfg["seed"])
            ref = ops.dense_attention(q.float(), k.float(), v.float())
            for bt in c["tile_sizes"]:
                o = ops.tiled_attention(q, k, v, bt, bt)
                sweep.append({"L": L, "dtype": dname, "tile": bt, **err(o, ref),
                              "tile_intermediate_bytes": ops.tiled_peak_intermediate_bytes(c["B"], c["H"], bt, bt, c["d"]),
                              "dense_intermediate_bytes": ops.dense_intermediate_bytes(c["B"], c["H"], L, 4)})
    out["tile_sweep"] = sweep
    # which kernel the default dispatcher picks
    out["sdpa_dispatch"] = {}
    if device.type == "cuda":
        for dname, dt in DT.items():
            for L in (1024, 8192):
                q, k, v, _ = make_inputs(c["B"], c["H"], L, c["d"], dt, device, cfg["seed"])
                name, kern = ops.detect_sdpa_backend(q, k, v)
                out["sdpa_dispatch"][f"{dname}_L{L}"] = {"backend": name, "kernels": kern}
    return out


def bench_all(cfg, device):
    c = cfg["ops"]
    rows = []
    for dname in c["dtypes"]:
        dt = DT[dname]
        for L in c["lengths"]:
            q, k, v, go = make_inputs(c["B"], c["H"], L, c["d"], dt, device, cfg["seed"])
            ref = None
            if L <= c["max_ref_len"]:
                ref = fwd_bwd(ops.dense_attention, q.float(), k.float(), v.float(), go.float())
            for name, fn in methods(cfg).items():
                row = {"method": name, "dtype": dname, "L": L, "B": c["B"], "H": c["H"], "d": c["d"],
                       "theoretical_scores_bytes": ops.dense_intermediate_bytes(c["B"], c["H"], L, dt.itemsize) if name == "dense"
                       else (ops.tiled_peak_intermediate_bytes(c["B"], c["H"], c["bench_tile"], c["bench_tile"], c["d"]) if name.startswith("tiled") else None)}
                if name == "dense" and L > c["max_dense_len"]:
                    rows.append({**row, "status": "skipped", "reason": f"L > max_dense_len={c['max_dense_len']}"}); continue
                try:
                    free_cuda(); reset_peak()
                    with torch.no_grad():
                        o = fn(q, k, v)
                    row["fwd_peak"] = peak_mem()
                    if ref is not None:
                        row["out_err_vs_fp32_dense"] = err(o, ref[0])
                    del o
                    with torch.no_grad():
                        row["fwd_ms"] = summarize_ms(bench(lambda: fn(q, k, v), c["warmup"], c["reps"]))
                    row["status"] = "ok"
                except Exception as e:  # noqa: BLE001
                    rows.append({**row, "status": classify(e), "msg": str(e)[:300]}); free_cuda(); continue
                if name.startswith("tiled") and L > c["max_tiled_bwd_len"]:
                    row["bwd_status"] = f"skipped (autograd through Python tiles stores every tile; L > {c['max_tiled_bwd_len']})"
                else:
                    try:
                        free_cuda(); reset_peak()
                        r = fwd_bwd(fn, q, k, v, go)
                        row["fwd_bwd_peak"] = peak_mem()
                        if ref is not None:
                            row["grad_err_vs_fp32_dense"] = {g: err(a, b) for g, a, b in zip(("dq", "dk", "dv"), r[1:], ref[1:])}
                        del r
                        row["fwd_bwd_ms"] = summarize_ms(bench(lambda: fwd_bwd(fn, q, k, v, go), c["warmup"], c["reps"]))
                        row["bwd_status"] = "ok"
                    except Exception as e:  # noqa: BLE001
                        row["bwd_status"] = classify(e)
                        row["bwd_msg"] = str(e)[:300]
                rows.append(row)
                free_cuda()
                print(f"[ops] {dname} L={L} {name}: {row.get('status')} fwd "
                      f"{row.get('fwd_ms', {}).get('mean', math.nan):.3f} ms bwd {row.get('bwd_status')}", flush=True)
            del q, k, v, go, ref
            free_cuda()
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task2_attention.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    set_seed(cfg["seed"])
    device = get_device(cfg)
    write_json("results/task2/ops_checks.json", {"env": env_record(), **checks(cfg, device)})
    write_jsonl("results/task2/ops_bench.jsonl", bench_all(cfg, device))


if __name__ == "__main__":
    main()
