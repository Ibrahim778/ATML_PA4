"""Choose the P3 sparsity allocation and the Q3 bit allocation on the 32-sequence C4 DEV split only.

python -m task1_compress.allocate --config configs/task1_compress.yaml

The candidate designs (sensitivity measure x hyperparameter) are fixed in the config before any test
evaluation. Each candidate is applied to a restored copy of the FP16 weights and scored by mean token
NLL on the dev split; the minimum is selected. All candidates (including unsuccessful ones) and the
uniform baseline on the same dev split are saved.

P3 allocation rule ("linear rank-free min-max map"): with sensitivity v_l per block,
    s_l = s + lam * (1 - 2 (v_l - min v) / (max v - min v)),
i.e. the most sensitive block gets s - lam and the least sensitive s + lam, then a common shift with
clipping to [s_min, s_max] restores the mean (blocks have equal size, so the mean is the global
sparsity); apply.prune rounds to exact integer zero counts.

Q3 allocation rule (greedy knapsack, HAWQ-V2-style marginal benefit): every unit starts at 2 bits and
the upgrade (b -> next allowed b) with the largest decrease of weighted calibration error per added
packed byte is applied while the eligible packed bytes stay <= the uniform-Q2 budget.
"""
import argparse
import time

import numpy as np
import torch

from common.io import load_yaml, read_json, write_json
from common.runtime import free_cuda, get_device, load_model, set_seed
from task1_compress import compress as C
from task1_compress.apply import awq_scales, prune, quantize_model, uniform_units
from task1_compress.calib import load_or_collect
from task1_compress.evaluate import load_sequences, sequence_nll


def linear_alloc(v, target, lam, smin, smax):
    v = np.asarray(v, float)
    x = (v - v.min()) / max(v.max() - v.min(), 1e-12)
    s = target + lam * (1 - 2 * x)
    for _ in range(200):
        s = np.clip(s + (target - s.mean()), smin, smax)
        if abs(s.mean() - target) < 1e-12:
            break
    assert abs(s.mean() - target) < 1e-9 and s.min() >= smin - 1e-12 and s.max() <= smax + 1e-12
    return s.tolist()


def sensitivity_vector(sens, cand):
    if cand["measure"] == "owl":
        return sens["block_owl"][str(cand["M"])]
    if cand["measure"] == "block_loss":
        return sens["block_loss"]["delta_nll"]
    raise ValueError(cand)


def unit_bytes(model, cfg, unit, b):
    li, grp = unit
    g = cfg["quant"]["group_size"]
    return sum(C.quant_bytes(*C.linear(model, li, p).weight.shape, b, g)["total"] for p in C.AWQ_GROUPS[grp])


def unit_cost(sens_u, b, weighting, tot_energy_mean, params_u, params_mean):
    e = sens_u[str(b)]
    if weighting == "relative":
        return e["rel_err"]
    if weighting == "absolute":
        return e["err"] / tot_energy_mean
    if weighting == "params":
        return e["rel_err"] * params_u / params_mean
    raise ValueError(weighting)


def greedy_bits(model, cfg, sens, budget_bytes, weighting):
    allowed = sorted(cfg["quant"]["mixed"]["allowed_bits"])
    units = [(li, grp) for li in range(len(C.blocks(model))) for grp in C.AWQ_GROUPS]
    uq = sens["unit_quant"]
    params = {u: sum(C.linear(model, u[0], p).weight.numel() for p in C.AWQ_GROUPS[u[1]]) for u in units}
    pm = np.mean(list(params.values()))
    em = np.mean([uq[f"{u[0]}.{u[1]}"][str(allowed[-1])]["energy"] for u in units])
    cost = {(u, b): unit_cost(uq[f"{u[0]}.{u[1]}"], b, weighting, em, params[u], pm) for u in units for b in allowed}
    nbytes = {(u, b): unit_bytes(model, cfg, u, b) for u in units for b in allowed}
    bits = {u: allowed[0] for u in units}
    total = sum(nbytes[(u, bits[u])] for u in units)
    assert total <= budget_bytes, "even all-2-bit exceeds the budget"
    while True:
        best = None
        for u in units:
            i = allowed.index(bits[u])
            if i + 1 == len(allowed):
                continue
            nb = allowed[i + 1]
            add = nbytes[(u, nb)] - nbytes[(u, bits[u])]
            if total + add > budget_bytes:
                continue
            ratio = (cost[(u, bits[u])] - cost[(u, nb)]) / add
            if best is None or ratio > best[0]:
                best = (ratio, u, nb, add)
        if best is None:
            break
        _, u, nb, add = best
        bits[u] = nb
        total += add
    return bits, total, sum(cost[(u, bits[u])] for u in units)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task1_compress.yaml")
    p.add_argument("--only", choices=["p3", "q3"], default=None)
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    set_seed(cfg["seed"])
    device = get_device(cfg)
    sens = read_json("results/task1/sensitivity.json")
    assert sens is not None, "run task1_compress.sensitivity first"
    model = load_model(cfg["model_id"], device)
    stats, _ = load_or_collect(model, cfg, device)
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    dev = load_sequences(cfg, "development")
    assert len(dev) == 32

    def restore():
        model.load_state_dict({k: v.to(device) for k, v in original.items()})

    base_nll = sequence_nll(model, dev, device=device)
    nu = cfg["prune"]["nonuniform"]
    if a.only in (None, "p3"):
        for s in nu["targets"]:
            t0 = time.perf_counter()
            rows = []
            restore(); prune(model, cfg, stats, "wanda", sparsity=s)
            rows.append({"candidate": "uniform_wanda (P2 reference)", "dev_nll": sequence_nll(model, dev, device=device)})
            for cand in nu["candidates"]:
                bs = linear_alloc(sensitivity_vector(sens, cand), s, cand["lam"], nu["s_min"], nu["s_max"])
                restore()
                r = prune(model, cfg, stats, "wanda", sparsity=s, block_sparsity=bs)
                rows.append({"candidate": cand, "block_sparsity": bs, "achieved_sparsity": r["achieved_sparsity"],
                             "dev_nll": sequence_nll(model, dev, device=device)})
                print(f"[allocate] P3 s={s} {cand}: dev NLL {rows[-1]['dev_nll']:.4f}", flush=True)
            best = min(rows[1:], key=lambda r: r["dev_nll"])
            write_json(f"results/task1/alloc_p3_{int(s * 100)}.json", {
                "target_sparsity": s, "unit": nu["unit"], "rule": "linear min-max map + mean-preserving clipped shift",
                "selected": best["candidate"], "block_sparsity": best["block_sparsity"], "dev_nll_selected": best["dev_nll"],
                "dev_nll_fp16": base_nll, "candidates": rows, "selection": nu["selection"],
                "selection_seconds": time.perf_counter() - t0, "dev_split": cfg["data"]["development"]})
    mx = cfg["quant"]["mixed"]
    if a.only in (None, "q3"):
        awq = {b: awq_scales(model, cfg, stats, b) for b in mx["allowed_bits"]}
        for name, B in mx["budgets"].items():
            t0 = time.perf_counter()
            budget = sum(unit_bytes(model, cfg, u, B) for u in uniform_units(model, B))
            restore()
            quantize_model(model, cfg, stats, uniform_units(model, B), awq={B: awq[B]})
            rows = [{"candidate": f"uniform_q2_int{B} (reference)", "dev_nll": sequence_nll(model, dev, device=device),
                     "eligible_packed_bytes": budget}]
            for cand in mx["candidates"]:
                bits, nbytes, cost = greedy_bits(model, cfg, sens, budget, cand["weighting"])
                restore()
                quantize_model(model, cfg, stats, bits, awq=awq)
                rows.append({"candidate": cand, "bits_by_unit": {f"{u[0]}.{u[1]}": b for u, b in bits.items()},
                             "eligible_packed_bytes": nbytes, "budget_bytes": budget, "predicted_cost": cost,
                             "dev_nll": sequence_nll(model, dev, device=device)})
                print(f"[allocate] Q3 {name} {cand}: dev NLL {rows[-1]['dev_nll']:.4f} bytes {nbytes}/{budget}", flush=True)
            best = min(rows[1:], key=lambda r: r["dev_nll"])
            assert best["eligible_packed_bytes"] <= budget
            write_json(f"results/task1/alloc_q3_{name}budget.json", {
                "budget": name, "budget_bits": B, "budget_eligible_packed_bytes": budget,
                "unit": mx["unit"], "rule": "greedy marginal error reduction per packed byte from all-2-bit",
                "selected": best["candidate"], "bits_by_unit": best["bits_by_unit"],
                "eligible_packed_bytes": best["eligible_packed_bytes"], "dev_nll_selected": best["dev_nll"],
                "dev_nll_fp16": base_nll, "candidates": rows, "selection": mx["selection"],
                "selection_seconds": time.perf_counter() - t0, "dev_split": cfg["data"]["development"]})
    del model
    free_cuda()


if __name__ == "__main__":
    main()
