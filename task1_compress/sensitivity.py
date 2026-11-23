"""Sensitivity probes on the unchanged FP16 model (calibration data only).

python -m task1_compress.sensitivity --config configs/task1_compress.yaml

Writes results/task1/sensitivity.json with
  * per projection: Wanda-score outlier ratios (M in {3,5,7}), log10 score histogram, activation-norm
    spread, Spearman(|W|, Wanda) on a fixed subsample, magnitude-vs-Wanda pruned-set overlap at each sparsity;
  * per block: OWL outlier ratio (pooled over the 7 projections; outlier = score > M x projection mean)
    and isolated-block pruning loss (calibration NLL increase when only that block is Wanda-pruned
    at 75%, first 32 calibration sequences);
  * per AWQ unit (block x {qkv, o, gate_up, down}) and bit width {2,3,4,8}: calibration output error of
    the AWQ-scaled quantizer at its searched alpha (used by Q3).
"""
import argparse
import time

import numpy as np
import torch
from scipy.stats import spearmanr

from common.io import load_yaml, write_json
from common.runtime import free_cuda, get_device, load_model, set_seed
from task1_compress import compress as C
from task1_compress.apply import awq_scales
from task1_compress.calib import input_key, load_or_collect
from task1_compress.evaluate import load_sequences, sequence_nll

HIST_BINS = np.linspace(-8, 2, 51)


@torch.no_grad()
def projection_stats(model, cfg, stats):
    out = []
    rng = np.random.default_rng(cfg["seed"])
    for li, p, m in C.eligible(model, cfg["eligible"]):
        W = m.weight.data
        cs = stats[input_key(li, p)]["col_sqnorm"]
        S = C.wanda_score(W, cs)
        mean = S.mean().item()
        rec = {"layer": li, "proj": p, "numel": W.numel(), "score_mean": mean,
               "outlier_ratio": {str(M): (S > M * mean).float().mean().item() for M in (3, 5, 7)},
               "outlier_count": {str(M): int((S > M * mean).sum().item()) for M in (3, 5, 7)},
               "log10_score_hist": np.histogram(torch.log10(S.flatten().clamp(min=1e-12)).cpu().numpy(), HIST_BINS)[0].tolist()}
        xn = cs.sqrt()
        rec["act_norm"] = {"max": xn.max().item(), "median": xn.median().item(), "max_over_median": (xn.max() / xn.median()).item()}
        idx = rng.choice(W.numel(), size=min(200000, W.numel()), replace=False)
        idx_t = torch.from_numpy(idx).to(W.device)
        rec["spearman_absW_wanda"] = float(spearmanr(W.abs().flatten()[idx_t].float().cpu().numpy(),
                                                     S.flatten()[idx_t].cpu().numpy()).correlation)
        Wa = W.abs().float()
        rec["mask_overlap"] = {}
        for s in cfg["prune"]["sparsities"]:
            z = W.shape[0] * int(round(s * W.shape[1]))
            pm = ~C.rowwise_mask(Wa, z)
            pw = ~C.rowwise_mask(S, z)
            inter = (pm & pw).sum().item()
            rec["mask_overlap"][str(s)] = {"jaccard": inter / (pm | pw).sum().item(), "frac_of_pruned_shared": inter / z,
                                          # how much activation-weighted importance magnitude pruning removes
                                          "wanda_mass_removed_by_magnitude": (S * pm).sum().item() / S.sum().item(),
                                          "wanda_mass_removed_by_wanda": (S * pw).sum().item() / S.sum().item()}
        out.append(rec)
        del S, Wa
    return out


def block_owl(proj, n_layers, M):
    r = []
    for li in range(n_layers):
        rows = [x for x in proj if x["layer"] == li]
        r.append(sum(x["outlier_count"][str(M)] for x in rows) / sum(x["numel"] for x in rows))
    return r


@torch.no_grad()
def block_loss(model, cfg, stats, device):
    pc = cfg["prune"]["nonuniform"]["block_loss_probe"]
    seqs = load_sequences(cfg, "calibration")[:pc["n_seqs"]]
    base = sequence_nll(model, seqs, device=device)
    out = []
    for li in range(len(C.blocks(model))):
        saved = {}
        for p in cfg["eligible"]:
            m = C.linear(model, li, p)
            saved[p] = m.weight.data.clone()
            S = C.wanda_score(m.weight.data, stats[input_key(li, p)]["col_sqnorm"])
            m.weight.data *= C.rowwise_mask(S, m.weight.shape[0] * int(round(pc["sparsity"] * m.weight.shape[1])))
        out.append(sequence_nll(model, seqs, device=device) - base)
        for p in cfg["eligible"]:
            C.linear(model, li, p).weight.data.copy_(saved[p])
    return {"base_nll": base, "delta_nll": out, **pc}


def unit_quant_errors(model, cfg, stats, bits_list=(2, 3, 4, 8)):
    out = {}
    for b in bits_list:
        obj = awq_scales(model, cfg, stats, b)
        for (li, grp), u in obj["units"].items():
            best = next(t for t in u["table"] if t["alpha"] == u["alpha"])
            out.setdefault(f"{li}.{grp}", {})[str(b)] = {"alpha": u["alpha"], "rel_err": sum(best["rel_err_per_proj"]),
                                                         "err": sum(best["err_per_proj"]), "energy": sum(best["energy_per_proj"]),
                                                         "rel_err_alpha0": sum(u["table"][0]["rel_err_per_proj"])}
        out.setdefault("_search_seconds", {})[str(b)] = obj["search_seconds"]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task1_compress.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    set_seed(cfg["seed"])
    device = get_device(cfg)
    model = load_model(cfg["model_id"], device)
    stats, _ = load_or_collect(model, cfg, device)
    t = {}
    t0 = time.perf_counter(); proj = projection_stats(model, cfg, stats); t["projection_stats_s"] = time.perf_counter() - t0
    n = len(C.blocks(model))
    t0 = time.perf_counter(); bl = block_loss(model, cfg, stats, device); t["block_loss_s"] = time.perf_counter() - t0
    t0 = time.perf_counter(); uq = unit_quant_errors(model, cfg, stats); t["unit_quant_errors_s"] = time.perf_counter() - t0
    write_json("results/task1/sensitivity.json", {
        "projections": proj, "block_owl": {str(M): block_owl(proj, n, M) for M in (3, 5, 7)},
        "block_loss": bl, "unit_quant": uq, "seconds": t,
        "data": "C4 calibration manifest only (no dev / test data)"})
    print("[task1] sensitivity written", t, flush=True)
    del model
    free_cuda()


if __name__ == "__main__":
    main()
