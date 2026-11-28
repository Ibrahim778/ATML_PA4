"""Run one Task 1 condition end to end on a fresh copy of the FP16 checkpoint.

python -m task1_compress.run --config configs/task1_compress.yaml --condition fp16
python -m task1_compress.run --config configs/task1_compress.yaml --condition wanda_50
python -m task1_compress.run --config configs/task1_compress.yaml --all

Conditions: fp16 | mag_{25,50,75} | wanda_{25,50,75} | wanda24_50 | p3_{50,75} |
            q1_int{8,4,3} | q2_int{8,4,3} | q3_int4budget | q3_int3budget
Outputs: results/task1/cond_<c>.json (summary), results/task1/per_example/<c>_{wikitext,c4val,hellaswag}.jsonl,
         results/task1/layer_errors/<c>.json. HellaSwag uses all 2,000 IDs for the conditions in FULL_HS and
         the first 512 IDs (diagnostic subset) otherwise.
"""
import argparse
import time

import torch

from common.io import load_yaml, read_json, repo_path, write_json, write_jsonl
from common.runtime import env_record, free_cuda, get_device, load_model, load_tokenizer, model_provenance, set_seed
from task1_compress import compress as C
from task1_compress.apply import awq_scales, load_allocation, prune, quantize_model, uniform_units
from task1_compress.calib import load_or_collect
from task1_compress.evaluate import hellaswag, hellaswag_docs, load_sequences, load_windows, perplexity
from task1_compress.resources import measure

PRUNE = {f"{m}_{int(s * 100)}": (m2, s) for m, m2 in [("mag", "magnitude"), ("wanda", "wanda")] for s in (0.25, 0.5, 0.75)}
QUANT = {f"q{k}_int{b}": (k, b) for k in (1, 2) for b in (8, 4, 3)}
CONDITIONS = ["fp16", *PRUNE, "wanda24_50", "p3_50", "p3_75", *QUANT, "q3_int4budget", "q3_int3budget"]
FULL_HS = {"fp16", "mag_50", "wanda_50", "p3_50", "q1_int4", "q1_int3", "q2_int4", "q2_int3",
           "q3_int4budget", "q3_int3budget"}


def apply_condition(model, cfg, stats, cond, device):
    if cond == "fp16":
        return {"kind": "baseline"}
    if cond in PRUNE:
        m, s = PRUNE[cond]
        return {"kind": "prune", "method": m, "target_sparsity": s, **prune(model, cfg, stats, m, sparsity=s)}
    if cond == "wanda24_50":
        return {"kind": "prune", "method": "wanda_2:4", "target_sparsity": 0.5, **prune(model, cfg, stats, "wanda", nm=True)}
    if cond.startswith("p3_"):
        alloc = load_allocation(cond)
        r = prune(model, cfg, stats, "wanda", sparsity=alloc["target_sparsity"], block_sparsity=alloc["block_sparsity"])
        return {"kind": "prune", "method": "wanda_nonuniform", "target_sparsity": alloc["target_sparsity"],
                "allocation": alloc, **r}
    check = torch.tensor(load_sequences(cfg, "calibration")[:2], device=device)
    if cond in QUANT:
        k, b = QUANT[cond]
        awq = {b: awq_scales(model, cfg, stats, b)} if k == 2 else None
        r = quantize_model(model, cfg, stats, uniform_units(model, b), awq=awq, check_ids=check)
        return {"kind": "quant", "method": "uniform_rtn" if k == 1 else "awq", "bits": b, **r}
    if cond.startswith("q3_"):
        alloc = load_allocation(cond)
        bits = {tuple((int(k.split(".")[0]), k.split(".")[1])): b for k, b in alloc["bits_by_unit"].items()}
        awq = {b: awq_scales(model, cfg, stats, b) for b in set(bits.values())}
        r = quantize_model(model, cfg, stats, bits, awq=awq, check_ids=check)
        return {"kind": "quant", "method": "awq_mixed", "budget": alloc["budget"], "allocation": alloc, **r}
    raise ValueError(cond)


def storage(model, cfg, info):
    rep = C.eligible_report(model, cfg["eligible"])
    el = C.eligible(model, cfg["eligible"])
    N = rep["n_eligible_weights"]
    unc = rep["uncompressed_bytes_fp16"]
    out = {"eligible_report": rep, "dense_fp16_eligible_bytes": 2 * N, "uncompressed_bytes_fp16": unc,
           "dense_fp16_total_bytes": 2 * N + unc}
    nnz = sum(int((m.weight != 0).sum().item()) for _, _, m in el)
    out["effective_nonzeros"] = nnz
    out["effective_nonzero_fraction"] = nnz / N
    if info.get("kind") == "prune":
        sp = sum(C.sparse_bytes(m.weight.numel(), int((m.weight != 0).sum().item())) for _, _, m in el)
        out.update({"sparse16_eligible_bytes": sp, "sparse16_total_bytes": sp + unc,
                    "sparse16_format": "1 mask bit per eligible weight (byte-aligned per matrix) + 16 bits per nonzero"})
    if info.get("kind") == "quant":
        out.update({"packed_eligible_bytes": info["eligible_packed_bytes"],
                    "packed_total_bytes": info["eligible_packed_bytes"] + unc,
                    "nominal_bits_per_weight": info["nominal_bits_per_weight"],
                    "packed_format": "b-bit codes LSB-first + FP16 scale + uint8 zero-point per 128-column group"})
        # verify the formula against actual serialisation of the first block's matrices
        m0 = el[0][2]
        b0 = info["bits_by_unit"]["0.qkv"]
        out["serialization_check"] = {"matrix": "0.q_proj", "bits": b0,
                                      "formula_bytes": C.quant_bytes(*m0.weight.shape, b0, cfg["quant"]["group_size"])["total"],
                                      "serialized_bytes": C.serialize_matrix(m0.weight.data, b0, cfg["quant"]["group_size"])}
    else:
        out["nominal_bits_per_weight"] = 16
    return out


def run(cfg, cond, device):
    set_seed(cfg["seed"])
    out_path = repo_path(f"results/task1/cond_{cond}.json")
    tok = load_tokenizer(cfg["model_id"])
    t_load = time.perf_counter()
    model = load_model(cfg["model_id"], device)
    t_load = time.perf_counter() - t_load
    stats, cmeta = load_or_collect(model, cfg, device)
    info = apply_condition(model, cfg, stats, cond, device)
    errors = info.pop("layer_errors", None)
    if errors:
        write_json(f"results/task1/layer_errors/{cond}.json", errors)
        tot_e, tot_E = sum(e["err"] for e in errors), sum(e["energy"] for e in errors)
        info["calib_rel_output_error_pooled"] = tot_e / tot_E
        info["calib_rel_output_error_mean"] = sum(e["rel_err"] for e in errors) / len(errors)
    res = {"condition": cond, "provenance": model_provenance(model, tok), "env": env_record(),
           "load_seconds": t_load, "calibration": {k: v for k, v in cmeta.items() if k != "subsample_flat_index"},
           "compression": info, "storage": storage(model, cfg, info)}
    t = time.perf_counter()
    for which, tag in [("wikitext", "wikitext"), ("c4_val", "c4val")]:
        summ, per = perplexity(model, load_windows(cfg, which), cfg["eval"]["ppl_batch"], device)
        res[tag] = summ
        write_jsonl(f"results/task1/per_example/{cond}_{tag}.jsonl", per)
    n_hs = None if cond in FULL_HS else cfg["data"]["hellaswag_diag_n"]
    summ, per = hellaswag(model, tok, hellaswag_docs(cfg, n_hs), cfg["eval"]["hs_batch_examples"], device)
    res["hellaswag"] = {**summ, "subset": "full_2000" if n_hs is None else f"first_{n_hs}"}
    if n_hs is None:   # also report the 512-ID diagnostic subset for every condition
        d = per[:cfg["data"]["hellaswag_diag_n"]]
        res["hellaswag_diag512"] = {"n": len(d), "acc": sum(x["correct"] for x in d) / len(d),
                                    "acc_norm": sum(x["correct_norm"] for x in d) / len(d)}
    else:
        res["hellaswag_diag512"] = {k: res["hellaswag"][k] for k in ("n", "acc", "acc_norm")}
    write_jsonl(f"results/task1/per_example/{cond}_hellaswag.jsonl", per)
    res["eval_seconds"] = time.perf_counter() - t
    res["resources"] = measure(model, load_sequences(cfg, "calibration"), cfg, device) if device.type == "cuda" else None
    write_json(out_path, res)
    print(f"[task1] {cond}: wikitext ppl {res['wikitext']['ppl']:.3f}  c4 ppl {res['c4val']['ppl']:.3f}  "
          f"hellaswag acc_norm {res['hellaswag']['acc_norm']:.4f}", flush=True)
    del model
    free_cuda()
    return res


def remeasure(cfg, conds, device):
    """Re-time every condition back to back in ONE process/container.

    Batch-1 prefill_512 and decode are host/launch-bound, so timings taken in different containers
    (different host CPUs) are not comparable. Every condition runs the same dense FP16 kernels; this
    re-applies each compression (cheap: cached calibration stats / AWQ scales) and measures again,
    keeping the first-run numbers under resources_first_run.
    """
    import socket
    host = socket.gethostname()
    for c in conds:
        r = read_json(f"results/task1/cond_{c}.json")
        if r is None:
            continue
        model = load_model(cfg["model_id"], device)
        stats, _ = load_or_collect(model, cfg, device)
        apply_condition(model, cfg, stats, c, device)
        del stats
        free_cuda()
        r.setdefault("resources_first_run", r.get("resources"))
        r["resources"] = measure(model, load_sequences(cfg, "calibration"), cfg, device)
        r["resources_remeasured"] = {"same_container_for_all_conditions": True, "host": host,
                                     "order": conds, "env": env_record()}
        write_json(f"results/task1/cond_{c}.json", r)
        print(f"[remeasure] {c}: prefill512 {r['resources']['prefill_512']['mean']:.2f} ms, decode64 "
              f"{r['resources']['decode_64_after_512']['mean']:.1f} ms", flush=True)
        del model
        free_cuda()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task1_compress.yaml")
    p.add_argument("--condition", nargs="*", default=[])
    p.add_argument("--all", action="store_true")
    p.add_argument("--fresh", action="store_true", help="re-run conditions whose result already exists")
    p.add_argument("--resources-only", action="store_true",
                   help="re-time all (or the given) existing conditions in this one process")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    device = get_device(cfg)
    conds = CONDITIONS if a.all else a.condition
    if a.resources_only:
        remeasure(cfg, conds or CONDITIONS, device)
        return
    for c in conds:
        assert c in CONDITIONS, c
        if not a.fresh and read_json(f"results/task1/cond_{c}.json"):
            print(f"[skip] {c} (done)")
            continue
        run(cfg, c, device)


if __name__ == "__main__":
    main()
