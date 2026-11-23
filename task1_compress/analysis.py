"""Task 1 summary: paired changes vs FP16, bootstrap CIs, calibration-vs-held-out diagnostic, qualitative.

python -m task1_compress.analysis --config configs/task1_compress.yaml   (CPU only; reads results/task1)

Writes results/task1/summary.csv, summary.json, bootstrap.json, calib_vs_heldout.json, qualitative.jsonl.
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from common.io import load_yaml, read_json, read_jsonl, write_json, write_jsonl
from common.stats import paired_bootstrap_mean_diff, paired_bootstrap_ppl_diff
from task1_compress.evaluate import hellaswag_docs
from task1_compress.run import CONDITIONS


def per(cond, tag):
    try:
        return read_jsonl(f"results/task1/per_example/{cond}_{tag}.jsonl")
    except FileNotFoundError:
        return None


def summary_rows(conds):
    base = read_json("results/task1/cond_fp16.json")
    rows = []
    for c in conds:
        r = read_json(f"results/task1/cond_{c}.json")
        if r is None:
            continue
        st, cp = r["storage"], r["compression"]
        row = {"condition": c, "kind": cp.get("kind"), "method": cp.get("method"),
               "achieved_sparsity": cp.get("achieved_sparsity", 0.0), "nominal_bits": st.get("nominal_bits_per_weight"),
               "effective_nonzeros": st["effective_nonzeros"],
               "eligible_bytes": st.get("packed_eligible_bytes", st.get("sparse16_eligible_bytes", st["dense_fp16_eligible_bytes"])),
               "total_bytes": st.get("packed_total_bytes", st.get("sparse16_total_bytes", st["dense_fp16_total_bytes"])),
               "dense_fp16_total_bytes": st["dense_fp16_total_bytes"],
               "wikitext_N": r["wikitext"]["N"], "wikitext_nll": r["wikitext"]["mean_nll"], "wikitext_ppl": r["wikitext"]["ppl"],
               "c4_N": r["c4val"]["N"], "c4_nll": r["c4val"]["mean_nll"], "c4_ppl": r["c4val"]["ppl"],
               "hs_subset": r["hellaswag"]["subset"], "hs_acc": r["hellaswag"]["acc"], "hs_acc_norm": r["hellaswag"]["acc_norm"],
               "hs512_acc": r["hellaswag_diag512"]["acc"], "hs512_acc_norm": r["hellaswag_diag512"]["acc_norm"],
               "calib_rel_err_pooled": cp.get("calib_rel_output_error_pooled"),
               "compression_seconds": cp.get("compression_seconds"),
               "rescale_max_abs_logit_diff": (cp.get("rescale_check") or {}).get("max_abs_logit_diff")}
        res = r.get("resources") or {}
        for k, v in res.items():
            if isinstance(v, dict):
                row[f"{k}_ms"] = v.get("mean")
                row[f"{k}_peak_alloc_GB"] = (v.get("peak_allocated_bytes") or 0) / 1e9 or None
        if base:
            row["d_wikitext_ppl"] = row["wikitext_ppl"] - base["wikitext"]["ppl"]
            row["d_c4_ppl"] = row["c4_ppl"] - base["c4val"]["ppl"]
            row["d_hs512_acc_norm_pp"] = 100 * (row["hs512_acc_norm"] - base["hellaswag_diag512"]["acc_norm"])
        rows.append(row)
    return rows


def ppl_ci(a, b, tag, n_boot):
    A, B = per(a, tag), per(b, tag)
    if A is None or B is None:
        return None
    assert [x["source_row"] for x in A] == [x["source_row"] for x in B]
    return paired_bootstrap_ppl_diff([x["nll_sum"] for x in A], [x["nll_sum"] for x in B], [x["n_tokens"] for x in A], n_boot)


def hs_ci(a, b, n_boot):
    A, B = per(a, "hellaswag"), per(b, "hellaswag")
    if A is None or B is None:
        return None
    n = min(len(A), len(B))
    assert [x["order"] for x in A[:n]] == [x["order"] for x in B[:n]]
    return {k: paired_bootstrap_mean_diff([x[k] for x in A[:n]], [x[k] for x in B[:n]], n_boot)
            for k in ("correct", "correct_norm")}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/task1_compress.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    nb = cfg["bootstrap"]
    rows = summary_rows(CONDITIONS)
    pd.DataFrame(rows).to_csv("results/task1/summary.csv", index=False)
    write_json("results/task1/summary.json", rows)
    pairs = [("p3_50", "wanda_50"), ("p3_75", "wanda_75"), ("q3_int4budget", "q2_int4"), ("q3_int3budget", "q2_int3"),
             ("wanda_50", "mag_50"), ("wanda_75", "mag_75"), ("q2_int4", "q1_int4"), ("q2_int3", "q1_int3"),
             ("wanda24_50", "wanda_50")]
    boot = {}
    for x, y in pairs:
        boot[f"{x}_minus_{y}"] = {"wikitext_ppl": ppl_ci(x, y, "wikitext", nb), "c4_ppl": ppl_ci(x, y, "c4val", nb),
                                  "hellaswag": hs_ci(x, y, nb)}
    write_json("results/task1/bootstrap.json", boot)
    # calibration criterion vs held-out quality, separately for pruning and quantization
    df = pd.DataFrame(rows)
    diag = {}
    for kind in ("prune", "quant"):
        d = df[(df.kind == kind) & df.calib_rel_err_pooled.notna()]
        if len(d) >= 3:
            diag[kind] = {m: float(spearmanr(d.calib_rel_err_pooled, d[m]).correlation)
                          for m in ("wikitext_nll", "c4_nll", "hs512_acc_norm")}
            diag[kind]["n_conditions"] = int(len(d))
    for name, ref in [("p3_50", "wanda_50"), ("p3_75", "wanda_75"), ("q3_int4budget", "q2_int4"), ("q3_int3budget", "q2_int3")]:
        al = read_json(f"results/task1/alloc_{name}.json")
        if al:
            r1, r0 = df[df.condition == name], df[df.condition == ref]
            diag[f"{name}_vs_{ref}"] = {
                "dev_nll_selected": al["dev_nll_selected"],
                "dev_nll_uniform": al["candidates"][0]["dev_nll"],
                "dev_improves": al["dev_nll_selected"] < al["candidates"][0]["dev_nll"],
                "calib_err_selected": float(r1.calib_rel_err_pooled.iloc[0]) if len(r1) else None,
                "calib_err_uniform": float(r0.calib_rel_err_pooled.iloc[0]) if len(r0) else None,
                "heldout_wikitext_nll_improves": bool(len(r1) and len(r0) and r1.wikitext_nll.iloc[0] < r0.wikitext_nll.iloc[0]),
                "heldout_c4_nll_improves": bool(len(r1) and len(r0) and r1.c4_nll.iloc[0] < r0.c4_nll.iloc[0])}
    write_json("results/task1/calib_vs_heldout.json", diag)
    # qualitative: fixed rule -> first `qualitative_n` diagnostic IDs on which at least one condition's
    # acc_norm prediction differs from FP16 (scanned in manifest order), plus the first 4 IDs unconditionally.
    base = per("fp16", "hellaswag")
    allp = {c: per(c, "hellaswag") for c in CONDITIONS}
    allp = {c: v for c, v in allp.items() if v}
    if base:
        chosen = list(range(4))
        for i in range(4, 512):
            if len(chosen) >= cfg["qualitative_n"]:
                break
            if any(v[i]["pred_norm"] != base[i]["pred_norm"] for v in allp.values() if len(v) > i):
                chosen.append(i)
        docs = {d["order"]: d for d in hellaswag_docs(cfg, 512)}
        q = []
        for i in chosen:
            d = docs[base[i]["order"]]
            q.append({"order": d["order"], "query": d["query"], "choices": d["choices"], "gold": d["gold"],
                      "by_condition": {c: {"loglik": v[i]["loglik"], "pred": v[i]["pred"], "pred_norm": v[i]["pred_norm"]}
                                       for c, v in allp.items() if len(v) > i}})
        write_jsonl("results/task1/qualitative.jsonl", q)
    print(pd.DataFrame(rows)[["condition", "achieved_sparsity", "nominal_bits", "total_bytes", "wikitext_ppl", "c4_ppl",
                              "hs512_acc_norm"]].to_string())


if __name__ == "__main__":
    main()
