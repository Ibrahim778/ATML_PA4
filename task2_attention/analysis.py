"""Task 2 aggregation (CPU): MQAR seed summaries / heatmaps / controls and the matched-budget KV table.

python -m task2_attention.analysis --config configs/task2_attention.yaml
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from common.io import load_yaml, read_json, read_jsonl, repo_path, write_json
from common.stats import paired_bootstrap_mean_diff


def mqar(cfg):
    rows = []
    for p in sorted(glob.glob(str(repo_path("results/task2/mqar/*/summary.json")))):
        s = read_json(p)
        name = os.path.basename(os.path.dirname(p))
        base = {"dir": name, "run": s.get("run") or f"control_{s['trained_run']}_as_{s['test_attn']}", "seed": s["seed"],
                "train_K": s.get("K", cfg["mqar"]["runs"].get(s.get("trained_run"), {}).get("K")),
                "train_regime": s.get("regime"), "attn": s.get("attn", s.get("test_attn")),
                "n_params": s.get("n_params"), "train_seconds": s.get("train_seconds")}
        for cell, acc in s["test_acc"].items():
            rows.append({**base, "cell": cell, "acc": acc})
    df = pd.DataFrame(rows)
    if df.empty:
        return
    df.to_csv(repo_path("results/task2/mqar_all.csv"), index=False)
    agg = df.groupby(["run", "cell"]).acc.agg(["mean", "std", "count"]).reset_index()
    agg.to_csv(repo_path("results/task2/mqar_summary.csv"), index=False)
    # distance-bin x K heatmaps (pooled over seeds) from per-query files
    heat = {}
    bins = cfg["mqar"]["dist_bins"]
    for d in sorted(glob.glob(str(repo_path("results/task2/mqar/*/test_per_query.parquet")))):
        run = os.path.basename(os.path.dirname(d)).rsplit("_s", 1)[0]
        q = pd.read_parquet(d)
        q["bin"] = pd.cut(q.distance, bins, right=False).astype(str)
        h = q.groupby(["K", "bin"]).correct.mean().unstack("bin")
        heat.setdefault(run, []).append(h)
    write_json("results/task2/mqar_heatmaps.json",
               {r: (sum(hs) / len(hs)).round(4).to_dict(orient="index") for r, hs in heat.items()})


PAIRS = [("sink_recent", "fp16"), ("question_aware", "fp16"), ("int4_tokenwise", "fp16"), ("int4_ck_tv", "fp16"),
         ("hybrid", "fp16"), ("question_aware", "sink_recent"), ("int4_ck_tv", "int4_tokenwise"),
         ("hybrid", "question_aware"), ("hybrid", "int4_ck_tv"), ("question_aware", "int4_ck_tv")]


def kv(cfg):
    p = repo_path("results/task2/kv/per_prompt.jsonl")
    if not p.exists():
        return
    df = pd.DataFrame(read_jsonl(p))
    nb = cfg["kv"]["bootstrap"]
    ref_ok = df[df.method == "fp16"].set_index("id").correct
    df["fp16_correct"] = df.id.map(ref_ok)
    cols = ["correct", "nll_ref_answer", "post_prefill_kl", "tf_kl_mean", "fraction_of_fp16_bytes", "context_bytes",
            "decode_component_bytes", "total_live_cache_bytes", "compress_s", "scoring_s", "suffix_s", "decode_s",
            "context_prefill_s", "peak_allocated_bytes"]
    cols += [c for c in ("evidence_retained_frac", "recon_rel_err_K", "recon_rel_err_V", "key_channel_outlier_ratio_mean")
             if c in df]
    main = df.groupby("method")[cols].mean()
    main["acc_given_fp16_correct"] = df[df.fp16_correct == 1].groupby("method").correct.mean()
    main["n_prompts"] = df.groupby("method").id.nunique()
    main.to_csv(repo_path("results/task2/kv_main_table.csv"))
    for f in ("target_tokens", "position", "distractors"):
        df.groupby(["method", f])[["correct", "nll_ref_answer", "post_prefill_kl"] + (["evidence_retained_frac"] if "evidence_retained_frac" in df else [])] \
            .mean().to_csv(repo_path(f"results/task2/kv_by_{f}.csv"))
    df.groupby(["method", "target_tokens", "position", "distractors"]).correct.mean().unstack("method") \
        .to_csv(repo_path("results/task2/kv_by_cell.csv"))
    wide = df.pivot(index="id", columns="method", values="correct")
    widen = df.pivot(index="id", columns="method", values="nll_ref_answer")
    boot = {}
    for a, b in PAIRS:
        if a in wide and b in wide:
            boot[f"{a}_minus_{b}"] = {"accuracy": paired_bootstrap_mean_diff(wide[a], wide[b], nb),
                                      "nll_ref_answer": paired_bootstrap_mean_diff(widen[a], widen[b], nb)}
    write_json("results/task2/kv_bootstrap.json", boot)
    v = pd.DataFrame(read_jsonl(repo_path("results/task2/kv/validation.jsonl")))
    write_json("results/task2/kv_validation_summary.json", {
        "n": int(len(v)), "split_vs_full_max_abs": float(v.split_vs_full_last_logit_max_abs.max()),
        "split_vs_full_same_argmax": float(v.split_vs_full_same_argmax.mean()),
        "retain100_same_generation": float(v.retain100_same_generation.mean()),
        "retain100_max_abs_logit_diff": float(v.retain100_max_abs_logit_diff.max()),
        "all_finite": float(v.all_finite.mean()), "q_recompute_max_abs_err": float(v.q_recompute_max_abs_err_vs_sdpa.max()),
        "hf_generate_agreement": float(v.hf_generate_same_as_split.dropna().mean()) if "hf_generate_same_as_split" in v else None,
        "fp16_accuracy_by_cell": {f"{L}_{pos}_d{d}": float(v) for (L, pos, d), v in
                                  df[df.method == "fp16"].groupby(["target_tokens", "position", "distractors"]).correct.mean().items()},
        "context_tokens": {"min": int(df.context_tokens.min()), "max": int(df.context_tokens.max()),
                           "by_target": {str(k): float(v) for k, v in df.groupby("target_tokens").context_tokens.mean().items()}}})


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/task2_attention.yaml")
    cfg = load_yaml(p.parse_args(argv).config)
    mqar(cfg)
    kv(cfg)


if __name__ == "__main__":
    main()
