"""Task 3 aggregation (CPU): distribution alignment, consistency check, speculative-decoding tables,
cost model vs measured speedup, break-even acceptance, amortised distillation cost, standalone accuracy.

python -m task3_specdec.analysis --config configs/task3_specdec.yaml
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from common.io import load_yaml, read_json, read_jsonl, repo_path, write_json
from common.stats import bootstrap_mean_ci, paired_bootstrap_mean_diff, paired_bootstrap_ratio
from task3_specdec.merge import draft_names

METRICS = ["fwd_kl", "rev_kl", "tv", "greedy_agree", "exp_accept"]


def predicted_speedup(alpha, gamma, c, v):
    return (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v)


def break_even(gamma, c, v):
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return hi


def prefix_tables(cfg, nb):
    p = repo_path("results/task3/prefix_metrics.parquet")
    if not p.exists():
        return
    df = pd.read_parquet(p)
    # every position is one supervised next-token distribution -> plain means are token-weighted
    df.groupby(["bank", "draft", "workload", "range"])[METRICS].mean().to_csv(repo_path("results/task3/prefix_by_workload.csv"))
    df.groupby(["bank", "draft", "pos_bin"])[METRICS].mean().to_csv(repo_path("results/task3/prefix_by_position.csv"))
    df.groupby(["bank", "draft"])[METRICS].agg(["mean", "count"]).to_csv(repo_path("results/task3/prefix_overall.csv"))
    # paired (same prefixes) differences vs the original draft on every bank
    out = {}
    key = ["bank", "prompt_id", "position"]
    base = df[df.draft == "original"].set_index(key)
    for d in df.draft.unique():
        if d == "original":
            continue
        x = df[df.draft == d].set_index(key).loc[base.index]
        for bank in df.bank.unique():
            m = base.index.get_level_values(0) == bank
            out[f"{d}_minus_original@{bank}"] = {k: paired_bootstrap_mean_diff(x[k][m], base[k][m], nb) for k in ("fwd_kl", "tv")}
    # seed dispersion
    disp = {}
    for meth in cfg["distill"]["methods"]:
        ds = [f"{meth}_s{s}" for s in cfg["distill"]["seeds"]]
        sub = df[df.draft.isin(ds)].groupby(["bank", "draft"])[["fwd_kl", "tv", "exp_accept"]].mean()
        disp[meth] = sub.reset_index().to_dict(orient="records")
    write_json("results/task3/prefix_paired.json", {"paired_vs_original": out, "seed_dispersion": disp})
    # target vs exact-speculative consistency (same prompts / positions protocol, different samples)
    t = df[(df.bank == "teacher") & (df.draft == "original")]
    s = df[(df.bank == "exact_spec_original_gamma4") & (df.draft == "original")]
    cons = {}
    if len(s):
        for col in ("target_entropy", "target_logp_next", "source_length", "tv"):
            a = t.groupby("prompt_id")[col].mean()
            b = s.groupby("prompt_id")[col].mean().reindex(a.index)
            ok = a.notna() & b.notna()
            # KS on per-prompt means: record-level rows repeat each prompt ~48 times (pseudo-replication)
            cons[col] = {"paired_by_prompt": paired_bootstrap_mean_diff(b[ok], a[ok], nb),
                         "ks_prompt_level": dict(zip(("stat", "p"), map(float, ks_2samp(a[ok], b[ok])))),
                         "n_prompts": int(ok.sum())}
        o = df[(df.bank == "original_draft") & (df.draft == "original")]
        cons["reference_gap_original_draft_bank"] = {
            col: float(o[col].mean() - t[col].mean()) for col in ("target_entropy", "target_logp_next", "source_length")}
    write_json("results/task3/consistency_teacher_vs_spec.json", cons)
    # aligned disagreements: largest TV gaps between off- and on-policy drafts on the same prefix
    names = draft_names(cfg)
    if len(names) >= 3 and set(names[:1] + names[2:3]) <= set(df.draft):
        a, b = df[df.draft == names[0]].set_index(key), df[df.draft == names[2]].set_index(key)
        g = (a.tv - b.tv.reindex(a.index)).abs().sort_values(ascending=False).head(20)
        write_json("results/task3/prefix_disagreements.json",
                   [{"bank": i[0], "prompt_id": i[1], "position": int(i[2]), f"tv_{names[0]}": float(a.tv[i]),
                     f"tv_{names[2]}": float(b.tv[i]), "workload": a.workload[i]} for i in g.index])
    return df


def spec_tables(cfg, nb, prefix_df):
    p = repo_path("results/task3/spec/main.jsonl")
    if not p.exists():
        return
    df = pd.DataFrame(read_jsonl(p)).drop(columns=["output_ids"])
    spec, tonly = df[df.kind == "spec"].copy(), df[df.kind == "target_only"]
    key = ["rep", "prompt_id", "draft", "gamma"]
    spec = spec.merge(tonly[key + ["time_total_s", "decode_time_s", "tokens", "tokens_per_s"]], on=key, suffixes=("", "_target"))
    spec["speedup"] = spec.time_total_s_target / spec.time_total_s
    spec["throughput_ratio"] = spec.tokens_per_s / spec.tokens_per_s_target
    spec["len_bin"] = pd.cut(spec.tokens, [0, 16, 32, 48, 64], include_lowest=True).astype(str)
    agg = lambda g: pd.Series({
        "accepted_per_examined": g.accepted.sum() / g.examined.sum(), "accepted_per_proposed": g.accepted.sum() / g.proposed.sum(),
        "mean_accepted_per_round": g.accepted.sum() / g.rounds.sum(), "target_passes_per_token": g.target_passes.sum() / g.tokens.sum(),
        "draft_passes_per_token": g.draft_passes.sum() / g.tokens.sum(), "tokens_mean": g.tokens.mean(),
        "eos_frac": (g.stop == "eos").mean(), "tokens_per_s_spec": g.tokens_per_s.mean(),
        "tokens_per_s_target": g.tokens_per_s_target.mean(), "speedup_mean_of_ratios": g.speedup.mean(),
        "speedup_ratio_of_means": g.time_total_s_target.mean() / g.time_total_s.mean(),
        **{c: g[c].mean() for c in ("time_prefill_s", "time_draft_s", "time_verify_s", "time_accept_s", "time_rollback_s",
                                     "time_host_other_s", "time_total_s", "time_total_s_target")},
        "peak_alloc_GB": g.peak_allocated_bytes.mean() / 1e9 if g.peak_allocated_bytes.notna().any() else None, "n": len(g)})
    spec.groupby(["draft", "gamma"]).apply(agg).to_csv(repo_path("results/task3/spec_main_table.csv"))
    spec.groupby(["draft", "gamma", "workload"]).apply(agg).to_csv(repo_path("results/task3/spec_by_workload.csv"))
    spec.groupby(["draft", "gamma", "len_bin"]).apply(agg).to_csv(repo_path("results/task3/spec_by_length.csv"))
    for r in range(cfg["eval"]["reps"]):
        spec[spec.rep == r].groupby(["draft", "gamma"]).apply(agg).to_csv(repo_path(f"results/task3/spec_main_table_rep{r}.csv"))
    # paired bootstrap vs the original draft (pairs = prompt x rep)
    boot = {}
    for g_ in cfg["eval"]["gammas"]:
        o = spec[(spec.draft == "original") & (spec.gamma == g_)].set_index(["rep", "prompt_id"]).sort_index()
        boot[f"original_gamma{g_}"] = {"throughput_ratio_vs_target": paired_bootstrap_ratio(o.tokens_per_s, o.tokens_per_s_target, nb),
                                       "speedup": bootstrap_mean_ci(o.speedup, nb)}
        for d in spec.draft.unique():
            if d == "original":
                continue
            x = spec[(spec.draft == d) & (spec.gamma == g_)].set_index(["rep", "prompt_id"]).sort_index().loc[o.index]
            boot[f"{d}_gamma{g_}"] = {
                "acceptance_diff_vs_original": paired_bootstrap_mean_diff(x.accepted / x.examined.clip(lower=1),
                                                                          o.accepted / o.examined.clip(lower=1), nb),
                "throughput_ratio_vs_original": paired_bootstrap_ratio(x.tokens_per_s, o.tokens_per_s, nb),
                "throughput_ratio_vs_target": paired_bootstrap_ratio(x.tokens_per_s, x.tokens_per_s_target, nb),
                "speedup": bootstrap_mean_ci(x.speedup, nb)}
    write_json("results/task3/spec_bootstrap.json", boot)
    # cost model
    cm = read_json("results/task3/spec/costmodel.json")
    model = {}
    if cm:
        lens = sorted(int(k) for k in cm if k.isdigit())
        Lp = min(lens, key=lambda L: abs(L - spec.prompt_tokens.mean()))
        for (d, g_), grp in spec.groupby(["draft", "gamma"]):
            c = cm[str(Lp)]["c"].get(d)
            v = cm[str(Lp)]["v"][str(g_)]
            alpha = grp.accepted.sum() / grp.examined.sum()
            exp_acc = None
            if prefix_df is not None:
                sub = prefix_df[(prefix_df.draft == d) & (prefix_df.bank == "teacher") & (prefix_df.range == "short_1_64")]
                exp_acc = float(sub.exp_accept.mean()) if len(sub) else None
            model[f"{d}_gamma{g_}"] = {
                "cost_model_prompt_len": Lp, "c": c, "v_gamma": v, "alpha_empirical": alpha,
                "expected_accept_prefix_bank": exp_acc,
                "S_hat": predicted_speedup(alpha, g_, c, v) if c else None,
                "S_hat_from_prefix_bank": predicted_speedup(exp_acc, g_, c, v) if c and exp_acc else None,
                "S_measured": float(grp.time_total_s_target.mean() / grp.time_total_s.mean()),
                "S_measured_decode_only": float(grp.decode_time_s_target.mean() / grp.decode_time_s.mean()),
                "break_even_alpha": break_even(g_, c, v) if c else None,
                "break_even_exists": (break_even(g_, c, v) is not None) if c else None}
    write_json("results/task3/spec_costmodel_vs_measured.json", model)
    # amortised distillation cost
    amort = {}
    pool = read_json("results/task3/teacher_pool_summary.json") or {}
    merge = read_json("results/task3/merge_check.json") or {}
    for d in draft_names(cfg):
        s = read_json(f"results/task3/distill/{d}/summary.json")
        if not s:
            continue
        train_s = s["wall_seconds"] + (pool.get("generation_seconds", 0.0) if d.startswith("offpolicy") else 0.0) \
            + merge.get(d, {}).get("merge_seconds", 0.0)
        for g_ in cfg["eval"]["gammas"]:
            x = spec[(spec.draft == d) & (spec.gamma == g_)]
            o = spec[(spec.draft == "original") & (spec.gamma == g_)]
            if not len(x):
                continue
            save_vs_target = float(x.time_total_s_target.mean() - x.time_total_s.mean())
            save_vs_orig = float(o.time_total_s.mean() - x.time_total_s.mean())
            amort[f"{d}_gamma{g_}"] = {
                "upfront_seconds": train_s, "per_request_saving_vs_target_s": save_vs_target,
                "per_request_saving_vs_original_draft_s": save_vs_orig,
                "requests_to_break_even_vs_target": train_s / save_vs_target if save_vs_target > 0 else None,
                "requests_to_break_even_vs_original": train_s / save_vs_orig if save_vs_orig > 0 else None}
    write_json("results/task3/amortised_cost.json", amort)
    # fixed-64 diagnostic and unmerged wrapper overhead
    for part in ("fixed64", "unmerged"):
        q = repo_path(f"results/task3/spec/{part}.jsonl")
        if q.exists():
            f = pd.DataFrame(read_jsonl(q)).drop(columns=["output_ids"])
            f.groupby(["kind", "draft", "gamma"])[["tokens", "tokens_per_s", "time_total_s", "time_draft_s", "accepted",
                                                    "examined"]].mean().to_csv(repo_path(f"results/task3/spec_{part}_table.csv"))


def student_tables():
    p = repo_path("results/task3/student_eval.jsonl")
    if p.exists():
        df = pd.DataFrame(read_jsonl(p))
        cols = [c for c in ("correct", "contains", "unextractable", "truncated", "tokens") if c in df]
        df.groupby(["model", "workload"])[cols].mean().to_csv(repo_path("results/task3/student_eval_table.csv"))


def distill_tables(cfg):
    rows = []
    for d in draft_names(cfg):
        s = read_json(f"results/task3/distill/{d}/summary.json")
        if s:
            rows.append({"draft": d, **{k: v for k, v in s.items() if not isinstance(v, dict) or k in ("costs_s",)}})
    if rows:
        pd.json_normalize(rows).to_csv(repo_path("results/task3/distill_summary.csv"), index=False)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    cfg = load_yaml(p.parse_args(argv).config)
    nb = cfg["eval"]["bootstrap"]
    pdf = prefix_tables(cfg, nb)
    spec_tables(cfg, nb, pdf)
    student_tables()
    distill_tables(cfg)


if __name__ == "__main__":
    main()
