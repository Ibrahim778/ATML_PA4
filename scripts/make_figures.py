"""Report figures from committed results (CPU only): python -m scripts.make_figures --task {1,2,3,all}

Writes report/figures/t<task>_*.pdf. Every figure reads only results/ (and ids/), so it is reproducible
from the committed machine-readable files. Categorical colours follow one fixed order (never cycled);
sequential maps use a single hue; one y-axis per panel.
"""
import argparse
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.io import read_json, read_jsonl, repo_path  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = "Blues"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
                     "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 6, "font.size": 9,
                     "legend.frameon": False, "figure.dpi": 150})
OUT = repo_path("report/figures")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


# ----------------------------------------------------------------------------- Task 1
def task1():
    s = read_json("results/task1/summary.json")
    if not s:
        return
    df = pd.DataFrame(s)
    base = df[df.condition == "fp16"].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, col, lab in [(axes[0], "wikitext_ppl", "WikiText-2 PPL"), (axes[1], "c4_ppl", "C4-val PPL")]:
        for i, (m, sel) in enumerate([("Magnitude (P1)", df.condition.str.startswith("mag_")),
                                      ("Wanda (P2)", df.condition.str.match(r"wanda_\d")),
                                      ("Nonuniform Wanda (P3)", df.condition.str.startswith("p3_")),
                                      ("Wanda 2:4", df.condition == "wanda24_50")]):
            d = df[sel].sort_values("achieved_sparsity")
            ax.plot(d.achieved_sparsity, d[col], marker="o", color=CAT[i], label=m)
        ax.axhline(base[col], color="0.5", lw=1, ls="--", label="FP16")
        ax.set_yscale("log"); ax.set_xlabel("achieved eligible-weight sparsity"); ax.set_ylabel(lab + " (log)")
    axes[0].legend(fontsize=7)
    save(fig, "t1_pruning_quality")
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3))
    for ax, col, lab in [(axes[0], "wikitext_ppl", "WikiText-2 PPL"), (axes[1], "hs512_acc_norm", "HellaSwag acc_norm (512)")]:
        for i, (m, pre) in enumerate([("Uniform RTN (Q1)", "q1_"), ("AWQ-style (Q2)", "q2_"), ("Mixed (Q3)", "q3_")]):
            d = df[df.condition.str.startswith(pre)].sort_values("total_bytes")
            ax.plot(d.total_bytes / 1e9, d[col], marker="o", color=CAT[i], label=m)
        ax.scatter([base.dense_fp16_total_bytes / 1e9], [base[col]], color="0.3", marker="s", label="FP16", zorder=3)
        if col == "wikitext_ppl":
            ax.set_yscale("log")
        ax.set_xlabel("total packed model bytes incl. metadata (GB)"); ax.set_ylabel(lab)
    axes[0].legend(fontsize=7)
    save(fig, "t1_quant_quality_vs_bytes")
    sens = read_json("results/task1/sensitivity.json")
    if sens:
        n = len(sens["block_loss"]["delta_nll"])
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
        axes[0].bar(range(n), sens["block_owl"]["5"], color=CAT[0]); axes[0].set_title("OWL outlier ratio (M=5)")
        axes[1].bar(range(n), sens["block_loss"]["delta_nll"], color=CAT[1]); axes[1].set_title("isolated 75% Wanda: dNLL (calib)")
        for i, s_ in enumerate((50, 75)):
            al = read_json(f"results/task1/alloc_p3_{s_}.json")
            if al:
                axes[2].plot(range(n), al["block_sparsity"], marker="o", color=CAT[i], label=f"P3 target {s_}%")
        axes[2].set_title("selected block sparsity"); axes[2].legend(fontsize=7)
        for ax in axes:
            ax.set_xlabel("block")
        save(fig, "t1_p3_sensitivity_allocation")
        uq = sens["unit_quant"]
        grps = ["qkv", "o", "gate_up", "down"]
        mat = np.array([[uq[f"{l}.{g}"]["3"]["rel_err"] for g in grps] for l in range(n)]).T
        fig, axes = plt.subplots(1, 3, figsize=(10, 2.6))
        im = axes[0].imshow(np.log10(mat), aspect="auto", cmap=SEQ); axes[0].set_title("log10 rel. output err, AWQ INT3")
        fig.colorbar(im, ax=axes[0])
        for k, (ax, name) in enumerate(zip(axes[1:], ("int4budget", "int3budget"))):
            al = read_json(f"results/task1/alloc_q3_{name}.json")
            if al:
                b = np.array([[al["bits_by_unit"][f"{l}.{g}"] for g in grps] for l in range(n)]).T
                im = ax.imshow(b, aspect="auto", cmap=SEQ, vmin=2, vmax=8); ax.set_title(f"Q3 bits ({name})")
                fig.colorbar(im, ax=ax)
        for ax in axes:
            ax.set_yticks(range(4)); ax.set_yticklabels(grps); ax.set_xlabel("block"); ax.grid(False)
        save(fig, "t1_q3_sensitivity_bits")


# ----------------------------------------------------------------------------- Task 2
def task2():
    p = repo_path("results/task2/ops_bench.jsonl")
    if p.exists():
        df = pd.DataFrame(read_jsonl(p))
        df = df[df.status == "ok"]
        keep = ["dense", "tiled_128", "sdpa_default", "sdpa_flash_attention", "sdpa_efficient_attention", "sdpa_math"]
        for dt in df.dtype.unique():
            fig, axes = plt.subplots(1, 3, figsize=(10, 2.8))
            for i, m in enumerate([k for k in keep if k in set(df.method)]):
                d = df[(df.method == m) & (df.dtype == dt)].sort_values("L")
                if not len(d):
                    continue
                axes[0].plot(d.L, [x["mean"] for x in d.fwd_ms], marker="o", color=CAT[i], label=m)
                fb = d[d.bwd_status == "ok"] if "bwd_status" in d.columns else d.iloc[:0]
                axes[1].plot(fb.L, [x["mean"] for x in fb.fwd_bwd_ms], marker="o", color=CAT[i], label=m)
                axes[2].plot(d.L, [x["peak_allocated_bytes"] / 2**20 for x in d.fwd_peak], marker="o", color=CAT[i], label=m)
            for ax, t in zip(axes, ("forward (ms)", "forward+backward (ms)", "peak allocated, forward (MiB)")):
                ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_xlabel("sequence length L"); ax.set_title(t)
            axes[0].legend(fontsize=6)
            save(fig, f"t2_ops_{dt}")
    runs = sorted(glob.glob(str(repo_path("results/task2/mqar/*_s6304/curve.jsonl"))))
    if runs:
        fig, ax = plt.subplots(figsize=(6, 3.2))
        for i, c in enumerate(runs[:8]):
            cur = [r for r in read_jsonl(c) if "train_loss" in r]
            ax.plot([r["update"] for r in cur], [r["train_loss"] for r in cur], color=CAT[i % 8], lw=1.5,
                    label=os.path.basename(os.path.dirname(c)).replace("_s6304", ""))
        ax.set_xlabel("optimizer update"); ax.set_ylabel("train CE (query positions)"); ax.legend(fontsize=6, ncol=2)
        save(fig, "t2_mqar_curves_a")
        if len(runs) > 8:
            fig, ax = plt.subplots(figsize=(6, 3.2))
            for i, c in enumerate(runs[8:]):
                cur = [r for r in read_jsonl(c) if "train_loss" in r]
                ax.plot([r["update"] for r in cur], [r["train_loss"] for r in cur], color=CAT[i % 8], lw=1.5,
                        label=os.path.basename(os.path.dirname(c)).replace("_s6304", ""))
            ax.set_xlabel("optimizer update"); ax.set_ylabel("train CE (query positions)"); ax.legend(fontsize=6, ncol=2)
            save(fig, "t2_mqar_curves_b")
    h = read_json("results/task2/mqar_heatmaps.json")
    if h:
        names = sorted(h)
        cols = 4
        rows = int(np.ceil(len(names) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(10, 2.1 * rows), squeeze=False)
        for ax, n in zip(axes.flat, names):
            d = pd.DataFrame(h[n]).T
            d = d[sorted(d.columns, key=lambda s: float(s.strip("[(").split(",")[0]))]
            ax.imshow(d.values.astype(float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
            ax.set_title(n, fontsize=7); ax.set_yticks(range(len(d))); ax.set_yticklabels([f"K={k}" for k in d.index], fontsize=6)
            ax.set_xticks(range(len(d.columns))); ax.set_xticklabels(d.columns, fontsize=5, rotation=30); ax.grid(False)
            for (r, c), v in np.ndenumerate(d.values.astype(float)):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5, color="white" if v > 0.6 else "black")
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        save(fig, "t2_mqar_heatmaps")
    t = repo_path("results/task2/kv_by_target_tokens.csv")
    if t.exists():
        d = pd.read_csv(t)
        meths = list(dict.fromkeys(d.method))
        fig, ax = plt.subplots(figsize=(6, 3))
        w = 0.8 / len(meths)
        for i, m in enumerate(meths):
            x = d[d.method == m]
            ax.bar(np.arange(len(x)) + i * w, x.correct, width=w * 0.92, color=CAT[i], label=m)
        ax.set_xticks(np.arange(len(x)) + 0.4 - w / 2); ax.set_xticklabels([f"~{v} tokens" for v in x.target_tokens])
        ax.set_ylabel("exact-match retrieval"); ax.set_ylim(0, 1.05); ax.legend(fontsize=6, ncol=2)
        save(fig, "t2_kv_accuracy_by_length")


# ----------------------------------------------------------------------------- Task 3
def task3():
    ds = sorted(glob.glob(str(repo_path("results/task3/distill/*/updates.jsonl"))))
    if ds:
        fig, ax = plt.subplots(figsize=(5.5, 3))
        for i, p in enumerate(ds):
            u = read_jsonl(p)
            ax.plot([r["teacher_scored_tokens_cum"] for r in u], [r["loss_kl_per_token"] for r in u], color=CAT[i], lw=1.2,
                    label=os.path.basename(os.path.dirname(p)))
        ax.set_xlabel("teacher-scored response tokens"); ax.set_ylabel("forward KL per token"); ax.legend(fontsize=7)
        save(fig, "t3_distill_loss")
    p = repo_path("results/task3/prefix_by_position.csv")
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.bank == "teacher"]
        fig, ax = plt.subplots(figsize=(5.5, 3))
        for i, (dr, g) in enumerate(d.groupby("draft", sort=False)):
            ax.plot(g.pos_bin, g.exp_accept, marker="o", color=CAT[i], label=dr)
        ax.set_xlabel("response position bin (teacher bank)"); ax.set_ylabel("expected acceptance 1 - TV"); ax.legend(fontsize=7)
        save(fig, "t3_prefix_accept_by_position")
    cm = read_json("results/task3/spec_costmodel_vs_measured.json")
    if cm:
        fig, ax = plt.subplots(figsize=(4.2, 3.4))
        k = [x for x in cm if cm[x]["S_hat"] is not None]
        sh, sm = [cm[x]["S_hat"] for x in k], [cm[x]["S_measured"] for x in k]
        for i, g in enumerate((2, 4)):
            idx = [j for j, x in enumerate(k) if x.endswith(f"gamma{g}")]
            ax.scatter([sh[j] for j in idx], [sm[j] for j in idx], color=CAT[i], label=f"gamma={g}", s=36)
        lim = [0, max(sh + sm) * 1.1]
        ax.plot(lim, lim, color="0.6", lw=1, ls="--", label="measured = predicted")
        ax.set_xlabel("predicted speedup S_hat"); ax.set_ylabel("measured speedup"); ax.legend(fontsize=7)
        save(fig, "t3_speedup_pred_vs_measured")
    t = repo_path("results/task3/spec_main_table.csv")
    if t.exists():
        d = pd.read_csv(t)
        parts = ["time_prefill_s", "time_draft_s", "time_verify_s", "time_accept_s", "time_rollback_s", "time_host_other_s"]
        lab = [f"{r.draft}\ng={r.gamma}" for r in d.itertuples()]
        fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(d)), 3.2))
        bottom = np.zeros(len(d))
        for i, c in enumerate(parts):
            ax.bar(range(len(d)), d[c], bottom=bottom, color=CAT[i], label=c.replace("time_", "").replace("_s", ""),
                   edgecolor="white", linewidth=1)
            bottom += d[c].values
        ax.scatter(range(len(d)), d.time_total_s_target, color="0.2", marker="_", s=200, label="target-only total")
        ax.set_xticks(range(len(d))); ax.set_xticklabels(lab, fontsize=6); ax.set_ylabel("seconds per request (64-token cap)")
        ax.legend(fontsize=6, ncol=3)
        save(fig, "t3_round_time_decomposition")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="all")
    a = p.parse_args(argv)
    for t, f in (("1", task1), ("2", task2), ("3", task3)):
        if a.task in (t, "all"):
            f()


if __name__ == "__main__":
    main()
