"""Report figures from committed results (CPU only): python -m scripts.make_figures --task {1,2,3,all}

Writes report/figures/t<task>_*.png (300 dpi). Every figure reads only results/ (and ids/), so it is
reproducible from the committed machine-readable files. Figures are compact tiled small multiples: one
metric per panel with its title above it, bold row labels on the left when a figure has several rows. Categorical colours follow one fixed order (never cycled); sequential maps use a single
hue; one y-axis per panel; light background grid on line/bar panels, none on heatmaps.
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common.io import read_json, read_jsonl, repo_path  # noqa: E402

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SEQ = "Blues"
plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.6,
    "axes.linewidth": 0.8, "axes.edgecolor": "0.25", "axes.titlesize": 8, "axes.titlepad": 3,
    "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "lines.linewidth": 1.2, "lines.markersize": 3.5, "font.size": 7,
    "legend.frameon": False, "legend.fontsize": 6, "legend.handlelength": 1.5,
    "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})
PW, PH = 1.65, 1.35          # size of one panel (inches); figures are tiled from these
OUT = repo_path("report/figures")


def grid(rows, cols, w=PW, h=PH, **kw):
    fig, axes = plt.subplots(rows, cols, figsize=(w * cols, h * rows), squeeze=False, **kw)
    return fig, axes


def row_label(ax, text):
    """Bold label to the left of a row (as in a small-multiples grid)."""
    ax.annotate(text, xy=(0, 0.5), xycoords="axes fraction", xytext=(-ax.yaxis.labelpad - 26, 0),
                textcoords="offset points", ha="right", va="center", rotation=90, fontsize=9, fontweight="bold")


def legend_right(ax, **kw):
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), **kw)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4, w_pad=0.8, h_pad=0.8)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ----------------------------------------------------------------------------- Task 1
def task1():
    s = read_json("results/task1/summary.json")
    if not s:
        return
    df = pd.DataFrame(s)
    base = df[df.condition == "fp16"].iloc[0]
    metrics = [("wikitext_ppl", "WikiText-2 PPL", True), ("c4_ppl", "C4-val PPL", True),
               ("hs512_acc_norm", "HellaSwag (512)", False)]
    prune = [("Magnitude (P1)", df.condition.str.startswith("mag_")),
             ("Wanda (P2)", df.condition.str.match(r"wanda_\d")),
             ("Nonuniform Wanda (P3)", df.condition.str.startswith("p3_")),
             ("Wanda 2:4", df.condition == "wanda24_50")]
    quant = [("Uniform RTN (Q1)", "q1_"), ("AWQ-style (Q2)", "q2_"), ("Mixed (Q3)", "q3_")]
    fig, axes = grid(2, 3)
    for j, (col, lab, logy) in enumerate(metrics):
        ax = axes[0, j]
        for i, (m, sel) in enumerate(prune):
            d = df[sel].sort_values("achieved_sparsity")
            ax.plot(d.achieved_sparsity * 100, d[col], marker="o", color=CAT[i], label=m)
        ax.axhline(base[col], color="0.5", lw=0.8, ls="--", label="FP16")
        ax.set_title(lab); ax.set_xlabel("sparsity (%)"); ax.set_xticks([25, 50, 75])
        ax = axes[1, j]
        for i, (m, pre) in enumerate(quant):
            d = df[df.condition.str.startswith(pre)].sort_values("total_bytes")
            ax.plot(d.total_bytes / 1e9, d[col], marker="o", color=CAT[i], label=m)
        ax.set_title(lab); ax.set_xlabel("packed size (GB)")
        if logy:
            axes[0, j].set_yscale("log")   # pruning spans 10^1-10^6; the quantization row stays linear
    row_label(axes[0, 0], "Pruning"); row_label(axes[1, 0], "Quantization")
    legend_right(axes[0, 2]); legend_right(axes[1, 2])
    save(fig, "t1_quality")

    sens = read_json("results/task1/sensitivity.json")
    if sens:
        n = len(sens["block_loss"]["delta_nll"])
        fig, axes = grid(1, 3)
        axes = axes[0]
        axes[0].bar(range(n), sens["block_owl"]["5"], color=CAT[0], width=0.8); axes[0].set_title("OWL outlier ratio (M=5)")
        axes[1].bar(range(n), sens["block_loss"]["delta_nll"], color=CAT[1], width=0.8)
        axes[1].set_title("block-loss probe ΔNLL")
        for i, s_ in enumerate((50, 75)):
            al = read_json(f"results/task1/alloc_p3_{s_}.json")
            if al:
                axes[2].plot(range(n), np.array(al["block_sparsity"]) * 100, marker="o", color=CAT[i], label=f"target {s_}%")
        axes[2].set_title("P3 block sparsity (%)"); legend_right(axes[2])
        for ax in axes:
            ax.set_xlabel("block")
        save(fig, "t1_p3_sensitivity_allocation")
        uq = sens["unit_quant"]
        grps = ["qkv", "o", "gate_up", "down"]
        mat = np.array([[uq[f"{l}.{g}"]["3"]["rel_err"] for g in grps] for l in range(n)]).T
        fig, axes = grid(1, 3, w=2.1, h=1.2)
        axes = axes[0]
        im = axes[0].imshow(np.log10(mat), aspect="auto", cmap=SEQ); axes[0].set_title("log10 rel. output error (INT3)")
        fig.colorbar(im, ax=axes[0], fraction=0.05, pad=0.03).ax.tick_params(labelsize=6)
        for ax, name, t in zip(axes[1:], ("int4budget", "int3budget"), ("Q3 bits (INT4 budget)", "Q3 bits (INT3 budget)")):
            al = read_json(f"results/task1/alloc_q3_{name}.json")
            if al:
                levels = [2, 3, 4, 8]       # discrete bit widths -> one colour step each
                b = np.array([[levels.index(al["bits_by_unit"][f"{l}.{g}"]) for g in grps] for l in range(n)]).T
                cmap = matplotlib.colors.ListedColormap(plt.get_cmap(SEQ)(np.linspace(0.2, 0.95, len(levels))))
                im = ax.imshow(b, aspect="auto", cmap=cmap, vmin=-0.5, vmax=len(levels) - 0.5); ax.set_title(t)
                cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, ticks=range(len(levels)))
                cb.ax.set_yticklabels(levels); cb.ax.tick_params(labelsize=6)
        for ax in axes:
            ax.set_yticks(range(4)); ax.set_yticklabels(grps); ax.set_xlabel("block"); ax.grid(False)
        save(fig, "t1_q3_sensitivity_bits")


# ----------------------------------------------------------------------------- Task 2
TAB = repo_path("report/tables")
T2_RUN_ORDER = ["dense_mixed_K4", "dense_mixed_K8", "dense_mixed_K16", "dense_near_K16",
                "window_near_K4", "window_near_K8", "window_near_K16", "window_mixed_K16",
                "dilated_mixed_K4", "dilated_mixed_K16", "linear_mixed_K4", "linear_mixed_K8", "linear_mixed_K16",
                "delta_mixed_K16",
                "control_dense_mixed_K16_as_window", "control_dense_near_K16_as_window", "control_dense_mixed_K16_as_topk"]
KV_NAMES = {"fp16": "FP16 (full)", "sink_recent": "Sink + recent", "question_aware": "Question-aware",
            "int4_tokenwise": "INT4 token-wise", "int4_ck_tv": "INT4 ch-K/tok-V", "hybrid": "FP16 + INT2 hybrid",
            "int2_ck_tv": "INT2 ch-K/tok-V"}
DIST_BINS = ["[0, 32)", "[32, 64)", "[64, 128)", "[128, 256)"]


def run_label(name):
    """dense_mixed_K16 -> 'dense, mixed, K=16'; control_dense_mixed_K16_as_window -> 'dense mixed K=16 -> window (test)'."""
    if name.startswith("control_"):
        base, test = name[len("control_"):].split("_as_")
        a, r, k = base.split("_")
        return f"{a} {r} K={k[1:]} → {test} (test only)"
    a, r, k = name.split("_")
    return f"{a}, {r}, K={k[1:]}"


def run_k(name):
    base = name[len("control_"):].split("_as_")[0] if name.startswith("control_") else name
    return int(base.split("_")[2][1:])


def tex_escape(s):
    return (str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("→", r"$\to$")
            .replace("±", r"$\pm$").replace("−", r"$-$"))


def write_tex(name, header, rows, caption, colspec=None):
    """Booktabs table -> report/tables/<name>.tex (caption is a factual placeholder to edit)."""
    TAB.mkdir(parents=True, exist_ok=True)
    colspec = colspec or ("l" + "r" * (len(header) - 1))
    lines = [r"\begin{table}[t]", r"\centering", r"\small", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(tex_escape(h) for h in header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r is None else " & ".join(tex_escape(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{caption}}}", rf"\label{{tab:{name}}}", r"\end{table}", ""]
    (TAB / f"{name}.tex").write_text("\n".join(lines))
    print("wrote", TAB / f"{name}.tex")


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    return f"{x:.{nd}f}"


def task2():
    # ---- Part A: latency / memory curves, one figure per dtype
    p = repo_path("results/task2/ops_bench.jsonl")
    if p.exists():
        df = pd.DataFrame(read_jsonl(p))
        ok = df[df.status == "ok"]
        keep = ["dense", "tiled_128", "sdpa_default", "sdpa_flash_attention", "sdpa_efficient_attention", "sdpa_math"]
        for dt in list(ok.dtype.unique()):              # one figure per dtype (FP16 main text, FP32 appendix)
            fig, axes = grid(1, 3)
            r = 0
            for i, m in enumerate(keep):
                d = ok[(ok.method == m) & (ok.dtype == dt)].sort_values("L")
                if not len(d):
                    continue
                axes[r, 0].plot(d.L, [x["mean"] for x in d.fwd_ms], marker="o", color=CAT[i], label=m)
                fb = d[d.bwd_status == "ok"] if "bwd_status" in d.columns else d.iloc[:0]
                axes[r, 1].plot(fb.L, [x["mean"] for x in fb.fwd_bwd_ms], marker="o", color=CAT[i], label=m)
                axes[r, 2].plot(d.L, [x["peak_allocated_bytes"] / 2**20 for x in d.fwd_peak], marker="o", color=CAT[i], label=m)
            for ax, t in zip(axes[r], ("forward (ms)", "fwd + bwd (ms)", "peak alloc., fwd (MiB)")):
                ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(t)
                ax.set_xlabel("sequence length L")
            legend_right(axes[r, 2])
            save(fig, f"t2_ops_{str(dt).replace('float', 'fp')}")

        # ---- Part A: output / gradient error vs the FP32 dense reference
        def grad_err(g):
            return max(v["rel_fro"] for v in g.values()) if isinstance(g, dict) else np.nan
        errm = ["dense", "tiled_128", "sdpa_default", "sdpa_flash_attention", "sdpa_efficient_attention", "sdpa_math"]
        fig, axes = grid(1, 2, w=2.0)
        for i, m in enumerate(errm):
            for dt, ls in (("float16", "-"), ("float32", "--")):
                d = ok[(ok.method == m) & (ok.dtype == dt)].sort_values("L")
                oe = [x["rel_fro"] if isinstance(x, dict) else np.nan for x in d.out_err_vs_fp32_dense]
                ge = [grad_err(x) for x in d.grad_err_vs_fp32_dense]
                for ax, y in zip(axes[0], (oe, ge)):
                    y = np.array(y, dtype=float); y[y <= 0] = np.nan        # FP32 dense is the reference itself (error 0)
                    if np.isfinite(y).any():
                        ax.plot(d.L, y, ls=ls, marker="o", ms=2.5, color=CAT[i], label=f"{m} ({dt.replace('float', 'FP')})")
        for ax, t in zip(axes[0], ("output error (rel.)", "gradient error (rel., max)")):
            ax.set_xscale("log", base=2); ax.set_yscale("log"); ax.set_title(t); ax.set_xlabel("sequence length L")
        hs, ls_ = axes[0, 1].get_legend_handles_labels()
        fig.legend(hs, ls_, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=3, fontsize=5.5)
        save(fig, "t2_ops_error")

        # ---- Part A: backend / unsupported table
        checks = read_json("results/task2/ops_checks.json") or {}
        disp = {k: v.get("backend") for k, v in checks.get("sdpa_dispatch", {}).items()}
        rows = []
        for m in ["dense", "tiled_128", "sdpa_default", "sdpa_flash_attention", "sdpa_efficient_attention",
                  "sdpa_cudnn_attention", "sdpa_math"]:
            cells = [m]
            for dt in ("float16", "float32"):
                d = df[(df.method == m) & (df.dtype == dt)]
                if not len(d):
                    cells.append("--"); continue
                if (d.status != "ok").all():
                    cells.append(d.status.iloc[0]); continue
                s = "ok"
                skip = d[(d.status == "ok") & (d.bwd_status != "ok")]
                if len(skip):
                    s += f"; fwd only at L={','.join(str(x) for x in sorted(skip.L))}"
                cells.append(s)
            rows.append(cells)
        dtxt = "; ".join(f"{k.replace('float', 'FP').replace('_L', ', L=')}: {v}" for k, v in disp.items())
        write_tex("t2_ops_backends", ["Method", "FP16", "FP32"], rows,
                  "Attention operators by dtype: run status and skipped backward passes. Errors are measured against "
                  "the dense FP32 reference, computed up to L=4096. "
                  f"Default SDPA dispatch (profiler): {tex_escape(dtxt)}.", "lll")

    # ---- Part B: learning curves, all three seeds per run
    curves = sorted(glob.glob(str(repo_path("results/task2/mqar/*_s*/curve.jsonl"))))
    by_run = {}
    for c in curves:
        d = os.path.basename(os.path.dirname(c))
        run, seed = d.rsplit("_s", 1)
        by_run.setdefault(run, []).append((seed, c))
    if by_run:
        runs = [r for r in T2_RUN_ORDER if r in by_run] + sorted(set(by_run) - set(T2_RUN_ORDER))
        cols = 5                                   # fewer columns -> larger text when scaled to the page width
        rows_n = int(np.ceil(len(runs) / cols))
        fig, axes = grid(rows_n, cols, w=1.75, h=1.3, sharey=True)
        for k, (ax, run) in enumerate(zip(axes.flat, runs)):
            for j, (seed, c) in enumerate(sorted(by_run[run])):
                cur = [r for r in read_jsonl(c) if "train_loss" in r]
                ax.plot([r["update"] for r in cur], [r["train_loss"] for r in cur], color=CAT[j], lw=0.9, label=f"seed {seed}")
            ax.axhline(np.log(run_k(run)), color="0.5", lw=0.6, ls=":", label="ln K")   # "any in-context value" plateau
            ax.set_title(run_label(run).replace(",", ""), fontsize=11.5)
            ax.tick_params(labelsize=9.5)
            if k % cols == 0:
                ax.set_ylabel("train CE", fontsize=11.5)
            if k >= (rows_n - 1) * cols:
                ax.set_xlabel("update", fontsize=11.5)
        spare = list(axes.flat)[len(runs):]
        for ax in spare:
            ax.axis("off")
        hs, ls_ = axes.flat[0].get_legend_handles_labels()
        if spare:                                  # legend in the empty panel
            spare[0].legend(hs, ls_, fontsize=10.5, loc="center", handlelength=2.5)
        else:
            axes.flat[0].legend(fontsize=8.5, loc="upper right")
        save(fig, "t2_mqar_curves")

    # ---- Part B: heatmaps. Full grid (appendix) + compact one-panel version (main text)
    h = read_json("results/task2/mqar_heatmaps.json")
    if h:
        names = sorted(h)
        cols = 6
        rows_n = int(np.ceil(len(names) / cols))
        fig, axes = grid(rows_n, cols, w=1.45, h=1.05)
        for ax, n in zip(axes.flat, names):
            d = pd.DataFrame(h[n]).T
            d = d[sorted(d.columns, key=lambda s: float(s.strip("[(").split(",")[0]))]
            ax.imshow(d.values.astype(float), cmap=SEQ, vmin=0, vmax=1, aspect="auto")
            ax.set_title(n.replace("control_", "ctrl ").replace("_", " "), fontsize=5.5)
            ax.set_yticks(range(len(d))); ax.set_yticklabels([f"K={k}" for k in d.index], fontsize=5)
            ax.set_xticks(range(len(d.columns))); ax.set_xticklabels(d.columns, fontsize=4.5, rotation=30)
            ax.tick_params(length=2); ax.grid(False)
            for (r, c), v in np.ndenumerate(d.values.astype(float)):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=4.5, color="white" if v > 0.6 else "black")
        for ax in list(axes.flat)[len(names):]:
            ax.axis("off")
        save(fig, "t2_mqar_heatmaps")

        # compact, horizontal: one column per model (evaluated at the K it was trained on), rows = distance bins
        A = {"dense": "D", "window": "W", "dilated": "S", "linear": "L", "delta": "\u0394", "topk": "T"}
        R = {"mixed": "m", "near": "n"}

        def short(n):
            if n.startswith("control_"):
                base, test = n[len("control_"):].split("_as_")
                a, r, k = base.split("_")
                return f"{A[a]}{R[r]}{k[1:]}\n\u2192{A[test]}"
            a, r, k = n.split("_")
            return f"{A[a]}\n{R[r]}{k[1:]}"

        order = [n for n in T2_RUN_ORDER if n in h]
        M = np.array([[h[n][str(run_k(n))][b] for b in DIST_BINS] for n in order], dtype=float).T
        fig, ax = plt.subplots(figsize=(0.42 * len(order) + 0.6, 1.9))
        ax.imshow(M, cmap=SEQ, vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(order))); ax.set_xticklabels([short(n) for n in order], fontsize=8)
        ax.set_yticks(range(len(DIST_BINS))); ax.set_yticklabels(["0\u201332", "32\u201364", "64\u2013128", "128+"], fontsize=8)
        ax.set_ylabel("distance", fontsize=8.5); ax.grid(False); ax.tick_params(length=2)
        for (r, c), v in np.ndenumerate(M):
            ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.6 else "black")
        for x in (3.5, 7.5, 9.5, 12.5, 13.5):                               # separate attention families / controls
            if x < len(order):
                ax.axvline(x, color="white", lw=2)
        ax.axhline(1.5, color="0.3", lw=0.8, ls="--")                       # W=64 boundary
        ax.set_title("D dense, W window (64), S local/dilated, L linear, \u0394 delta, T top-k;  m mixed, n near; "
                     "number = K;  \u2192X = mask X imposed at test only", fontsize=7.5, loc="left", pad=6)
        save(fig, "t2_mqar_heatmap_compact")

    # ---- Part B: near / far / mixed accuracy table (mean +- std over seeds, at the training K)
    s = repo_path("results/task2/mqar_summary.csv")
    if s.exists():
        d = pd.read_csv(s).set_index(["run", "cell"])
        rows = []
        for n in [r for r in T2_RUN_ORDER if r in d.index.get_level_values(0)]:
            k = run_k(n)
            cells = [run_label(n)]
            for reg in ("near", "far", "mixed"):
                try:
                    m, sd = d.loc[(n, f"K{k}_{reg}"), ["mean", "std"]]
                    cells.append(f"{m:.2f} \u00b1 {sd:.2f}")
                except KeyError:
                    cells.append("--")
            cells.append(f"{1 / k:.3f}")
            rows.append(cells)
            if n in ("dense_near_K16", "window_mixed_K16", "dilated_mixed_K16", "linear_mixed_K16", "delta_mixed_K16"):
                rows.append(None)
        if rows and rows[-1] is None:
            rows.pop()
        write_tex("t2_mqar_regimes", ["Model (trained)", "Near", "Far", "Mixed", "1/K"], rows,
                  "MQAR test accuracy at the training K (mean $\\pm$ std over seeds 6304--6306). "
                  "Label-space chance is 1/64; far queries ($\\ge$128) are outside the W=64 two-layer receptive field (126).")

    # ---- Part B: theoretical vs measured resource cost
    th = read_json("results/task2/mqar_theoretical.json")
    bp = repo_path("results/task2/mqar_bench.jsonl")
    if th and bp.exists():
        bench = {(r["op"], r["T"]): r for r in read_jsonl(bp)}
        rows = []
        for op in ("dense", "window", "dilated", "topk", "linear", "delta"):
            t256 = th["T256"].get(op, {})
            pairs = t256.get("pairs_per_head", t256.get("pairs_mean_over_heads"))
            sb = lambda T: (th[f"T{T}"].get(op, {}).get("state_bytes_per_layer_at_T") or th[f"T{T}"].get(op, {}).get("state_bytes_per_layer"))
            b256, b8k = bench.get((op, 256), {}), bench.get((op, 8192), {})
            rows.append([op, f"{int(pairs):,}" if pairs else "--",
                         f"{sb(256) / 1024:.1f}" if sb(256) else "--", f"{sb(8192) / 1024:.1f}" if sb(8192) else "--",
                         fmt(b256.get("fwd_ms", {}).get("mean"), 2), fmt(b8k.get("fwd_ms", {}).get("mean"), 2),
                         f"{b8k['peak']['peak_allocated_bytes'] / 2**20:,.0f}" if b8k.get("peak") else "--"])
        write_tex("t2_mqar_cost", ["Attention", "Pairs/head (T=256)", "KiB/layer T=256", "KiB/layer T=8192",
                                   "fwd ms T=256", "fwd ms T=8192", "peak MiB T=8192"], rows,
                  "Theoretical (attended pairs per head, persistent KV/state bytes per layer) versus measured "
                  "forward-only cost (B=8, random weights). Window, dilated and top-k use dense masks/scores, linear "
                  "materialises a prefix tensor and delta is a Python loop, so measured cost reflects the implementation, "
                  "not an efficient kernel.")

    # ---- Part C: main matched-budget table
    mt = repo_path("results/task2/kv_main_table.csv")
    if mt.exists():
        d = pd.read_csv(mt).set_index("method")
        order = [m for m in ("fp16", "sink_recent", "question_aware", "int4_tokenwise", "int4_ck_tv", "hybrid") if m in d.index]
        rows = []
        for m in order:
            r = d.loc[m]
            ev = r.evidence_retained_frac
            rows.append([KV_NAMES[m], fmt(r.correct, 3), fmt(r.nll_ref_answer, 3), fmt(r.post_prefill_kl, 4),
                         fmt(ev, 3) if pd.notna(ev) else "--", fmt(r.fraction_of_fp16_bytes, 3)])
        write_tex("t2_kv_main", ["Method", "Exact match", "Ref.-answer NLL", "Logit KL", "Evidence kept",
                                 "Frac. FP16 bytes"], rows,
                  "KV-cache methods at the matched INT4 budget (180 prompts; FP16 reference correct on all, so "
                  "conditional accuracy equals exact match). Evidence kept = fraction of gold evidence tokens stored in FP16.")

        # paired bootstrap for principal differences
        bs = read_json("results/task2/kv_bootstrap.json") or {}
        pairs = [("question_aware", "sink_recent"), ("int4_ck_tv", "int4_tokenwise"), ("question_aware", "int4_ck_tv"),
                 ("hybrid", "question_aware"), ("hybrid", "int4_ck_tv")]
        rows = []
        for a, b in pairs:
            k = f"{a}_minus_{b}"
            if k not in bs:
                continue
            acc, nll = bs[k]["accuracy"], bs[k]["nll_ref_answer"]
            rows.append([f"{KV_NAMES[a]} − {KV_NAMES[b]}",
                         f"{acc['diff']:+.3f} [{acc['ci_low']:+.3f}, {acc['ci_high']:+.3f}]",
                         f"{nll['diff']:+.3f} [{nll['ci_low']:+.3f}, {nll['ci_high']:+.3f}]"])
        if rows:
            n_boot = next(iter(bs.values()))["accuracy"].get("n_boot")
            write_tex("t2_kv_bootstrap", ["Difference", "Exact match [95% CI]", "NLL [95% CI]"], rows,
                      f"Paired bootstrap over prompts ({n_boot} resamples) for the principal method differences.", "lrr")

        # end-to-end cost per method
        rows = []
        for m in order:
            r = d.loc[m]
            rows.append([KV_NAMES[m], fmt(r.context_prefill_s, 3), fmt(r.scoring_s, 3), fmt(r.compress_s, 3),
                         fmt(r.decode_s, 3), f"{r.peak_allocated_bytes / 2**30:.2f}"])
        write_tex("t2_kv_e2e_cost", ["Method", "Prefill s", "Scoring s", "Compress s", "Decode s", "Peak alloc. GiB"], rows,
                  "Mean per-prompt time and peak allocated GPU memory. Compression happens after the full prefill, so "
                  "prefill time is identical for all methods.")

    # ---- Part C: accuracy breakdown by length, evidence position and distractors
    parts = [("kv_by_target_tokens.csv", "target_tokens", "context length"), ("kv_by_position.csv", "position", "evidence position"),
             ("kv_by_distractors.csv", "distractors", "distractor records")]
    have = [(f, c, t) for f, c, t in parts if repo_path("results/task2", f).exists()]
    if have:
        meths = ["fp16", "sink_recent", "question_aware", "int4_tokenwise", "int4_ck_tv", "hybrid"]
        fig, axes = grid(1, len(have), w=1.9, sharey=True)
        for ax, (f, col, title) in zip(axes[0], have):
            d = pd.read_csv(repo_path("results/task2", f))
            levels = list(dict.fromkeys(d[col]))
            if col == "position":
                levels = [x for x in ("start", "middle", "end") if x in levels]
            w = 0.8 / len(meths)
            for i, m in enumerate(meths):
                x = d[d.method == m].set_index(col).reindex(levels)
                ax.bar(np.arange(len(levels)) + (i - (len(meths) - 1) / 2) * w, x.correct, width=w, color=CAT[i], label=KV_NAMES[m])
            ax.set_xticks(range(len(levels))); ax.set_xticklabels([str(v) for v in levels]); ax.set_title(title)
            ax.set_ylim(0, 1.05)
        axes[0, 0].set_ylabel("exact-match retrieval")
        legend_right(axes[0, -1])
        save(fig, "t2_kv_accuracy_breakdown")

    # ---- Part C: packed-cache systems benchmark
    kb = repo_path("results/task2/kv/bench.jsonl")
    if kb.exists():
        rows = []
        prev = None
        for r in sorted(read_jsonl(kb), key=lambda r: (r["B"], r["L"], ["fp16", "int4_tokenwise", "int4_ck_tv", "int2_ck_tv"].index(r["layout"])
                                                      if r["layout"] in ("fp16", "int4_tokenwise", "int4_ck_tv", "int2_ck_tv") else 9)):
            if prev is not None and (r["B"], r["L"]) != prev:
                rows.append(None)
            prev = (r["B"], r["L"])
            fp = r["layout"] == "fp16"
            alloc = r.get("gpu_allocated_bytes") if fp else r.get("gpu_allocated_packed_bytes")
            step = r["decode_step_ms"]["mean"] if fp else r["unpack_plus_decode_step_ms"]["mean"]
            rows.append([r["B"], r["L"], KV_NAMES.get(r["layout"], r["layout"]), f"{r['serialized_bytes'] / 2**20:.1f}",
                         f"{alloc / 2**20:.1f}", "--" if fp else fmt(r["pack_ms"]["mean"], 2),
                         "--" if fp else fmt(r["unpack_dequant_ms"]["mean"], 2), fmt(step, 2)])
        write_tex("t2_kv_systems", ["B", "L", "Layout", "Serialized MiB", "GPU alloc. MiB", "Pack ms", "Unpack ms",
                                    "Decode step ms"], rows,
                  "Packed-cache benchmark (10 warmed-up, synchronised repetitions). Quantized caches are dequantized "
                  "to FP16 before SDPA, so the decode step includes unpacking and a temporary FP16 copy of the cache.",
                  "rrlrrrrr")


# ----------------------------------------------------------------------------- Task 3
DRAFT_COL = {"off s6304": CAT[0], "off s6305": CAT[1], "on s6304": CAT[2], "on s6305": CAT[3], "original": "0.45"}


def draft_name(x):
    return x.replace("policy_s", " s")


def binned_kl(u, nb=10):
    """Token-weighted mean KL/token over nb equal-count bins of consecutive updates (x = cumulative
    teacher-scored tokens at the end of each bin, in thousands). Smooths the per-update noise for plotting."""
    idx = np.array_split(np.arange(len(u)), nb)
    xs, ys = [], []
    for b in idx:
        if not len(b):
            continue
        tok = np.array([u[i]["tokens"] for i in b], float)
        kl = np.array([u[i]["loss_kl_per_token"] for i in b], float)
        xs.append(u[b[-1]]["teacher_scored_tokens_cum"] / 1e3)
        ys.append(float((kl * tok).sum() / tok.sum()))
    return xs, ys


def task3_loss():
    """Paired distillation loss curves: per training seed, off- vs on-policy forward KL / teacher-scored token
    against cumulative teacher-scored tokens, token-weighted means over 10 consecutive-update bins (~16 updates each).
    Each method's loss is measured on its own prefixes (teacher pool vs current-student rollouts), so the
    curves show training progress, not a matched comparison of the two drafts (see the prefix-bank metrics)."""
    runs = {}
    for p in sorted(glob.glob(str(repo_path("results/task3/distill/*/updates.jsonl")))):
        runs[os.path.basename(os.path.dirname(p))] = read_jsonl(p)
    seeds = sorted({k.split("_s")[-1] for k in runs})
    if not seeds:
        return
    fig, axes = grid(1, len(seeds), w=2.3, h=1.6, sharey=True)
    for ax, sd in zip(axes[0], seeds):
        for m in ("offpolicy", "onpolicy"):
            u = runs.get(f"{m}_s{sd}")
            if not u:
                continue
            x, y = binned_kl(u)
            col = CAT[0] if m == "offpolicy" else CAT[2]     # same colour per method in both seed panels
            ax.plot(x, y, color=col, marker="o", ms=3, lw=1.1, label=f"{m.replace('policy', '-policy')}")
        ax.set_title(f"seed {sd}")
        ax.set_xlabel("teacher-scored tokens (k)")
    axes[0][0].set_ylim(0, max(l.get_ydata().max() for a in axes[0] for l in a.get_lines()) * 1.08)  # after all panels (shared y)
    axes[0][0].set_ylabel("fwd KL / token")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(l))
    save(fig, "t3_distill_loss")


def task3():
    task3_loss()
    fig, axes = grid(1, 3)
    axes = axes[0]
    used = [False] * 3
    ds = sorted(glob.glob(str(repo_path("results/task3/distill/*/updates.jsonl"))))
    if ds:
        for i, p in enumerate(ds):
            u = read_jsonl(p)
            x, kl = binned_kl(u)          # token-weighted means over 10 bins of consecutive updates
            nm = draft_name(os.path.basename(os.path.dirname(p)))
            axes[0].plot(x, kl, color=DRAFT_COL.get(nm, CAT[i]), marker="o", ms=2.5, lw=1.0, label=nm)
        axes[0].set_xlabel("teacher-scored tokens (k)"); axes[0].set_title("fwd KL / token")
        used[0] = True
    p = repo_path("results/task3/prefix_by_position.csv")
    if p.exists():
        d = pd.read_csv(p)
        d = d[d.bank == "teacher"]
        for i, (dr, g) in enumerate(d.groupby("draft", sort=False)):
            nm = draft_name(dr)
            axes[1].plot(g.pos_bin, g.exp_accept, marker="o", color=DRAFT_COL.get(nm, CAT[i]), label=nm)
        axes[1].set_xlabel("response position"); axes[1].set_title("expected accept. 1 − TV")
        axes[1].tick_params(axis="x", labelsize=5.5)
        used[1] = True
    cm = read_json("results/task3/spec_costmodel_vs_measured.json")
    if cm:
        k = [x for x in cm if cm[x]["S_hat"] is not None]
        sh, sm = [cm[x]["S_hat"] for x in k], [cm[x]["S_measured"] for x in k]
        for i, g in enumerate((2, 4)):
            idx = [j for j, x in enumerate(k) if x.endswith(f"gamma{g}")]
            axes[2].scatter([sh[j] for j in idx], [sm[j] for j in idx], color=CAT[i], label=f"γ={g}", s=14)
        lim = [0, max(sh + sm) * 1.1]
        axes[2].plot(lim, lim, color="0.6", lw=0.8, ls="--", label="y = x")
        axes[2].set_xlabel("predicted speedup Ŝ"); axes[2].set_title("measured speedup")
        axes[2].legend(fontsize=5.5, loc="lower right")
        used[2] = True
    if any(used):
        src = axes[1] if used[1] else axes[0]
        h, l = src.get_legend_handles_labels()
        if h:   # one shared draft legend under the row (same colour per draft in both panels)
            fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.36, 0.0), ncol=len(l), fontsize=6)
        for ax, u in zip(axes, used):
            if not u:
                ax.axis("off")
        save(fig, "t3_distill_accept_speedup")
    else:
        plt.close(fig)
    t = repo_path("results/task3/spec_main_table.csv")
    if t.exists():
        d = pd.read_csv(t)
        parts = ["time_prefill_s", "time_draft_s", "time_verify_s", "time_accept_s", "time_rollback_s", "time_host_other_s"]
        lab = [f"{r.draft.replace('policy_s', ' s')}, γ={r.gamma}" for r in d.itertuples()]
        fig, ax = plt.subplots(figsize=(max(3.6, 0.42 * len(d)), 1.7))
        bottom = np.zeros(len(d))
        for i, c in enumerate(parts):
            ax.bar(range(len(d)), d[c], bottom=bottom, color=CAT[i], label=c.replace("time_", "").replace("_s", ""),
                   edgecolor="white", linewidth=0.5, width=0.75)
            bottom += d[c].values
        ax.scatter(range(len(d)), d.time_total_s_target, color="0.2", marker="_", s=120, label="target-only total")
        ax.set_xticks(range(len(d))); ax.set_xticklabels(lab, fontsize=5, rotation=40, ha="right")
        ax.set_title("seconds per request (64-token cap)")
        legend_right(ax)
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
