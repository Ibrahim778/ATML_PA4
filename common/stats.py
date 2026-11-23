"""Paired bootstrap intervals used by all three tasks."""
import numpy as np


def paired_bootstrap_mean_diff(a, b, n_boot=2000, seed=6304, alpha=0.05):
    """CI for mean(a - b) by resampling paired items (rows) with replacement."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(d.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(d)),
            "n_boot": n_boot, "p_two_sided": float(min(1.0, 2 * min((boots <= 0).mean(), (boots >= 0).mean())))}


def paired_bootstrap_ppl_diff(nll_a, nll_b, ntok, n_boot=2000, seed=6304, alpha=0.05):
    """CI for PPL_a - PPL_b resampling whole evaluation windows.

    nll_a/nll_b: summed token NLL per window; ntok: scored tokens per window. Each resample pools the
    token NLL of the drawn windows before exponentiating (as the assignment prescribes).
    """
    A, B, N = (np.asarray(x, float) for x in (nll_a, nll_b, ntok))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(N), size=(n_boot, len(N)))
    pa = np.exp(A[idx].sum(1) / N[idx].sum(1))
    pb = np.exp(B[idx].sum(1) / N[idx].sum(1))
    d = pa - pb
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    point = float(np.exp(A.sum() / N.sum()) - np.exp(B.sum() / N.sum()))
    return {"diff": point, "ci_low": float(lo), "ci_high": float(hi), "n_windows": int(len(N)), "n_boot": n_boot}


def bootstrap_mean_ci(x, n_boot=2000, seed=6304, alpha=0.05):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(1)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(x.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(x))}


def paired_bootstrap_ratio(num_a, num_b, n_boot=2000, seed=6304, alpha=0.05):
    """CI for mean(a)/mean(b) with paired resampling (e.g. throughput ratios over prompts)."""
    a, b = np.asarray(num_a, float), np.asarray(num_b, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n_boot, len(a)))
    r = a[idx].mean(1) / b[idx].mean(1)
    lo, hi = np.quantile(r, [alpha / 2, 1 - alpha / 2])
    return {"ratio": float(a.mean() / b.mean()), "ci_low": float(lo), "ci_high": float(hi), "n": int(len(a))}
