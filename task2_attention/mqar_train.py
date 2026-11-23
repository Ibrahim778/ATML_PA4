"""Part B (B1-B3): train and evaluate MQAR models.

python -m task2_attention.mqar_train --config configs/task2_attention.yaml --run dense_mixed_K16 --seed 6304
python -m task2_attention.mqar_train --config configs/task2_attention.yaml --all          # every run x seed
python -m task2_attention.mqar_train --config configs/task2_attention.yaml --controls     # test-time masks

Data: the course generator (data/atml-pa4-datasets/scripts/mqar_generator.py). Its invariant checks run
on every generated example (make_example -> validate) and on the frozen test/dev files before training.
Training stream index = (seed - 6304) * seed_stride + update * batch + b, so the stream differs per seed,
is identical across attention methods for a given seed, and never touches the frozen dev/test records.
Loss = cross-entropy at the K marked query positions only (64 value classes), every other position masked.

Outputs per (run, seed) under results/task2/mqar/<run>_s<seed>/:
  curve.jsonl (train loss every 50 updates + dev accuracy at the checkpoint updates), summary.json,
  test_per_query.parquet (every final-test query: K, regime, distance, correct); checkpoints in outputs/.
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common.io import course_file, ensure_dir, load_yaml, read_json, read_jsonl, repo_path, write_json, write_jsonl
from common.runtime import env_record, get_device, peak_mem, reset_peak, set_seed, sync
from task2_attention.mqar_model import MQARModel, n_params, theoretical_costs

KS = (4, 8, 16)
REGIMES = ("near", "far", "mixed")


def generator(cfg):
    sys.path.insert(0, str(repo_path(cfg["paths"]["course_repo"], "scripts")))
    import mqar_generator
    return mqar_generator


def to_tensors(examples, n_classes=64, T=256):
    tok = torch.tensor([e["tokens"] for e in examples], dtype=torch.long)
    lab = torch.full((len(examples), T), -100, dtype=torch.long)
    for i, e in enumerate(examples):
        for q, a in zip(e["query_positions"], e["answer_ids"]):
            assert 128 <= a < 128 + n_classes
            lab[i, q] = a - 128
    return tok, lab


def train_stream(cfg, K, regime, seed):
    """Pre-generate (and cache) the full training stream for one (K, regime, seed)."""
    tc = cfg["mqar"]["train"]
    n = tc["updates"] * tc["batch"]
    path = repo_path(f"outputs/task2/mqar_cache/train_K{K}_{regime}_s{seed}.pt")
    if path.exists():
        return torch.load(path)
    gen = generator(cfg)
    base = (seed - 6304) * tc["seed_stride"]
    ex = [gen.make_example("train", K, regime, base + i) for i in range(n)]   # validate() runs inside
    tok, lab = to_tensors(ex, cfg["mqar"]["n_classes"], cfg["mqar"]["T"])
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save((tok, lab), path)
    return tok, lab


def frozen(cfg, split):
    """Frozen dev/test records grouped by (K, regime); invariants re-checked once."""
    gen = generator(cfg)
    rows = read_jsonl(course_file(cfg, f"mqar/mqar_{split}.jsonl.gz"))
    out = {}
    for r in rows:
        gen.validate(r)
        out.setdefault((r["K"], r["regime"]), []).append(r)
    return out


def lr_at(u, tc):
    if u < tc["warmup"]:
        return tc["lr"] * (u + 1) / tc["warmup"]
    frac = (u - tc["warmup"]) / max(1, tc["updates"] - tc["warmup"])
    return tc["lr"] * (1 - (1 - tc["final_lr_frac"]) * frac)


@torch.no_grad()
def evaluate(model, data, device, attn=None, bs=256, keep_rows=False):
    model.eval()
    acc, rows = {}, []
    for (K, regime), exs in sorted(data.items()):
        corr, n = 0, 0
        for i in range(0, len(exs), bs):
            chunk = exs[i:i + bs]
            tok, lab = to_tensors(chunk)
            pred = model(tok.to(device), attn=attn).argmax(-1).cpu()
            for b, e in enumerate(chunk):
                for q, a, d, s in zip(e["query_positions"], e["answer_ids"], e["distances"], e["source_positions"]):
                    c = int(pred[b, q].item() == a - 128)
                    corr += c
                    n += 1
                    if keep_rows:
                        rows.append((e["id"], K, regime, q, s, d, a, c))
        acc[f"K{K}_{regime}"] = corr / n
    model.train()
    if keep_rows:
        return acc, pd.DataFrame(rows, columns=["id", "K", "regime", "query_pos", "source_pos", "distance", "answer", "correct"])
    return acc


def bin_accuracy(df, bins):
    df = df.assign(bin=pd.cut(df.distance, bins, right=False).astype(str))
    return {f"K{K}": {b: float(g.correct.mean()) for b, g in d.groupby("bin")} for K, d in df.groupby("K")}


def train_one(cfg, run, seed, device, fresh=False):
    mc, tc = cfg["mqar"], cfg["mqar"]["train"]
    spec = mc["runs"][run]
    out = repo_path(f"results/task2/mqar/{run}_s{seed}")
    if not fresh and read_json(out / "summary.json"):
        print(f"[skip] {run} s{seed} (done)")
        return
    ensure_dir(out)
    set_seed(seed)
    model = MQARModel(mc, spec["attn"]).to(device)
    tok, lab = train_stream(cfg, spec["K"], spec["regime"], seed)
    dev = {k: v for k, v in frozen(cfg, "development").items() if k[0] == spec["K"]}
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tc["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=tc["lr"])
    curve, t_train, run_loss = [], 0.0, []
    reset_peak()
    model.train()
    for u in range(tc["updates"]):
        for g in opt.param_groups:
            g["lr"] = lr_at(u, tc)
        sl = slice(u * tc["batch"], (u + 1) * tc["batch"])
        x, y = tok[sl].to(device), lab[sl].to(device)
        sync(); t0 = time.perf_counter()
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["clip"])
        opt.step()
        sync(); t_train += time.perf_counter() - t0
        run_loss.append(loss.item())
        if (u + 1) % 50 == 0:
            curve.append({"update": u + 1, "train_loss": float(np.mean(run_loss)), "lr": lr_at(u, tc), "grad_norm": float(gn)})
            run_loss = []
        if (u + 1) in tc["eval_at"]:
            acc = evaluate(model, dev, device, bs=mc["eval_batch"])
            curve.append({"update": u + 1, "dev_acc": acc})
            torch.save(model.state_dict(), ensure_dir(f"outputs/task2/mqar/{run}_s{seed}") / f"ckpt_{u + 1}.pt")
            print(f"[mqar] {run} s{seed} u{u + 1} loss {curve[-2]['train_loss']:.3f} dev {acc}", flush=True)
    train_mem = peak_mem()
    test = frozen(cfg, "test")
    t0 = time.perf_counter()
    acc, df = evaluate(model, test, device, bs=mc["eval_batch"], keep_rows=True)
    t_eval = time.perf_counter() - t0
    df.to_parquet(out / "test_per_query.parquet", index=False)
    write_jsonl(out / "curve.jsonl", curve)
    write_json(out / "summary.json", {
        "run": run, "seed": seed, **spec, "n_params": n_params(model), "updates_done": tc["updates"],
        "test_acc": acc, "test_acc_by_distance_bin": bin_accuracy(df, mc["dist_bins"]),
        "chance_label_space": 1 / mc["n_classes"], "chance_1_over_K": {f"K{k}": 1 / k for k in KS},
        "train_seconds": t_train, "test_eval_seconds": t_eval, "train_peak": train_mem,
        "final_train_loss": curve[-2]["train_loss"] if len(curve) > 1 else None,
        "theoretical": theoretical_costs(mc), "env": env_record()})


def controls(cfg, device):
    """Test-time-only attention swaps on trained dense models (all seeds)."""
    mc = cfg["mqar"]
    test = frozen(cfg, "test")
    for c in mc["test_time_controls"]:
        for seed in mc["train"]["seeds"]:
            run = c["run"]
            ck = repo_path(f"outputs/task2/mqar/{run}_s{seed}/ckpt_{mc['train']['updates']}.pt")
            out = repo_path(f"results/task2/mqar/control_{run}_as_{c['attn']}_s{seed}")
            if not ck.exists() or read_json(out / "summary.json"):
                continue
            ensure_dir(out)
            model = MQARModel(mc, mc["runs"][run]["attn"]).to(device)
            model.load_state_dict(torch.load(ck, map_location=device))
            acc, df = evaluate(model, test, device, attn=c["attn"], bs=mc["eval_batch"], keep_rows=True)
            df.to_parquet(out / "test_per_query.parquet", index=False)
            write_json(out / "summary.json", {"trained_run": run, "seed": seed, "train_attn": mc["runs"][run]["attn"],
                                              "test_attn": c["attn"], "test_acc": acc,
                                              "test_acc_by_distance_bin": bin_accuracy(df, mc["dist_bins"])})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task2_attention.yaml")
    p.add_argument("--run", nargs="*", default=[])
    p.add_argument("--seed", type=int, nargs="*", default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--controls", action="store_true")
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    device = get_device(cfg)
    mc = cfg["mqar"]
    gen = generator(cfg)
    # course invariant check on the frozen held-out split (9,216 records) before any training
    test = frozen(cfg, "test")
    assert sum(len(v) for v in test.values()) == 9216 and all(len(v) == 1024 for v in test.values())
    write_json("results/task2/mqar/generator_check.json", {"frozen_test_records": 9216, "cells": 9, "validated": True,
                                                           "generator": str(gen.__file__)})
    runs = list(mc["runs"]) if a.all else a.run
    seeds = a.seed or mc["train"]["seeds"]
    for r in runs:
        for s in seeds:
            train_one(cfg, r, s, device, a.fresh)
    if a.controls or a.all:
        controls(cfg, device)


if __name__ == "__main__":
    main()
