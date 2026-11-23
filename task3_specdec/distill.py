"""Task 3 steps 3-4: off-policy and on-policy forward-KL distillation of LoRA adapters on the 0.5B student.

python -m task3_specdec.distill --config configs/task3_specdec.yaml --prepare-pool
python -m task3_specdec.distill --config configs/task3_specdec.yaml --method offpolicy --seed 6304
python -m task3_specdec.distill --config configs/task3_specdec.yaml --method onpolicy  --seed 6305

Objective (both methods): L = (1/|H|) sum_h KL(p_T(.|h) || q_phi(.|h)) over the FULL common vocabulary,
summed over supervised response prefixes h and divided by the number of teacher-scored tokens in the
optimizer update. Exactly 256 teacher-scored response tokens per update (a presentation that straddles an
update boundary is split: its first part is back-propagated into update u, its remainder into u+1;
the final update holds the 40,000 mod 256 = 64 leftover tokens). Quotas: 30,000 math + 10,000 short tokens;
a response that would exceed its category quota is scored only up to the quota (recorded as truncation).

off-policy: prefixes come from a frozen teacher-response pool prepared once (--prepare-pool) from the
            800 training prompts (math 1 sample, short 4 samples per prompt), cycled deterministically.
on-policy:  prefixes are fresh samples from the CURRENT student (adapters active, no gradient through
            generation) with the same schedule, caps (192 / 32), temperature 1 and top-p 1.
Both: frozen FP16 backbones, LoRA r=8 alpha=16 dropout 0 on q/k/v/o (FP32 adapters + AdamW states),
FP16 autocast, dynamic GradScaler (unscale -> clip 1.0 -> step; overflowed updates detected and logged).

Outputs: outputs/task3/adapters/<method>_s<seed>/ (PEFT adapter), results/task3/distill/<method>_s<seed>/
  updates.jsonl, presentations.jsonl (source id, rollout seed, response ids, termination, scored tokens),
  summary.json (costs split into teacher generation, student rollout, teacher scoring, student fwd/bwd).
"""
import argparse
import time

import torch
import torch.nn.functional as F

from common.io import ensure_dir, load_yaml, read_json, read_jsonl, repo_path, write_json, write_jsonl
from common.runtime import env_record, free_cuda, get_device, load_model, load_tokenizer, peak_mem, reset_peak, set_seed, sync
from task3_specdec.data import MATH, SHORT, Schedule, chat_ids, eos_ids, train_prompts
from task3_specdec.sampler import SpecSampler

POOL = "outputs/task3/teacher_pool.jsonl"


@torch.no_grad()
def sample_response(model, prompt_ids, cap, seed, eos, dev, temperature=1.0, top_p=1.0):
    """Ancestral sampling with our own seeded sampler (target-only path of SpecSampler): HF generate()
    in transformers 4.57.1 has no per-call `generator`, so it would not be reproducible per rollout."""
    g = torch.Generator(device=dev).manual_seed(seed)
    resp, st, _ = SpecSampler(model, None, eos, temperature, top_p, sync_timing=False).generate(prompt_ids, 0, cap, g)
    return resp, ("eos" if st["stop"] == "eos" else "cap")


def prepare_pool(cfg, dev):
    dc = cfg["distill"]
    if repo_path(POOL).exists():
        print("[distill] teacher pool exists")
        return
    tok = load_tokenizer(cfg["target_id"])
    teacher = load_model(cfg["target_id"], dev)
    eos = eos_ids(tok, cfg)
    prompts = train_prompts(cfg)
    rows, idx = [], 0
    reset_peak(); sync(); t0 = time.perf_counter()
    for c in (MATH, SHORT):
        for pr in prompts[c]:
            ids = chat_ids(tok, pr["text"])
            for s in range(dc["pool_samples"][c]):
                seed = dc["pool_seed"] + 1009 * idx + s
                resp, why = sample_response(teacher, ids, dc["caps"][c], seed, eos, dev, dc["temperature"], dc["top_p"])
                rows.append({"source_id": pr["id"], "domain": c, "sample": s, "rollout_seed": seed, "response_ids": resp,
                             "termination": why, "n_tokens": len(resp)})
            idx += 1
    sync()
    write_jsonl(POOL, rows)
    write_json("results/task3/teacher_pool_summary.json", {
        "n_responses": len(rows), "generation_seconds": time.perf_counter() - t0, **peak_mem(),
        "tokens": {c: sum(r["n_tokens"] for r in rows if r["domain"] == c) for c in (MATH, SHORT)},
        "eos_fraction": {c: sum(r["termination"] == "eos" for r in rows if r["domain"] == c) /
                         max(1, sum(r["domain"] == c for r in rows)) for c in (MATH, SHORT)}})
    del teacher
    free_cuda()


def lora_student(cfg, dev, seed):
    from peft import LoraConfig, get_peft_model
    lc = cfg["distill"]["lora"]
    base = load_model(cfg["draft_id"], dev)
    for p in base.parameters():
        p.requires_grad_(False)
    torch.manual_seed(seed)                       # LoRA init (A: kaiming-uniform, B: zeros) from the run seed
    model = get_peft_model(base, LoraConfig(r=lc["r"], lora_alpha=lc["alpha"], lora_dropout=lc["dropout"],
                                            target_modules=lc["targets"], bias="none", task_type="CAUSAL_LM"))
    for n, p in model.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
            p.requires_grad_(True)
    return model


def train(cfg, method, seed, dev, fresh=False):
    dc = cfg["distill"]
    name = f"{method}_s{seed}"
    rdir, adir = repo_path(f"results/task3/distill/{name}"), repo_path(f"outputs/task3/adapters/{name}")
    if not fresh and read_json(rdir / "summary.json"):
        print(f"[skip] distill {name} (done)")
        return
    ensure_dir(rdir)
    set_seed(seed)
    tok = load_tokenizer(cfg["target_id"])
    eos = eos_ids(tok, cfg)
    teacher = load_model(cfg["target_id"], dev)
    for p in teacher.parameters():
        p.requires_grad_(False)
    student = lora_student(cfg, dev, seed)
    trainable = [p for p in student.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    opt = torch.optim.AdamW(trainable, lr=dc["lr"], weight_decay=dc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    prompts = train_prompts(cfg)
    sched = Schedule(prompts, seed, dc["quota"])
    pool = {}
    if method == "offpolicy":
        for r in read_jsonl(POOL):
            pool.setdefault(r["source_id"], []).append(r)
    total = sum(dc["quota"].values())
    TPU = dc["tokens_per_update"]
    denom = lambda u: min(TPU, total - TPU * u)
    cost = {"teacher_scoring_s": 0.0, "student_rollout_s": 0.0, "student_fwd_bwd_s": 0.0, "optimizer_s": 0.0}
    updates, pres_log = [], []
    done_tok, u, acc_loss, acc_tok = 0, 0, 0.0, 0
    reset_peak()
    t_start = time.perf_counter()
    student.train()
    while not sched.finished():
        c, k, pr, cycle = sched.next()
        pids = chat_ids(tok, pr["text"])
        if method == "offpolicy":
            entries = pool[pr["id"]]
            e = entries[cycle % len(entries)]
            resp, why, rseed = e["response_ids"], e["termination"], e["rollout_seed"]
        else:
            rseed = seed * 1_000_003 + len(pres_log)
            student.eval()
            sync(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                resp, why = sample_response(student, pids, dc["caps"][c], rseed, eos, dev, dc["temperature"], dc["top_p"])
            sync(); cost["student_rollout_s"] += time.perf_counter() - t0
            student.train()
        n_sc = min(len(resp), sched.remaining(c))
        if n_sc <= 0:
            continue
        seq = torch.tensor([pids + resp[:n_sc]], device=dev)
        P = len(pids)
        sync(); t0 = time.perf_counter()
        with torch.no_grad():
            t_logp = F.log_softmax(teacher(input_ids=seq).logits[0, P - 1:P - 1 + n_sc].float(), -1)
        sync(); cost["teacher_scoring_s"] += time.perf_counter() - t0
        pres_log.append({"index": len(pres_log), "category": c, "presentation_in_category": k, "cycle": cycle,
                         "source_id": pr["id"], "rollout_seed": rseed, "response_ids": resp, "termination": why,
                         "scored_tokens": n_sc, "truncated_by_quota": n_sc < len(resp), "update_start": u})
        # split the scored positions at update boundaries
        start = 0
        while start < n_sc:
            room = TPU * (u + 1) - done_tok          # tokens left in the current update (always > 0)
            end = min(n_sc, start + room)
            sync(); t0 = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = student(input_ids=seq).logits[0, P - 1 + start:P - 1 + end]
            s_logp = F.log_softmax(logits.float(), -1)
            tl = t_logp[start:end]
            kl_sum = (tl.exp() * (tl - s_logp)).sum()
            scaler.scale(kl_sum / denom(u)).backward()
            sync(); cost["student_fwd_bwd_s"] += time.perf_counter() - t0
            acc_loss += kl_sum.item()
            acc_tok += end - start
            done_tok += end - start
            sched.done[c] += end - start
            start = end
            if done_tok == TPU * (u + 1) or done_tok == total:
                sync(); t0 = time.perf_counter()
                scaler.unscale_(opt)
                gn = torch.nn.utils.clip_grad_norm_(trainable, dc["clip"])
                s_before = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sync(); cost["optimizer_s"] += time.perf_counter() - t0
                skipped = scaler.get_scale() < s_before
                updates.append({"update": u + 1, "tokens": acc_tok, "loss_kl_per_token": acc_loss / acc_tok,
                                "lr": dc["lr"], "grad_norm": float(gn), "scale": s_before, "skipped_overflow": bool(skipped),
                                "teacher_scored_tokens_cum": done_tok, "math_tokens_cum": sched.done[MATH],
                                "short_tokens_cum": sched.done[SHORT], "elapsed_s": time.perf_counter() - t_start})
                if (u + 1) % 20 == 0:
                    print(f"[distill] {name} update {u + 1} KL/token {acc_loss / acc_tok:.4f} tokens {done_tok}", flush=True)
                u += 1
                acc_loss, acc_tok = 0.0, 0
    wall = time.perf_counter() - t_start
    mem = peak_mem()
    ensure_dir(adir)
    student.save_pretrained(str(adir))
    write_jsonl(rdir / "updates.jsonl", updates)
    write_jsonl(rdir / "presentations.jsonl", pres_log)
    pool_s = read_json("results/task3/teacher_pool_summary.json") if method == "offpolicy" else None
    write_json(rdir / "summary.json", {
        "method": method, "seed": seed, "optimizer_updates": len(updates), "skipped_updates": sum(x["skipped_overflow"] for x in updates),
        "teacher_scored_tokens": done_tok, "tokens_by_category": dict(sched.done), "presentations": len(pres_log),
        "truncated_presentations": sum(p["truncated_by_quota"] for p in pres_log),
        "rollout_tokens_generated": sum(len(p["response_ids"]) for p in pres_log) if method == "onpolicy" else 0,
        "mean_response_len": {cc: sum(len(p["response_ids"]) for p in pres_log if p["category"] == cc) /
                              max(1, sum(p["category"] == cc for p in pres_log)) for cc in (MATH, SHORT)},
        "trainable_params": n_train, "student_params_total": sum(p.numel() for p in student.parameters()),
        "teacher_params": sum(p.numel() for p in teacher.parameters()),
        "wall_seconds": wall, "costs_s": cost,
        "offline_teacher_pool_generation_s": pool_s["generation_seconds"] if pool_s else 0.0,
        "offline_teacher_pool_note": "pool prepared once and shared by both off-policy seeds" if pool_s else None,
        **mem, "env": env_record()})
    del teacher, student
    free_cuda()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    p.add_argument("--prepare-pool", action="store_true")
    p.add_argument("--method", nargs="*", default=[])
    p.add_argument("--seed", type=int, nargs="*", default=None)
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dev = get_device(cfg)
    from task3_specdec.data import check_disjoint
    check_disjoint(cfg)
    if a.prepare_pool:
        prepare_pool(cfg, dev)
    for m in a.method:
        for s in a.seed or cfg["distill"]["seeds"]:
            train(cfg, m, s, dev, a.fresh)


if __name__ == "__main__":
    main()
