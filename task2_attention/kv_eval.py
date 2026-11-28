"""Part C (C1-C5 quality): full-precision reference validation and the five matched-budget cache methods.

python -m task2_attention.kv_eval --config configs/task2_attention.yaml [--limit N]

For every one of the 180 frozen prompts (Qwen2.5-1.5B-Instruct, FP16, SDPA, greedy):
  1. Tokenise the chat-templated prompt; the pre-question CONTEXT is every token before the
     "QUESTION_BEGIN" marker, the SUFFIX is the marker, question and assistant header (identical for all
     methods). Evidence character span -> token positions (evaluation only, never given to a policy).
  2. Prefill the context once -> FP16 context cache (length L). Budget = actual serialized bytes of the
     uniform INT4 channel-wise-K / token-wise-V context cache (formula M_4(L), asserted against packing).
  3. Reference: suffix pass on the full cache (hooks capture q_proj outputs for question-aware scoring,
     validated against SDPA's own attention output on one layer).
  4. For fp16, sink_recent, question_aware, int4_tokenwise, int4_ck_tv, hybrid: compress a clone of the
     context cache, run the suffix, teacher-force the gold code (reference-answer NLL, logit KL from FP16)
     and greedy-generate up to max_new_tokens (answer = first 5-digit run).
C1 checks per prompt: split-prefill vs single full forward logits; 100%-retention cache rebuilt through the
editing path reproduces the FP16 generation and logits; all logits finite; first prompts also vs
model.generate().
Outputs: results/task2/kv/per_prompt.jsonl (one row per prompt x method), validation.jsonl, qualitative.jsonl.
"""
import argparse
import re
import time

import torch
import torch.nn.functional as F

from common.io import course_file, load_yaml, read_jsonl, repo_path, write_json, write_jsonl
from common.runtime import env_record, free_cuda, get_device, load_model, load_tokenizer, model_provenance, peak_mem, reset_peak, set_seed, sync
from task2_attention import kv_cache as K


def prepare(tok, case, marker):
    msgs = [{"role": "user", "content": case["user_text"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = enc["input_ids"]
    assert ids == tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True), "chat-template tokenisation mismatch"
    u0 = text.find(case["user_text"])
    qchar = u0 + case["user_text"].index(marker)
    offs = enc["offset_mapping"]
    L = next(i for i, (a, b) in enumerate(offs) if a >= qchar)
    assert offs[L - 1][1] <= qchar, "a token straddles the question marker"
    es, ee = u0 + case["evidence_char_start"], u0 + case["evidence_char_end"]
    evid = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    assert evid and max(evid) < L
    return ids, L, evid


def rel_err(x_hat, x):
    """Relative Frobenius reconstruction error ||x_hat - x|| / ||x|| (FP32)."""
    x = x.float()
    return ((x_hat.float() - x).norm() / x.norm().clamp(min=1e-12)).item()


def key_outliers(ctx_cache):
    """Per layer: max over channels of mean |K| divided by the median channel (explains per-token K failure)."""
    out = []
    for k, _ in K.cache_tensors(ctx_cache):
        ch = k.float().abs().mean(dim=(0, 2)).flatten()          # (H_kv * d_h,)
        out.append((ch.max() / ch.median().clamp(min=1e-12)).item())
    return out


def kl(p_logits, q_logits):
    """KL(p || q) per row from logits (FP32)."""
    lp, lq = F.log_softmax(p_logits.float(), -1), F.log_softmax(q_logits.float(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


class Requant:
    """Quantize every newly completed 64-token FP16 tail block (INT4 layouts only)."""

    def __init__(self, tail_start, bits, k_layout):
        self.start, self.bits, self.k_layout = tail_start, bits, k_layout
        self.quant_bytes = 0          # serialized bytes of blocks quantized after the context compression

    def __call__(self, cache):
        while K.phys_len(cache) - self.start >= K.G:
            a, b = self.start, self.start + K.G
            for layer in cache.layers:
                kh, vh, nb = K.quantize_block(layer.keys[:, :, a:b], layer.values[:, :, a:b], self.bits, self.k_layout)
                layer.keys[:, :, a:b] = kh
                layer.values[:, :, a:b] = vh
                self.quant_bytes += nb
            self.start = b


@torch.no_grad()
def compress(method, ctx_cache, L, scores, cfg, C, n_layers, budget):
    kc = cfg["kv"]
    info = {"method": method}
    requant = None
    if method == "fp16":
        cache = K.clone_cache(ctx_cache)
        info.update(context_bytes=K.bytes_fp16(C, L), n_fp16_positions=L, keep_sets=None)
    elif method == "sink_recent":
        idx_b = 8 * n_layers
        n = K.eviction_keep(C, n_layers, L, budget, idx_b)
        keep = torch.tensor(K.sink_recent_set(L, n, kc["sink"]), device=scores.device)
        cache = K.gather_cache(ctx_cache, [keep] * n_layers)
        info.update(context_bytes=K.bytes_fp16(C, n) + idx_b, index_bytes=idx_b, n_fp16_positions=n,
                    keep_sets=[keep] * n_layers)
    elif method == "question_aware":
        idx_b = K.bitmask_bytes(n_layers, L)
        n = K.eviction_keep(C, n_layers, L, budget, idx_b)
        keeps = [K.ranked_set(scores[l], n, kc["sink"], kc["recent"]) for l in range(n_layers)]
        cache = K.gather_cache(ctx_cache, keeps)
        info.update(context_bytes=K.bytes_fp16(C, n) + idx_b, index_bytes=idx_b, n_fp16_positions=n, keep_sets=keeps)
    elif method in ("int4_tokenwise", "int4_ck_tv"):
        lay = "token" if method == "int4_tokenwise" else "channel"
        Lq = (L // K.G) * K.G
        kv, nbytes, rk, rv = [], 0, [], []
        for k, v in K.cache_tensors(ctx_cache):
            if Lq:
                kh, vh, nb = K.quantize_block(k[:, :, :Lq], v[:, :, :Lq], kc["ref_bits"], lay)
                rk.append(rel_err(kh, k[:, :, :Lq]))
                rv.append(rel_err(vh, v[:, :, :Lq]))
                k, v = torch.cat([kh, k[:, :, Lq:]], 2), torch.cat([vh, v[:, :, Lq:]], 2)
                nbytes += nb
            kv.append((k.clone(), v.clone()))
        info.update(recon_rel_err_K=sum(rk) / max(1, len(rk)), recon_rel_err_V=sum(rv) / max(1, len(rv)),
                    recon_rel_err_K_by_layer=rk, recon_rel_err_V_by_layer=rv)
        nbytes += K.bytes_fp16(C, L - Lq)
        assert nbytes == K.bytes_quant(C, L, kc["ref_bits"]), (nbytes, K.bytes_quant(C, L, kc["ref_bits"]))
        cache = K.make_cache(kv)
        requant = Requant(Lq, kc["ref_bits"], lay)
        info.update(context_bytes=nbytes, n_fp16_positions=L - Lq, keep_sets=None, k_layout=lay)
    elif method == "hybrid":
        n_f, est = K.hybrid_fp16_count(C, n_layers, L, budget, kc["hybrid_bits"], kc["sink"] + kc["recent"])
        keeps = [K.ranked_set(scores[l], n_f, kc["sink"], kc["recent"]) for l in range(n_layers)]
        kv, nbytes, rk, rv = [], 0, [], []
        for (k, v), keep in zip(K.cache_tensors(ctx_cache), keeps):
            low = torch.ones(L, dtype=torch.bool, device=k.device)
            low[keep] = False
            li = low.nonzero().squeeze(1)
            k, v = k.clone(), v.clone()
            if li.numel():
                assert li.numel() % K.G == 0
                kh, vh, nb = K.quantize_block(k[:, :, li], v[:, :, li], kc["hybrid_bits"], "channel")
                rk.append(rel_err(kh, k[:, :, li]))
                rv.append(rel_err(vh, v[:, :, li]))
                k[:, :, li], v[:, :, li] = kh, vh
                nbytes += nb
            kv.append((k, v))
        nbytes += K.bytes_fp16(C, n_f) + K.bitmask_bytes(n_layers, L)
        assert nbytes == est and nbytes <= budget
        cache = K.make_cache(kv)
        info.update(recon_rel_err_K=sum(rk) / max(1, len(rk)), recon_rel_err_V=sum(rv) / max(1, len(rv)),
                    recon_note="INT2 low-precision positions only")
        info.update(context_bytes=nbytes, n_fp16_positions=n_f, n_int2_positions=L - n_f,
                    index_bytes=K.bitmask_bytes(n_layers, L), keep_sets=keeps)
    else:
        raise ValueError(method)
    info["fraction_of_fp16_bytes"] = info["context_bytes"] / K.bytes_fp16(C, L)
    assert method == "fp16" or info["context_bytes"] <= budget
    return cache, info, requant


@torch.no_grad()
def run_after_context(model, cache, abs_L, suffix, gold, eos, max_new, requant, dev):
    """Suffix pass, teacher-forced gold answer (on a clone), greedy generation. Returns dict + logits."""
    t = {}
    sync(); t0 = time.perf_counter()
    o = K.forward_append(model, cache, suffix, abs_L)
    if requant:
        requant(cache)
    sync(); t["suffix_s"] = time.perf_counter() - t0
    last = o.logits[0, -1].float()
    tf_cache = K.clone_cache(cache)
    g = torch.tensor([gold], device=dev)
    o2 = K.forward_append(model, tf_cache, g, abs_L + suffix.shape[1])
    tf_logits = torch.cat([last[None], o2.logits[0, :-1].float()], 0)            # predict each gold token
    nll = F.cross_entropy(tf_logits, g[0], reduction="sum").item()
    del tf_cache
    out, nxt, pos = [], int(last.argmax()), abs_L + suffix.shape[1]
    finite = bool(torch.isfinite(last).all() and torch.isfinite(tf_logits).all())
    sync(); t0 = time.perf_counter()
    for _ in range(max_new):
        out.append(nxt)
        if nxt in eos:
            break
        o = K.forward_append(model, cache, torch.tensor([[nxt]], device=dev), pos)
        pos += 1
        if requant:
            requant(cache)
        lg = o.logits[0, -1]
        finite &= bool(torch.isfinite(lg).all())
        nxt = int(lg.argmax())
    sync(); t["decode_s"] = time.perf_counter() - t0
    return {"gen_ids": out, "nll_ref_answer": nll, "finite": finite, **t}, last, tf_logits


@torch.no_grad()      # without this the prefill builds an autograd graph that the cache keeps alive
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task2_attention.yaml")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--fresh", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    kc = cfg["kv"]
    set_seed(cfg["seed"])
    dev = get_device(cfg)
    tok = load_tokenizer(kc["model_id"])
    model = load_model(kc["model_id"], dev)
    C, nl = K.channels(model), model.config.num_hidden_layers
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    cases = read_jsonl(course_file(cfg, kc["cases"]))[: a.limit]
    out_p = repo_path("results/task2/kv/per_prompt.jsonl")
    done = set()
    if out_p.exists() and not a.fresh:
        done = {r["id"] for r in read_jsonl(out_p) if r["method"] == "hybrid"}
    elif out_p.exists():
        out_p.unlink()
        for f in ("validation.jsonl", "qualitative.jsonl"):
            if repo_path(f"results/task2/kv/{f}").exists():
                repo_path(f"results/task2/kv/{f}").unlink()
    write_json("results/task2/kv/run_meta.json", {"env": env_record(), "model": model_provenance(model, tok),
                                                   "channels_C": C, "n_layers": nl, "config": kc})
    rx = re.compile(kc["answer_regex"])
    for ci, case in enumerate(cases):
        if case["id"] in done:
            continue
        ids, L, evid = prepare(tok, case, kc["question_marker"])
        ctx = torch.tensor([ids[:L]], device=dev)
        suffix = torch.tensor([ids[L:]], device=dev)
        gold = tok(case["code"], add_special_tokens=False)["input_ids"]
        budget = K.bytes_quant(C, L, kc["ref_bits"])
        base = {"id": case["id"], "context_tokens": L, "suffix_tokens": len(ids) - L, "total_prompt_tokens": len(ids),
                "target_tokens": case["target_tokens"], "position": case["position"], "distractors": case["distractors"],
                "code": case["code"], "budget_bytes": budget, "fp16_context_bytes": K.bytes_fp16(C, L),
                "n_evidence_tokens": len(evid)}
        # ---- shared context prefill (gc first: tensors from the previous prompt can sit in reference
        # cycles and would otherwise inflate every peak-memory reading; only the last logit is kept)
        free_cuda()
        reset_peak(); sync(); t0 = time.perf_counter()
        ctx_cache = model(input_ids=ctx, use_cache=True, logits_to_keep=1).past_key_values
        sync(); prefill_s = time.perf_counter() - t0
        prefill_peak = peak_mem()
        base["key_channel_outlier_ratio_by_layer"] = key_outliers(ctx_cache)
        base["key_channel_outlier_ratio_mean"] = sum(base["key_channel_outlier_ratio_by_layer"]) / nl
        # ---- reference suffix pass + question-aware scoring (queries captured by hooks)
        ref = K.clone_cache(ctx_cache)
        cap = K.QueryCapture(model)
        o_ref = K.forward_append(model, ref, suffix, L)
        cap.remove()
        sync(); t0 = time.perf_counter()
        scores, val_err = K.question_scores(model, cap, K.cache_tensors(ref), L, L, validate_layer=nl // 2)
        sync(); scoring_s = time.perf_counter() - t0
        del cap, ref, o_ref
        rows, ref_last, ref_tf, ref_gen = [], None, None, None
        for m in kc["methods"]:
            free_cuda()
            reset_peak(); sync(); t0 = time.perf_counter()
            cache, info, rq = compress(m, ctx_cache, L, scores, cfg, C, nl, budget)
            sync(); comp_s = time.perf_counter() - t0
            r, last, tf = run_after_context(model, cache, L, suffix, gold, eos, kc["max_new_tokens"], rq, dev)
            text = tok.decode(r["gen_ids"], skip_special_tokens=True)
            mm = rx.search(text)
            keeps = info.pop("keep_sets")
            row = {**base, "method": m, **{k: v for k, v in info.items() if k != "method"}, **r,
                   "gen_text": text, "extracted": mm.group(0) if mm else None,
                   "correct": int(bool(mm) and mm.group(0) == case["code"]),
                   "compress_s": comp_s, "context_prefill_s": prefill_s, "context_prefill_peak": prefill_peak,
                   "scoring_s": scoring_s if m in ("question_aware", "hybrid") else 0.0, **peak_mem()}
            # shared decode-time component (identical suffix + generated tokens) reported separately
            new_tok = len(ids) - L + len(r["gen_ids"])
            if rq is not None:
                fp16_tail = K.phys_len(cache) - rq.start
                row["decode_component_bytes"] = rq.quant_bytes + K.bytes_fp16(C, fp16_tail) - K.bytes_fp16(C, L - (L // K.G) * K.G)
            else:
                row["decode_component_bytes"] = K.bytes_fp16(C, new_tok)
            row["total_live_cache_bytes"] = row["context_bytes"] + row["decode_component_bytes"]
            if keeps is not None:
                ev = torch.tensor(evid, device=dev)
                row["evidence_retained_frac"] = float(torch.stack([torch.isin(ev, k).float().mean() for k in keeps]).mean())
                row["evidence_retained_frac_by_layer"] = [float(torch.isin(ev, k).float().mean()) for k in keeps]
            if m == "fp16":
                ref_last, ref_tf, ref_gen = last, tf, r["gen_ids"]
                row["post_prefill_kl"] = 0.0
                row["tf_kl_mean"] = 0.0
            else:
                row["post_prefill_kl"] = kl(ref_last[None], last[None]).item()
                row["tf_kl_mean"] = kl(ref_tf, tf).mean().item()
                row["same_generation_as_fp16"] = int(r["gen_ids"] == ref_gen)
            rows.append(row)
            if case["id"] in kc["qualitative_ids"]:
                write_jsonl("results/task2/kv/qualitative.jsonl", [{
                    "id": case["id"], "method": m, "gen_text": text, "evidence_text": case["evidence_text"],
                    "evidence_token_positions": evid, "context_tokens": L,
                    "fp16_selection_by_layer": [k.tolist() for k in keeps] if keeps is not None else None}], append=True)
            del cache
        # ---- C1 validation
        v = {"id": case["id"], "q_recompute_max_abs_err_vs_sdpa": val_err}
        full_logits = model(input_ids=torch.tensor([ids], device=dev)).logits[0, -1].float()
        v["split_vs_full_last_logit_max_abs"] = (full_logits - ref_last).abs().max().item()
        v["split_vs_full_same_argmax"] = int(full_logits.argmax() == ref_last.argmax())
        allc = K.gather_cache(ctx_cache, [torch.arange(L, device=dev)] * nl)
        r100, last100, tf100 = run_after_context(model, allc, L, suffix, gold, eos, kc["max_new_tokens"], None, dev)
        v["retain100_same_generation"] = int(r100["gen_ids"] == ref_gen)
        v["retain100_max_abs_logit_diff"] = max((last100 - ref_last).abs().max().item(), (tf100 - ref_tf).abs().max().item())
        v["all_finite"] = int(all(r["finite"] for r in rows) and r100["finite"])
        if ci < 10:
            g = model.generate(torch.tensor([ids], device=dev), max_new_tokens=kc["max_new_tokens"], do_sample=False,
                               repetition_penalty=1.0, temperature=None, top_p=None, top_k=None,
                               pad_token_id=tok.eos_token_id)[0, len(ids):].tolist()
            v["hf_generate_same_as_split"] = int(g[:len(ref_gen)] == ref_gen[:len(g)])
        write_jsonl("results/task2/kv/validation.jsonl", [v], append=True)
        write_jsonl(out_p, rows, append=True)
        print(f"[kv] {ci + 1}/{len(cases)} {case['id']} L={L} " +
              " ".join(f"{r['method']}={r['correct']}" for r in rows), flush=True)
        del ctx_cache, allc


if __name__ == "__main__":
    main()
