"""Shared Task 1 quality evaluation: perplexity on the locked windows and zero-shot HellaSwag.

All conditions call these functions with the same windows / examples, so every model sees exactly
the same contexts and scored tokens.

Perplexity: each locked window is an independent sequence (no state carried across windows);
targets token_ids[a:b] for score_target_offsets = [a, b] (a = 1, so the first token is never scored)
are predicted from logits[a-1:b-1]. PPL = exp(sum NLL / N).

HellaSwag: lm-evaluation-harness `hellaswag` formatting (query = preprocess(activity_label + ": " +
ctx_a + " " + ctx_b.capitalize()), choices = preprocess(ending), target delimiter " "), context /
continuation split as in the harness' _encode_pair. acc = argmax summed log-likelihood; acc_norm =
argmax log-likelihood / len(choice string in characters) (harness acc_norm; NOT token count).
"""
import re

import numpy as np
import torch
import torch.nn.functional as F

from common.io import course_file, read_jsonl

HS_TASK_VERSION = "lm-eval-harness hellaswag v1 formatting (reimplemented), zero-shot, Rowan/hellaswag validation"


# ----------------------------------------------------------------------------- data
def load_windows(cfg, which):
    rows = read_jsonl(course_file(cfg, cfg["data"][which]))
    n = sum(r["scored_tokens"] for r in rows)
    assert n == 50000, f"{which}: {n} scored tokens (expected 50,000)"
    return rows


def load_sequences(cfg, which):
    return [r["token_ids"] for r in read_jsonl(course_file(cfg, cfg["data"][which]))]


def _hs_pre(text):
    text = text.strip().replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def hellaswag_docs(cfg, n=None):
    rows = read_jsonl(course_file(cfg, cfg["data"]["hellaswag"]))
    rows.sort(key=lambda r: r["order"])
    out = []
    for r in rows[:n]:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append({"order": r["order"], "source_row_index": r["source_row_index"], "ind": ex.get("ind"),
                    "query": _hs_pre(ex["activity_label"] + ": " + ctx),
                    "choices": [_hs_pre(e) for e in ex["endings"]], "gold": int(ex["label"])})
    return out


def _encode_pair(tok, context, continuation):
    n_sp = len(context) - len(context.rstrip())
    if n_sp > 0:
        continuation = context[-n_sp:] + continuation
        context = context[:-n_sp]
    whole = tok(context + continuation, add_special_tokens=False)["input_ids"]
    ctx = tok(context, add_special_tokens=False)["input_ids"]
    return ctx, whole[len(ctx):]


def hellaswag_requests(tok, docs):
    reqs = []
    for d in docs:
        for j, ch in enumerate(d["choices"]):
            c, cont = _encode_pair(tok, d["query"], " " + ch)
            reqs.append((d["order"], j, c, cont))
    return reqs


# ----------------------------------------------------------------------------- scoring
@torch.no_grad()
def perplexity(model, windows, batch=8, device="cuda"):
    """Returns pooled NLL/PPL plus per-window summed NLL and token counts (for window bootstrap)."""
    model.eval()
    per = []
    for i in range(0, len(windows), batch):
        chunk = windows[i:i + batch]
        L = max(len(w["token_ids"]) for w in chunk)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for b, w in enumerate(chunk):
            ids[b, :len(w["token_ids"])] = torch.tensor(w["token_ids"])
            att[b, :len(w["token_ids"])] = 1
        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
        for b, w in enumerate(chunk):
            a, e = w["score_target_offsets"]
            tgt = ids[b, a:e].to(device)
            nll = F.cross_entropy(logits[b, a - 1:e - 1].float(), tgt, reduction="sum").item()
            assert e - a == w["scored_tokens"]
            per.append({"source_row": w["source_row"], "token_offset": w["token_offset"],
                        "nll_sum": nll, "n_tokens": e - a})
        del logits
    N = sum(p["n_tokens"] for p in per)
    tot = sum(p["nll_sum"] for p in per)
    return {"N": N, "mean_nll": tot / N, "ppl": float(np.exp(tot / N)), "n_windows": len(per)}, per


@torch.no_grad()
def hellaswag(model, tok, docs, batch_examples=8, device="cuda"):
    model.eval()
    reqs = hellaswag_requests(tok, docs)
    ll = {}
    step = 4 * batch_examples
    for i in range(0, len(reqs), step):
        chunk = reqs[i:i + step]
        seqs = [(c + cont)[:-1] for _, _, c, cont in chunk]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for b, s in enumerate(seqs):
            ids[b, :len(s)] = torch.tensor(s)
            att[b, :len(s)] = 1
        logp = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits.float().log_softmax(-1)
        for b, (o, j, c, cont) in enumerate(chunk):
            start = len(c) - 1                         # logits at c[-1] predict cont[0]
            pos = torch.arange(start, start + len(cont), device=device)
            lp = logp[b, pos, torch.tensor(cont, device=device)]
            ll[(o, j)] = (lp.sum().item(), bool((logp[b, pos].argmax(-1) == torch.tensor(cont, device=device)).all()))
        del logp
    per, acc, accn = [], [], []
    for d in docs:
        lls = np.array([ll[(d["order"], j)][0] for j in range(4)])
        clen = np.array([float(len(ch)) for ch in d["choices"]])
        pred, predn = int(lls.argmax()), int((lls / clen).argmax())
        acc.append(pred == d["gold"])
        accn.append(predn == d["gold"])
        per.append({"order": d["order"], "source_row_index": d["source_row_index"], "gold": d["gold"],
                    "loglik": lls.tolist(), "char_len": clen.tolist(), "pred": pred, "pred_norm": predn,
                    "correct": int(pred == d["gold"]), "correct_norm": int(predn == d["gold"])})
    return {"n": len(docs), "acc": float(np.mean(acc)), "acc_norm": float(np.mean(accn)),
            "task_version": HS_TASK_VERSION}, per


@torch.no_grad()
def sequence_nll(model, seqs, batch=8, device="cuda"):
    """Mean token NLL on full 512-token sequences (dev / calibration probes; first token unscored)."""
    tot, n = 0.0, 0
    for i in range(0, len(seqs), batch):
        ids = torch.tensor(seqs[i:i + batch], device=device)
        logits = model(input_ids=ids).logits[:, :-1].float()
        tot += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1), reduction="sum").item()
        n += ids[:, 1:].numel()
        del logits
    return tot / n
