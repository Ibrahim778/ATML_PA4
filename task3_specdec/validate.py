"""Task 3 step 1: correctness of the exact speculative sampler before any timing.

python -m task3_specdec.validate --config configs/task3_specdec.yaml [--toy-only]

Toy (CPU): three-symbol Markov target p and draft q (different initial and transition matrices); 100,000
fixed-seed sequences of length 3 per gamma in {1,2,3,4} through the SAME verify_round used by the LLM
sampler (variable proposal length g = min(gamma, remaining) and truncation of the final round). Pearson
chi-square goodness of fit of the 27 joint-sequence frequencies against the exact joint law
p(x1) P(x2|x1) P(x3|x2) (all expected counts >= 10 asserted); must NOT reject at p < 0.01. Negative
control: residual replaced by p -> must reject at p < 0.01. Saves the joint probabilities and counts.

Real models (GPU): tokenizer / chat-template agreement target vs draft; split-prefill vs full forward
logits; cache crop-and-refeed equals a fresh forward; draft == target gives 100% acceptance and bonus
tokens every round; one-token rounds (gamma=1); final-round truncation at small caps; EOS stop;
left-padding check of next-token logits (the sampler itself uses batch 1, no padding).
"""
import argparse
import itertools

import numpy as np
import torch
from scipy.stats import chisquare

from common.io import load_yaml, write_json
from common.runtime import env_record, get_device, load_model, load_tokenizer, set_seed
from task3_specdec.data import chat_ids, eos_ids, test_prompts
from task3_specdec.sampler import SpecSampler, verify_round

P0 = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
PT = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.2, 0.5]], dtype=torch.float64)
Q0 = torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)
QT = torch.tensor([[0.2, 0.2, 0.6], [0.5, 0.3, 0.2], [0.1, 0.6, 0.3]], dtype=torch.float64)


def _dist(init, trans, prefix):
    return init if not prefix else trans[prefix[-1]]


def toy_sequence(gamma, length, gen, residual=True):
    seq = []
    while len(seq) < length:
        g = min(gamma, length - len(seq))
        x, qs, h = [], [], list(seq)
        for _ in range(g):
            qi = _dist(Q0, QT, h)
            xi = int(torch.multinomial(qi, 1, generator=gen))
            x.append(xi); qs.append(qi); h.append(xi)
        ps = [_dist(P0, PT, seq + x[:i]) for i in range(g + 1)]
        n, y, _ = verify_round(torch.stack(ps), torch.stack(qs), x, gen, residual)
        seq.extend(x[:n] + [y])
    return tuple(seq[:length])


def toy(cfg):
    tc = cfg["toy"]
    L, N = tc["length"], tc["n_samples"]
    cells = list(itertools.product(range(3), repeat=L))
    exact = np.array([float(P0[c[0]] * PT[c[0], c[1]] * PT[c[1], c[2]]) for c in cells])
    assert abs(exact.sum() - 1) < 1e-12 and (exact * N).min() >= 10
    res = {"cells": ["".join(map(str, c)) for c in cells], "exact_joint": exact.tolist(), "runs": {}}
    for gamma in tc["gammas"]:
        for residual in (True, False):
            gen = torch.Generator().manual_seed(cfg["seed"] + 100 * gamma + int(residual))
            counts = dict.fromkeys(cells, 0)
            for _ in range(N):
                counts[toy_sequence(gamma, L, gen, residual)] += 1
            obs = np.array([counts[c] for c in cells])
            stat, pval = chisquare(obs, exact * N)
            key = f"gamma{gamma}_{'correct' if residual else 'negative_control_p_instead_of_residual'}"
            res["runs"][key] = {"chi2": float(stat), "p_value": float(pval), "dof": len(cells) - 1,
                                "rejected_at_0.01": bool(pval < tc["alpha"]), "counts": obs.tolist(),
                                "empirical_joint": (obs / N).tolist(), "max_abs_dev": float(np.abs(obs / N - exact).max())}
            print(f"[toy] {key}: chi2={stat:.1f} p={pval:.3g}", flush=True)
    res["pass"] = all((not r["rejected_at_0.01"]) == ("correct" in k) for k, r in res["runs"].items())
    return res


@torch.no_grad()
def real_checks(cfg, dev):
    tok_t, tok_d = load_tokenizer(cfg["target_id"]), load_tokenizer(cfg["draft_id"])
    target, draft = load_model(cfg["target_id"], dev), load_model(cfg["draft_id"], dev)
    out = {}
    prompts = test_prompts(cfg)
    fixed = [p["text"] for p in prompts[:5] + prompts[60:65]] + ["Example 123", "A complicated example with 𝜋"]
    out["tokenizer_agreement"] = all(chat_ids(tok_t, s) == chat_ids(tok_d, s) for s in fixed)
    out["vocab_sizes"] = {"target_tok": len(tok_t), "draft_tok": len(tok_d),
                          "target_logits": target.config.vocab_size, "draft_logits": draft.config.vocab_size}
    ids = chat_ids(tok_t, prompts[0]["text"])
    full = target(input_ids=torch.tensor([ids], device=dev)).logits[0].float()
    from transformers import DynamicCache
    c = DynamicCache()
    a = target(input_ids=torch.tensor([ids[:-8]], device=dev), past_key_values=c, use_cache=True).logits[0].float()
    steps = [target(input_ids=torch.tensor([[t]], device=dev), past_key_values=c, use_cache=True).logits[0, -1].float()
             for t in ids[-8:]]
    split = torch.cat([a, torch.stack(steps)], 0)
    out["split_prefill_max_abs_logit_diff"] = (split - full).abs().max().item()
    out["split_prefill_same_argmax"] = float((split.argmax(-1) == full.argmax(-1)).float().mean())
    # crop + refeed consistency
    c.crop(len(ids) - 4)
    re = torch.stack([target(input_ids=torch.tensor([[t]], device=dev), past_key_values=c, use_cache=True).logits[0, -1].float()
                      for t in ids[-4:]])
    out["crop_refeed_max_abs_logit_diff"] = (re - full[-4:]).abs().max().item()
    eos = eos_ids(tok_t, cfg)
    gen = lambda s: torch.Generator(device=dev).manual_seed(s)
    # draft == target -> every proposal accepted, bonus every round
    same = SpecSampler(target, target, eos)
    toks, st, rounds = same.generate(ids, 4, 40, gen(1), ignore_eos=True)
    out["self_draft"] = {"accept_rate": st["accepted"] / max(1, st["proposed"]), "tokens": st["tokens"],
                         "all_rounds_full": all(r["accepted"] == r["proposed"] for r in rounds),
                         "round_emitted": [r["emitted"] for r in rounds]}
    sp = SpecSampler(target, draft, eos)
    toks, st, rounds = sp.generate(ids, 1, 20, gen(2), ignore_eos=True)
    out["gamma1"] = {"tokens": st["tokens"], "rounds": st["rounds"], "max_emitted": max(r["emitted"] for r in rounds)}
    out["truncation"] = {}
    for cap in (1, 2, 3, 5, 7):
        toks, st, rounds = sp.generate(ids, 4, cap, gen(3 + cap), ignore_eos=True)
        out["truncation"][str(cap)] = {"tokens": st["tokens"], "proposed_per_round": [r["proposed"] for r in rounds]}
        assert st["tokens"] == cap
    short = chat_ids(tok_t, prompts[60]["text"])
    toks, st, _ = sp.generate(short, 4, 64, gen(11))
    out["eos_stop"] = {"stop": st["stop"], "tokens": st["tokens"], "last_is_eos": bool(toks and toks[-1] in eos),
                       "eos_count": sum(t in eos for t in toks)}
    # left-padding check (documented: the sampler uses batch 1 without padding)
    pad = tok_t.pad_token_id if tok_t.pad_token_id is not None else eos[0]
    pid = torch.tensor([[pad] * 5 + ids], device=dev)
    am = torch.tensor([[0] * 5 + [1] * len(ids)], device=dev)
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    lp = target(input_ids=pid, attention_mask=am, position_ids=pos).logits[0, -1].float()
    out["left_pad_last_logit_max_abs_diff"] = (lp - full[-1]).abs().max().item()
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    p.add_argument("--toy-only", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    set_seed(cfg["seed"])
    res = {"toy": toy(cfg), "env": env_record()}
    if not a.toy_only:
        res["real"] = real_checks(cfg, get_device(cfg))
    write_json("results/task3/sampler_validation.json", res)
    assert res["toy"]["pass"], "toy chi-square checks failed"


if __name__ == "__main__":
    main()
