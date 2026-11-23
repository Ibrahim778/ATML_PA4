"""Exact speculative sampling (Leviathan et al. 2023) with KV-cache rollback, plus the target-only sampler.

Core rule (shared by the toy Markov test and the LLM sampler, `verify_round`):
  proposals x_1..x_g ~ q;  accept x_i with prob min(1, p_i(x_i) / q_i(x_i)) until the first rejection;
  on rejection at i sample from the normalised positive residual (p_i - q_i)_+; if all g are accepted
  sample a bonus token from p_{g+1}.

LLM sampler state (batch 1, no padding): the target cache holds every committed token except the last
one (`pending`); the draft cache holds every committed token except its own pending list (1 or 2 tokens).
A round feeds the draft `dpend` then its own proposals (g forward passes), feeds the target
[pending, x_1..x_g] once (g+1 distributions), accepts n tokens, and then crops the target cache to
(previous length + 1 + n) and the draft cache to the committed prefix it has actually processed. When
all g proposals are accepted the draft has not yet seen x_g, so its pending list becomes [x_g, bonus].
Proposal length near the cap is g = min(gamma, remaining - 1), so a round never overshoots max_new; EOS
anywhere in the emitted tokens ends generation at that token (unless ignore_eos, used only for the
fixed-64 timing diagnostic).
"""
import time

import torch


def to_probs(logits, temperature=1.0, top_p=1.0):
    p = torch.softmax(logits.float() / temperature, dim=-1)
    if top_p < 1.0:
        sp, si = p.sort(-1, descending=True)
        keep = sp.cumsum(-1) - sp < top_p
        sp = sp * keep
        p = torch.zeros_like(p).scatter_(-1, si, sp)
        p = p / p.sum(-1, keepdim=True)
    return p


def sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen).item())


def verify_round(p, q, x, gen, residual=True):
    """p: (g+1, V) target probs, q: (g, V) draft probs, x: list of g proposals.

    Returns (n_accepted, next_token, n_examined). residual=False is the deliberately WRONG negative control
    that resamples from p instead of the positive residual.
    """
    g = len(x)
    n = 0
    if g:
        xt = torch.tensor(x, device=p.device)
        ar = torch.arange(g, device=p.device)
        ratio = (p[ar, xt] / q[ar, xt]).clamp(max=1.0)
        u = torch.rand(g, generator=gen, device=p.device)
        acc = (u < ratio).tolist()
        while n < g and acc[n]:
            n += 1
    examined = min(g, n + 1)
    if n < g:
        if residual:
            r = (p[n] - q[n]).clamp(min=0)
            s = r.sum()
            y = sample(r / s, gen) if s > 0 else sample(p[n], gen)
        else:
            y = sample(p[n], gen)
    else:
        y = sample(p[g], gen)
    return n, y, examined


class Timer:
    def __init__(self, on, device):
        self.on, self.dev, self.t = on, device, {}

    def __call__(self, key):
        return _Span(self, key)


class _Span:
    def __init__(self, tm, key):
        self.tm, self.key = tm, key

    def __enter__(self):
        if self.tm.on and self.tm.dev.type == "cuda":
            torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def __exit__(self, *a):
        if self.tm.on and self.tm.dev.type == "cuda":
            torch.cuda.synchronize()
        self.tm.t[self.key] = self.tm.t.get(self.key, 0.0) + time.perf_counter() - self.t0


class SpecSampler:
    def __init__(self, target, draft, eos_ids, temperature=1.0, top_p=1.0, sync_timing=True):
        self.target, self.draft = target, draft
        self.eos = set(eos_ids)
        self.temp, self.top_p = temperature, top_p
        self.sync_timing = sync_timing
        self.dev = next(target.parameters()).device

    def _fwd(self, model, ids, cache):
        return model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True)

    @torch.no_grad()
    def generate(self, prompt_ids, gamma, max_new, gen, ignore_eos=False, residual=True):
        """gamma = 0 (or draft None) -> target-only autoregressive sampling with the same code path."""
        from transformers import DynamicCache
        tm = Timer(self.sync_timing, self.dev)
        use_draft = self.draft is not None and gamma > 0
        t_all = time.perf_counter()
        with tm("prefill"):
            tc = DynamicCache()
            self._fwd(self.target, prompt_ids[:-1], tc)
            if use_draft:
                dc = DynamicCache()
                self._fwd(self.draft, prompt_ids[:-1], dc)
        pending, dpend = prompt_ids[-1], [prompt_ids[-1]]
        out, rounds = [], []
        stop = None
        while len(out) < max_new:
            remaining = max_new - len(out)
            g = min(gamma, remaining - 1) if use_draft else 0
            x, qs = [], []
            if g > 0:
                with tm("draft"):
                    feed = dpend
                    for i in range(g):
                        lg = self._fwd(self.draft, feed, dc).logits[0, -1]
                        qi = to_probs(lg, self.temp, self.top_p)
                        xi = sample(qi, gen)
                        x.append(xi)
                        qs.append(qi)
                        feed = [xi]
            T0 = tc.get_seq_length()
            with tm("verify"):
                lg = self._fwd(self.target, [pending] + x, tc).logits[0]
                p = to_probs(lg, self.temp, self.top_p)
            with tm("accept"):
                q = torch.stack(qs) if qs else p[:0]
                n, y, examined = verify_round(p, q, x, gen, residual)
                toks = x[:n] + [y]
            with tm("rollback"):
                tc.crop(T0 + 1 + n)
                if g > 0:
                    D0 = dc.get_seq_length()           # = before + len(dpend) + g - 1
                    if n < g:
                        dc.crop(D0 - (g - 1) + n)
                        dpend = [y]
                    else:
                        dpend = [x[-1], y]
                elif use_draft:
                    dpend = dpend + [y]
                pending = y
            if not ignore_eos:
                cut = next((i for i, t in enumerate(toks) if t in self.eos), None)
                if cut is not None:
                    toks = toks[:cut + 1]
                    stop = "eos"
            out.extend(toks)
            rounds.append({"proposed": g, "examined": examined if g else 0, "accepted": n, "emitted": len(toks)})
            if stop:
                break
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        total = time.perf_counter() - t_all
        # exposed for the rollback tests: target cache = committed tokens minus `pending`
        self.last_target_cache = tc
        self.last_draft_state = (dc, dpend) if use_draft else None
        stop = stop or "length"
        t = tm.t
        stats = {
            "tokens": len(out), "stop": stop, "rounds": len(rounds),
            "proposed": sum(r["proposed"] for r in rounds), "examined": sum(r["examined"] for r in rounds),
            "accepted": sum(r["accepted"] for r in rounds), "target_passes": len(rounds),
            "draft_passes": sum(r["proposed"] for r in rounds),
            "time_total_s": total, "time_prefill_s": t.get("prefill", 0.0), "time_draft_s": t.get("draft", 0.0),
            "time_verify_s": t.get("verify", 0.0), "time_accept_s": t.get("accept", 0.0),
            "time_rollback_s": t.get("rollback", 0.0)}
        stats["time_host_other_s"] = total - sum(stats[k] for k in ("time_prefill_s", "time_draft_s", "time_verify_s",
                                                                       "time_accept_s", "time_rollback_s"))
        stats["decode_time_s"] = total - stats["time_prefill_s"]
        stats["target_passes_per_token"] = stats["target_passes"] / max(1, len(out))
        stats["mean_accepted_per_round"] = stats["accepted"] / max(1, len(rounds))
        return out, stats, rounds
