import itertools

import numpy as np
import torch
from scipy.stats import chisquare

from task3_specdec.data import Schedule, extract_math, short_scores
from task3_specdec.sampler import SpecSampler, verify_round
from task3_specdec.validate import P0, PT, toy_sequence
from tests.conftest import tiny_qwen


def test_verify_round_single_step_marginal():
    """One-token speculative step reproduces p exactly (expected acceptance = 1 - TV)."""
    p = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.2, 0.6]], dtype=torch.float64)
    q = torch.tensor([[0.2, 0.5, 0.3]], dtype=torch.float64)
    gen = torch.Generator().manual_seed(0)
    first, acc = np.zeros(3), 0
    N = 30000
    for _ in range(N):
        x = [int(torch.multinomial(q[0], 1, generator=gen))]
        n, y, _ = verify_round(p, q, x, gen)
        first[x[0] if n == 1 else y] += 1
        acc += n
    assert chisquare(first, p[0].numpy() * N).pvalue > 0.001
    tv = 0.5 * (p[0] - q[0]).abs().sum().item()
    assert abs(acc / N - (1 - tv)) < 0.01


def test_toy_joint_small():
    gen = torch.Generator().manual_seed(1)
    cells = list(itertools.product(range(3), repeat=3))
    exact = np.array([float(P0[c[0]] * PT[c[0], c[1]] * PT[c[1], c[2]]) for c in cells])
    N = 20000
    cnt = dict.fromkeys(cells, 0)
    for _ in range(N):
        cnt[toy_sequence(2, 3, gen)] += 1
    assert chisquare(np.array([cnt[c] for c in cells]), exact * N).pvalue > 0.001


def test_llm_sampler_self_draft_and_caps(device):
    t = tiny_qwen(0).to(device)
    d = tiny_qwen(1).to(device)
    prompt = list(range(5, 25))
    s = SpecSampler(t, t, eos_ids=[10 ** 6])
    toks, st, rounds = s.generate(prompt, 4, 23, torch.Generator(device=device).manual_seed(0))
    assert st["tokens"] == 23 and all(r["accepted"] == r["proposed"] for r in rounds)
    s = SpecSampler(t, d, eos_ids=[10 ** 6])
    for cap in (1, 2, 5, 9):
        toks, st, rounds = s.generate(prompt, 4, cap, torch.Generator(device=device).manual_seed(cap))
        assert len(toks) == cap == sum(r["emitted"] for r in rounds)
        assert st["target_passes"] == len(rounds)


def test_llm_sampler_cache_rollback_is_consistent(device):
    """Many rejections and rollbacks must leave a usable cache and exactly the requested length."""
    t = tiny_qwen(0).to(device)
    d = tiny_qwen(1).to(device)
    prompt = list(range(5, 25))
    s = SpecSampler(t, d, eos_ids=[10 ** 6])
    toks, st, _ = s.generate(prompt, 3, 30, torch.Generator(device=device).manual_seed(3), ignore_eos=True)
    assert len(toks) == 30 and st["accepted"] < st["proposed"]          # rejections happened
    seq = prompt + toks
    with torch.no_grad():
        fresh_t = t(input_ids=torch.tensor([seq[:-1]], device=device), use_cache=True).past_key_values
        tc = s.last_target_cache
        assert tc.get_seq_length() == len(seq) - 1
        for a, b in zip(tc.layers, fresh_t.layers):
            assert torch.allclose(a.keys, b.keys, atol=1e-4) and torch.allclose(a.values, b.values, atol=1e-4)
        dc, dpend = s.last_draft_state
        n = dc.get_seq_length()
        assert seq[n:] == dpend                                          # draft cache + pending = committed sequence
        fresh_d = d(input_ids=torch.tensor([seq[:n]], device=device), use_cache=True).past_key_values
        for a, b in zip(dc.layers, fresh_d.layers):
            assert torch.allclose(a.keys, b.keys, atol=1e-4)


def test_schedule_quota():
    prompts = {"math": [{"id": f"m{i}", "text": "x"} for i in range(5)], "short": [{"id": f"s{i}", "text": "y"} for i in range(3)]}
    s = Schedule(prompts, 6304, {"math": 30, "short": 10})
    seen = []
    while not s.finished():
        c, k, pr, cyc = s.next()
        n = min(4, s.remaining(c))
        s.done[c] += n
        seen.append(pr["id"])
    assert s.done == {"math": 30, "short": 10}
    s2 = Schedule(prompts, 6304, {"math": 30, "short": 10})
    seen2 = []
    while not s2.finished():
        c, k, pr, cyc = s2.next()
        s2.done[c] += min(4, s2.remaining(c))
        seen2.append(pr["id"])
    assert seen == seen2


def test_answer_extraction():
    assert extract_math("so \\boxed{1,234}") == ("1234", "boxed")
    assert extract_math("The answer is 42.") == ("42", "answer_is")
    assert extract_math("we get 3 then 7")[0] == "7"
    assert short_scores(" May. ", "May")["exact_format"] == 1
    assert short_scores("The month is May", "May") == {"exact_format": 0, "contains": 1}
