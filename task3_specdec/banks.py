"""Task 3 prefix banks generated with our seeded sampler.

python -m task3_specdec.banks --config configs/task3_specdec.yaml --course      # teacher + original_draft

python -m task3_specdec.banks --config configs/task3_specdec.yaml --spec        # exact_spec_original_gamma4
python -m task3_specdec.banks --config configs/task3_specdec.yaml --students    # one bank per trained student

Same protocol as the course bank script (data/atml-pa4-datasets/scripts/setup_data.py): the same 120
held-out prompts in the same order j, one 192-token temperature-1 / top-p-1 response per prompt with
seed 6304 + 10007 j (+ a per-bank offset), and positions drawn with random.Random(f'PA4-banks-v1:6304:{pid}:{bank}')
from the bins (1-16: 8, 17-32: 8, 33-64: 16, 65-192: 16). Each record stores the producing checkpoint.
  * exact_spec_original_gamma4: our exact speculative sampler, target 1.5B, ORIGINAL 0.5B draft, gamma 4
    (a consistency control: it samples the same prefix law as `teacher`);
  * student_<method>_s<seed>: ancestral sampling from that merged student (its own policy).
Output: results/task3/banks/<bank>.jsonl.gz (same schema as the course bank).
"""
import argparse
import random

import torch

from common.io import load_yaml, repo_path, write_jsonl
from common.runtime import free_cuda, get_device, load_model, load_tokenizer, model_revision, sync
from task3_specdec.data import chat_ids, eos_ids, test_prompts
from task3_specdec.merge import draft_names
from task3_specdec.sampler import SpecSampler

BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def positions(pid, bank, n):
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    out = []
    for lo, hi, k in BINS:
        cand = list(range(lo, min(hi, n) + 1))
        out.extend(sorted(rng.sample(cand, min(k, len(cand)))))
    return out


def build(cfg, bank, sampler, gamma, offset, producer, tok, dev):
    path = repo_path(f"results/task3/banks/{bank}.jsonl.gz")
    if path.exists():
        print(f"[skip] bank {bank}")
        return
    eos = eos_ids(tok, cfg)
    rows, stats = [], []
    for j, pr in enumerate(test_prompts(cfg)):
        seed = 6304 + 10007 * j + offset
        g = torch.Generator(device=dev).manual_seed(seed)
        seq, st, _ = sampler.generate(chat_ids(tok, pr["text"]), gamma, 192, g)
        stats.append(st)
        for pos in positions(pr["id"], bank, len(seq)):
            rows.append({"prompt_id": pr["id"], "domain": pr["domain"], "bank": bank, "position": pos, "prompt": pr["text"],
                         "response_prefix_token_ids": seq[:pos - 1], "source_length": len(seq),
                         "source_generation_seed": seed, "producer": producer, "source_stop": st["stop"]})
        if (j + 1) % 20 == 0:
            print(f"[bank] {bank} {j + 1}/120", flush=True)
    write_jsonl(path, rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    p.add_argument("--course", action="store_true", help="teacher + original_draft banks (course protocol)")
    p.add_argument("--spec", action="store_true")
    p.add_argument("--students", action="store_true")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dev = get_device(cfg)
    tok = load_tokenizer(cfg["target_id"])
    eos = eos_ids(tok, cfg)
    if a.course:
        # The course script's `--prefix-banks` passes generator= to generate(), which transformers 4.57.1
        # (pinned by the assignment) rejects. We regenerate the two course banks with the SAME prompts,
        # seeds (6304 + 10007 j, +123 for the draft), cap, sampling settings and position rule, using our
        # seeded ancestral sampler.
        for bank, mid, off in (("teacher", cfg["target_id"], 0), ("original_draft", cfg["draft_id"], 123)):
            m = load_model(mid, dev)
            build(cfg, bank, SpecSampler(m, None, eos), 0, off,
                  {"sampler": "ancestral (ours, course protocol)", "model": mid, "revision": model_revision(mid)}, tok, dev)
            del m
            free_cuda()
    if a.spec:
        target, draft = load_model(cfg["target_id"], dev), load_model(cfg["draft_id"], dev)
        build(cfg, "exact_spec_original_gamma4", SpecSampler(target, draft, eos), 4, 0,
              {"sampler": "exact speculative (ours)", "target": cfg["target_id"], "target_revision": model_revision(cfg["target_id"]),
               "draft": cfg["draft_id"], "draft_revision": model_revision(cfg["draft_id"]), "gamma": 4}, tok, dev)
        del target, draft
        free_cuda()
    if a.students:
        for k, name in enumerate(draft_names(cfg)):
            m = load_model(cfg["draft_id"], dev, path=repo_path(f"outputs/task3/merged/{name}"))
            build(cfg, f"student_{name}", SpecSampler(m, None, eos), 0, 500 + k,
                  {"sampler": "ancestral (own policy)", "checkpoint": f"outputs/task3/merged/{name}"}, tok, dev)
            del m
            free_cuda()
    sync()


if __name__ == "__main__":
    main()
