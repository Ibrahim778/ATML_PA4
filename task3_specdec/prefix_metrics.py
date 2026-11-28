"""Task 3 step 5: target/draft distribution agreement on common frozen prefixes.

python -m task3_specdec.prefix_metrics --config configs/task3_specdec.yaml

Banks: course `teacher`, `original_draft` (data/.../prefix_banks_locked.jsonl.gz), our
`exact_spec_original_gamma4` and one `student_<method>_s<seed>` bank per trained student. Every draft
(original + 4 merged students) is evaluated on the SAME saved prefixes. All records of one (bank, prompt)
are prefixes of one sampled response, so a single forward over prompt + longest prefix yields the
distributions at every saved position (each record is checked to be a prefix of the longest).

Per (bank, prompt, position, draft): forward KL(p||q), reverse KL(q||p), TV, greedy agreement
argmax p == argmax q, expected one-token acceptance 1 - TV (temperature 1, top-p 1, full vocabulary),
plus target entropy and the target / draft log-probability of the next saved token when available
(used for the teacher-vs-speculative consistency check).
Output: results/task3/prefix_metrics.parquet
"""
import argparse
from collections import defaultdict

import pandas as pd
import torch
import torch.nn.functional as F

from common.io import course_file, load_yaml, read_jsonl, repo_path
from common.runtime import free_cuda, get_device, load_model, load_tokenizer
from task3_specdec.data import chat_ids, workload_of
from task3_specdec.merge import draft_names


def pos_bin(pos, bins):
    return next(f"{lo}-{hi}" for lo, hi in bins if lo <= pos <= hi)


def load_banks(cfg):
    recs = []
    for p in sorted(repo_path("results/task3/banks").glob("*.jsonl.gz")):
        recs += read_jsonl(p)
    have = {r["bank"] for r in recs}
    cf = course_file(cfg, cfg["data"]["prefix_banks"])
    if cf.exists():   # course-generated banks, only for banks we did not regenerate ourselves
        recs += [r for r in read_jsonl(cf) if r["bank"] not in have]
    assert {"teacher", "original_draft"} <= {r["bank"] for r in recs}, "run task3_specdec.banks --course"
    groups = defaultdict(list)
    for r in recs:
        groups[(r["bank"], r["prompt_id"])].append(r)
    return groups


@torch.no_grad()
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dev = get_device(cfg)
    tok = load_tokenizer(cfg["target_id"])
    target = load_model(cfg["target_id"], dev)
    drafts = {"original": load_model(cfg["draft_id"], dev)}
    for n in draft_names(cfg):
        path = repo_path(f"outputs/task3/merged/{n}")
        if path.exists():
            drafts[n] = load_model(cfg["draft_id"], dev, path=path)
    bins = cfg["eval"]["pos_bins"]
    rows = []
    groups = load_banks(cfg)
    for gi, ((bank, pid), recs) in enumerate(sorted(groups.items())):
        recs = sorted(recs, key=lambda r: r["position"])
        longest = max((r["response_prefix_token_ids"] for r in recs), key=len)
        for r in recs:
            assert longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"], (bank, pid)
            assert len(r["response_prefix_token_ids"]) == r["position"] - 1
        prompt = chat_ids(tok, recs[0]["prompt"])
        seq = torch.tensor([prompt + longest], device=dev)
        idx = torch.tensor([len(prompt) - 1 + r["position"] - 1 for r in recs], device=dev)
        nxt = [longest[r["position"] - 1] if r["position"] - 1 < len(longest) else None for r in recs]
        lp = F.log_softmax(target(input_ids=seq).logits[0, idx].float(), -1)
        pp = lp.exp()
        ent = -(pp * lp).sum(-1)
        for dn, dm in drafts.items():
            lq = F.log_softmax(dm(input_ids=seq).logits[0, idx].float(), -1)
            qq = lq.exp()
            fkl = (pp * (lp - lq)).sum(-1)
            rkl = (qq * (lq - lp)).sum(-1)
            tv = 0.5 * (pp - qq).abs().sum(-1)
            agree = (pp.argmax(-1) == qq.argmax(-1))
            for i, r in enumerate(recs):
                rows.append({"bank": bank, "prompt_id": pid, "workload": workload_of(pid), "domain": r["domain"],
                             "position": r["position"], "pos_bin": pos_bin(r["position"], bins),
                             "range": "short_1_64" if r["position"] <= 64 else "long_65_192", "draft": dn,
                             "fwd_kl": fkl[i].item(), "rev_kl": rkl[i].item(), "tv": tv[i].item(),
                             "greedy_agree": int(agree[i].item()), "exp_accept": 1 - tv[i].item(),
                             "target_entropy": ent[i].item(),
                             "target_logp_next": lp[i, nxt[i]].item() if nxt[i] is not None else None,
                             "draft_logp_next": lq[i, nxt[i]].item() if nxt[i] is not None else None,
                             "source_length": r["source_length"]})
        if (gi + 1) % 50 == 0:
            print(f"[prefix] {gi + 1}/{len(groups)} groups", flush=True)
    pd.DataFrame(rows).to_parquet(repo_path("results/task3/prefix_metrics.parquet"), index=False)
    del target, drafts
    free_cuda()


if __name__ == "__main__":
    main()
