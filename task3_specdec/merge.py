"""Task 3 step 6 (first part): merge each LoRA adapter into a fresh FP16 0.5B backbone and verify it.

python -m task3_specdec.merge --config configs/task3_specdec.yaml

For each <method>_s<seed> adapter: load a fresh FP16 Qwen2.5-0.5B-Instruct, attach the adapter
(unmerged PEFT wrapper), compute logits on a fixed prompt batch (first 4 math + first 4 short held-out
prompts), merge (W + B A * alpha/r, computed by PEFT in FP32 then cast to FP16), recompute, and save the
merged checkpoint to outputs/task3/merged/<name>/. Records merge time and max |logit| / KL differences.
"""
import argparse
import time

import torch
import torch.nn.functional as F

from common.io import load_yaml, read_json, repo_path, write_json
from common.runtime import free_cuda, get_device, load_model, load_tokenizer, sync
from task3_specdec.data import chat_ids, test_prompts


def draft_names(cfg):
    return [f"{m}_s{s}" for m in cfg["distill"]["methods"] for s in cfg["distill"]["seeds"]]


@torch.no_grad()
def main(argv=None):
    from peft import PeftModel
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dev = get_device(cfg)
    tok = load_tokenizer(cfg["draft_id"])
    pr = test_prompts(cfg)
    batch = [chat_ids(tok, x["text"]) for x in pr[:4] + pr[60:64]]
    res = read_json("results/task3/merge_check.json", {})
    for name in draft_names(cfg):
        out = repo_path(f"outputs/task3/merged/{name}")
        if name in res and out.exists():
            continue
        base = load_model(cfg["draft_id"], dev)
        model = PeftModel.from_pretrained(base, str(repo_path(f"outputs/task3/adapters/{name}"))).to(dev).eval()
        before = [model(input_ids=torch.tensor([ids], device=dev)).logits[0].float() for ids in batch]
        sync(); t0 = time.perf_counter()
        merged = model.merge_and_unload()
        sync(); merge_s = time.perf_counter() - t0
        after = [merged(input_ids=torch.tensor([ids], device=dev)).logits[0].float() for ids in batch]
        diff = max((x - y).abs().max().item() for x, y in zip(before, after))
        kl = max((F.softmax(x, -1) * (F.log_softmax(x, -1) - F.log_softmax(y, -1))).sum(-1).max().item()
                 for x, y in zip(before, after))
        agree = sum((x.argmax(-1) == y.argmax(-1)).float().sum().item() for x, y in zip(before, after)) / sum(len(b) for b in batch)
        t1 = time.perf_counter()
        merged.save_pretrained(str(out))
        tok.save_pretrained(str(out))
        res[name] = {"merge_seconds": merge_s, "save_seconds": time.perf_counter() - t1, "max_abs_logit_diff": diff,
                     "max_token_kl_unmerged_vs_merged": kl, "argmax_agreement": agree,
                     "dtype": str(next(merged.parameters()).dtype), "n_prompts": len(batch)}
        write_json("results/task3/merge_check.json", res)
        print(f"[merge] {name}: max |dlogit| {diff:.4g}, KL {kl:.3g}", flush=True)
        del base, model, merged
        free_cuda()


if __name__ == "__main__":
    main()
