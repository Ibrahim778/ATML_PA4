"""Task 3 step 7 (model quality): standalone answer correctness of each draft (and the target for reference).

python -m task3_specdec.student_eval --config configs/task3_specdec.yaml

Temperature-1, top-p-1 ancestral sampling, two paired repetitions (seed 7304 + 1000 i + rep, shared by
all models), answer-appropriate caps (512 math, 32 short). Math: \\boxed{} > "answer is" > last number,
compared with the GSM8K #### answer; flags unextractable and truncated (cap reached) responses.
Short form: exact-format compliance (whole response == answer after stripping spaces/quotes/period) and
lenient containment. Speculative outputs are NOT used here (they follow the target distribution).
Output: results/task3/student_eval.jsonl
"""
import argparse

import torch

from common.io import load_yaml, read_jsonl, repo_path, write_jsonl
from common.runtime import free_cuda, get_device, load_model, load_tokenizer
from task3_specdec.data import MATH, chat_ids, eos_ids, extract_math, short_scores, test_prompts
from task3_specdec.merge import draft_names
from task3_specdec.sampler import SpecSampler


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    dev = get_device(cfg)
    tok = load_tokenizer(cfg["target_id"])
    eos = eos_ids(tok, cfg)
    caps = cfg["eval"]["quality_caps"]
    path = repo_path("results/task3/student_eval.jsonl")
    done = {r["model"] for r in read_jsonl(path)} if path.exists() else set()
    models = [("original", None)] + [(n, repo_path(f"outputs/task3/merged/{n}")) for n in draft_names(cfg)] + [("target", "T")]
    for name, src in models:
        if name in done:
            continue
        if src == "T":
            m = load_model(cfg["target_id"], dev)
        else:
            m = load_model(cfg["draft_id"], dev, path=src)
        s = SpecSampler(m, None, eos, sync_timing=False)
        rows = []
        for i, pr in enumerate(test_prompts(cfg)):
            for rep in range(cfg["eval"]["reps"]):
                g = torch.Generator(device=dev).manual_seed(7304 + 1000 * i + rep)
                cap = caps[pr["domain"]]
                toks, st, _ = s.generate(chat_ids(tok, pr["text"]), 0, cap, g)
                text = tok.decode(toks, skip_special_tokens=True)
                r = {"model": name, "prompt_id": pr["id"], "workload": pr["workload"], "rep": rep, "cap": cap,
                     "tokens": len(toks), "stop": st["stop"], "truncated": int(st["stop"] != "eos"), "text": text, "gold": pr["gold"]}
                if pr["domain"] == MATH:
                    ans, rule = extract_math(text)
                    r.update(extracted=ans, rule=rule, unextractable=int(ans is None), correct=int(ans == pr["gold"]))
                else:
                    sc = short_scores(text, pr["gold"])
                    r.update(correct=sc["exact_format"], contains=sc["contains"])
                rows.append(r)
        write_jsonl(path, rows, append=True)
        print(f"[student_eval] {name}: acc {sum(r['correct'] for r in rows) / len(rows):.3f}", flush=True)
        del m, s
        free_cuda()


if __name__ == "__main__":
    main()
