"""Task 3 steps 2 and 6: speculative execution benchmark (original draft and the four merged drafts).

python -m task3_specdec.bench_spec --config configs/task3_specdec.yaml --part costmodel
python -m task3_specdec.bench_spec --config configs/task3_specdec.yaml --part main        # 120 prompts, EOS-aware, cap 64
python -m task3_specdec.bench_spec --config configs/task3_specdec.yaml --part fixed64     # 24 math prompts, EOS ignored
python -m task3_specdec.bench_spec --config configs/task3_specdec.yaml --part unmerged    # PEFT wrapper overhead

main: for rep in {0,1}, prompt i, draft d, gamma in {2,4}: an exact speculative run and an ADJACENT
target-only run with the same seed (6304 + 1000 i + 100 rep + gamma; the seed is shared by all drafts, so
runs are paired across drafts), the order of the pair alternating with (i + rep + gamma) and the draft order
rotated per rep (counterbalanced). Batch 1, temperature 1, top-p 1. Every round is timed with CUDA
synchronisation into draft proposal, target verification, acceptance/residual sampling and cache
rollback; prefill and host overhead are separate. A warm-up generation per model precedes timing and its
time is recorded as warm-setup.
costmodel: isolated single-step decode cost of draft and target and gamma+1-token target verification at
several cached prompt lengths (median of `cost_model_reps` synchronised repetitions) -> c, v_gamma.
Outputs: results/task3/spec/<part>.jsonl and costmodel.json.
"""
import argparse
import time

import torch

from common.io import load_yaml, read_jsonl, repo_path, write_json, write_jsonl
from common.runtime import bench, env_record, get_device, load_model, load_tokenizer, peak_mem, reset_peak, summarize_ms
from task3_specdec.data import chat_ids, eos_ids, test_prompts
from task3_specdec.merge import draft_names
from task3_specdec.sampler import SpecSampler


def load_drafts(cfg, dev, names=None):
    out = {"original": load_model(cfg["draft_id"], dev)}
    for n in names or draft_names(cfg):
        p = repo_path(f"outputs/task3/merged/{n}")
        if p.exists():
            out[n] = load_model(cfg["draft_id"], dev, path=p)
        else:
            print(f"[bench] WARNING merged draft {n} missing; skipped", flush=True)
    return out


def warm(sampler, ids, dev, gamma):
    t0 = time.perf_counter()
    sampler.generate(ids, gamma, 16, torch.Generator(device=dev).manual_seed(0))
    return time.perf_counter() - t0


def row(base, kind, st, mem):
    r = {**base, "kind": kind, **st, **mem}
    r["tokens_per_s"] = st["tokens"] / st["time_total_s"] if st["time_total_s"] else None
    r["decode_tokens_per_s"] = st["tokens"] / st["decode_time_s"] if st["decode_time_s"] else None
    return r


def run_pairs(cfg, part, prompts, target, drafts, tok, dev, cap, ignore_eos):
    ec = cfg["eval"]
    eos = eos_ids(tok, cfg)
    path = repo_path(f"results/task3/spec/{part}.jsonl")
    done = set()
    if path.exists():
        done = {(r["rep"], r["prompt_id"], r["draft"], r["gamma"], r["kind"]) for r in read_jsonl(path)}
    tonly = SpecSampler(target, None, eos)
    meta = {"warm_setup_s": {"target_only": warm(tonly, chat_ids(tok, prompts[0]["text"]), dev, 0)}}
    samplers = {d: SpecSampler(target, m, eos) for d, m in drafts.items()}
    for d, s in samplers.items():
        meta["warm_setup_s"][d] = warm(s, chat_ids(tok, prompts[0]["text"]), dev, 4)
    names = list(drafts)
    for rep in range(ec["reps"]):
        order = names[rep % len(names):] + names[:rep % len(names)]
        if rep % 2:
            order = order[::-1]
        for i, pr in enumerate(prompts):
            ids = chat_ids(tok, pr["text"])
            for d in order:
                for gamma in ec["gammas"]:
                    seed = 6304 + 1000 * i + 100 * rep + gamma
                    base = {"part": part, "rep": rep, "prompt_id": pr["id"], "workload": pr["workload"], "draft": d,
                            "gamma": gamma, "seed": seed, "prompt_tokens": len(ids), "cap": cap, "ignore_eos": ignore_eos}
                    todo = [("spec", samplers[d], gamma), ("target_only", tonly, 0)]
                    if (i + rep + gamma) % 2:
                        todo = todo[::-1]
                    rows = []
                    for kind, s, g in todo:
                        if (rep, pr["id"], d, gamma, kind) in done:
                            continue
                        reset_peak()
                        toks, st, _ = s.generate(ids, g, cap, torch.Generator(device=dev).manual_seed(seed), ignore_eos=ignore_eos)
                        rows.append(row(base, kind, st, peak_mem()) | {"output_ids": toks})
                    if rows:
                        write_jsonl(path, rows, append=True)
            if (i + 1) % 10 == 0:
                print(f"[bench] {part} rep {rep} {i + 1}/{len(prompts)}", flush=True)
    write_json(f"results/task3/spec/{part}_meta.json", {**meta, "env": env_record()})


@torch.no_grad()
def costmodel(cfg, target, drafts, tok, dev):
    ec = cfg["eval"]
    from transformers import DynamicCache
    base_text = " ".join(p["text"] for p in test_prompts(cfg)[:60])
    base_ids = tok(base_text, add_special_tokens=False)["input_ids"]
    out = {}
    for L in ec["cost_model_prompt_lengths"]:
        ids = torch.tensor([base_ids[:L]], device=dev)

        def step_cost(model, n_new):
            c = DynamicCache()
            model(input_ids=ids, past_key_values=c, use_cache=True)
            x = torch.zeros(1, n_new, dtype=torch.long, device=dev)

            def f():
                model(input_ids=x, past_key_values=c, use_cache=True)
                c.crop(L)
            return summarize_ms(bench(f, 5, ec["cost_model_reps"]))

        r = {"target_step": step_cost(target, 1)}
        for g in ec["gammas"]:
            r[f"target_verify_{g + 1}"] = step_cost(target, g + 1)
        for d, m in drafts.items():
            r[f"draft_step_{d}"] = step_cost(m, 1)
        t1 = r["target_step"]["median"]
        r["c"] = {d: r[f"draft_step_{d}"]["median"] / t1 for d in drafts}
        r["v"] = {str(g): r[f"target_verify_{g + 1}"]["median"] / t1 for g in ec["gammas"]}
        out[str(L)] = r
    write_json("results/task3/spec/costmodel.json", {**out, "unit": "ms (median)", "env": env_record()})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/task3_specdec.yaml")
    p.add_argument("--part", choices=["costmodel", "main", "fixed64", "unmerged"], required=True)
    a = p.parse_args(argv)
    cfg = load_yaml(a.config)
    ec = cfg["eval"]
    dev = get_device(cfg)
    tok = load_tokenizer(cfg["target_id"])
    target = load_model(cfg["target_id"], dev)
    prompts = test_prompts(cfg)
    if a.part == "costmodel":
        costmodel(cfg, target, load_drafts(cfg, dev), tok, dev)
    elif a.part == "main":
        run_pairs(cfg, "main", prompts, target, load_drafts(cfg, dev), tok, dev, ec["speed_cap"], False)
    elif a.part == "fixed64":
        run_pairs(cfg, "fixed64", prompts[:ec["fixed64_n_math"]], target, load_drafts(cfg, dev), tok, dev, 64, True)
    else:
        from peft import PeftModel
        name = draft_names(cfg)[0]
        base = load_model(cfg["draft_id"], dev)
        wrapped = PeftModel.from_pretrained(base, str(repo_path(f"outputs/task3/adapters/{name}"))).to(dev).eval()
        drafts = {f"{name}_unmerged": wrapped, **{k: v for k, v in load_drafts(cfg, dev, [name]).items() if k != "original"}}
        sub = prompts[:ec["unmerged_timing_n"] // 2] + prompts[60:60 + ec["unmerged_timing_n"] // 2]
        run_pairs(cfg, "unmerged", sub, target, drafts, tok, dev, ec["speed_cap"], False)


if __name__ == "__main__":
    main()
