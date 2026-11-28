"""Ordered steps of every task, the "already done" test for each, and a runner that calls each step's
main(argv) in this process (used by run_task*.sh and modal_app.py).

python -m scripts.pipeline --task 0          # data: course repo clone, public selections, prefix banks
python -m scripts.pipeline --task 1 [--force] [--only NAME ...]
python -m scripts.pipeline --task 2
python -m scripts.pipeline --task 3
python -m scripts.pipeline --task 1 --list   # print the steps and whether each is done

A step is skipped when its output exists unless --force (which also passes --fresh to resumable steps).
Task 1 order matters: sensitivity probes and the dev-split allocation selection run BEFORE any
condition is evaluated on WikiText-2 / C4-val / HellaSwag, so no test result can influence P3 / Q3.
"""
import argparse
import importlib
import os
from dataclasses import dataclass, field

from common.io import load_yaml, read_json, repo_path

C1, C2, C3 = "configs/task1_compress.yaml", "configs/task2_attention.yaml", "configs/task3_specdec.yaml"


@dataclass
class Step:
    name: str
    module: str
    argv: list = field(default_factory=list)
    done: object = None
    gpu: bool = True
    fresh: bool = False

    def args(self, force):
        return self.argv + (["--fresh"] if force and self.fresh else [])


def exists(p):
    return lambda: os.path.exists(repo_path(p))


def steps(task):
    if task == 0:
        return [
            Step("fetch_public", "scripts.fetch_data", ["--public"],
                 exists("data/atml-pa4-datasets/data/public_locked/wikitext2_test_windows_locked.jsonl.gz"), gpu=False),
            # (course `--prefix-banks` fails under transformers 4.57.1; task 3 step bank_course replaces it)
            Step("check_data", "scripts.fetch_data", ["--check"], lambda: False, gpu=False),
            Step("record_env", "scripts.record_env", ["--tag", "modal"], exists("results/env_modal.json")),
        ]
    if task == 1:
        from task1_compress.run import CONDITIONS
        early = [c for c in CONDITIONS if not c.startswith(("p3_", "q3_"))]
        late = [c for c in CONDITIONS if c.startswith(("p3_", "q3_"))]
        return ([Step("sensitivity", "task1_compress.sensitivity", ["--config", C1], exists("results/task1/sensitivity.json")),
                 Step("allocate", "task1_compress.allocate", ["--config", C1],
                      lambda: all(os.path.exists(repo_path(f"results/task1/alloc_{c}.json")) for c in late))]
                + [Step(f"cond_{c}", "task1_compress.run", ["--config", C1, "--condition", c],
                        exists(f"results/task1/cond_{c}.json"), fresh=True) for c in early + late]
                + [Step("remeasure", "task1_compress.run", ["--config", C1, "--resources-only"],
                        lambda: all((read_json(f"results/task1/cond_{c}.json") or {}).get("resources_remeasured")
                                    for c in early + late))]
                + [Step("analysis", "task1_compress.analysis", ["--config", C1], lambda: False, gpu=False)])
    if task == 2:
        cfg = load_yaml(C2)
        n = cfg["mqar"]["train"]["seeds"]
        return ([Step("ops", "task2_attention.bench_ops", ["--config", C2], exists("results/task2/ops_bench.jsonl")),
                 Step("mqar_bench", "task2_attention.mqar_bench", ["--config", C2], exists("results/task2/mqar_bench.jsonl"))]
                + [Step(f"mqar_{r}", "task2_attention.mqar_train", ["--config", C2, "--run", r],
                        lambda r=r: all(os.path.exists(repo_path(f"results/task2/mqar/{r}_s{s}/summary.json")) for s in n),
                        fresh=True) for r in cfg["mqar"]["runs"]]
                + [Step("mqar_controls", "task2_attention.mqar_train", ["--config", C2, "--controls"], lambda: False),
                   Step("kv_eval", "task2_attention.kv_eval", ["--config", C2], kv_done, fresh=True),
                   Step("kv_bench", "task2_attention.kv_bench", ["--config", C2], exists("results/task2/kv/bench.jsonl")),
                   Step("analysis", "task2_attention.analysis", ["--config", C2], lambda: False, gpu=False)])
    if task == 3:
        cfg = load_yaml(C3)
        names = [f"{m}_s{s}" for m in cfg["distill"]["methods"] for s in cfg["distill"]["seeds"]]
        return ([Step("validate", "task3_specdec.validate", ["--config", C3], exists("results/task3/sampler_validation.json")),
                 Step("bank_course", "task3_specdec.banks", ["--config", C3, "--course"],
                      lambda: exists("results/task3/banks/teacher.jsonl.gz")() and exists("results/task3/banks/original_draft.jsonl.gz")()),
                 Step("teacher_pool", "task3_specdec.distill", ["--config", C3, "--prepare-pool"], exists("outputs/task3/teacher_pool.jsonl"))]
                + [Step(f"distill_{nm}", "task3_specdec.distill",
                        ["--config", C3, "--method", nm.split("_s")[0], "--seed", nm.split("_s")[1]],
                        exists(f"results/task3/distill/{nm}/summary.json"), fresh=True) for nm in names]
                + [Step("merge", "task3_specdec.merge", ["--config", C3],
                        lambda: all(os.path.exists(repo_path(f"outputs/task3/merged/{nm}")) for nm in names)),
                   Step("bank_spec", "task3_specdec.banks", ["--config", C3, "--spec"],
                        exists("results/task3/banks/exact_spec_original_gamma4.jsonl.gz")),
                   Step("bank_students", "task3_specdec.banks", ["--config", C3, "--students"],
                        lambda: all(os.path.exists(repo_path(f"results/task3/banks/student_{nm}.jsonl.gz")) for nm in names)),
                   Step("prefix_metrics", "task3_specdec.prefix_metrics", ["--config", C3], exists("results/task3/prefix_metrics.parquet")),
                   Step("costmodel", "task3_specdec.bench_spec", ["--config", C3, "--part", "costmodel"], exists("results/task3/spec/costmodel.json")),
                   Step("spec_main", "task3_specdec.bench_spec", ["--config", C3, "--part", "main"], lambda: spec_done("main", 120, cfg, len(names) + 1)),
                   Step("spec_fixed64", "task3_specdec.bench_spec", ["--config", C3, "--part", "fixed64"],
                        lambda: spec_done("fixed64", cfg["eval"]["fixed64_n_math"], cfg, len(names) + 1)),
                   Step("spec_unmerged", "task3_specdec.bench_spec", ["--config", C3, "--part", "unmerged"],
                        lambda: spec_done("unmerged", cfg["eval"]["unmerged_timing_n"], cfg, 2)),
                   Step("student_eval", "task3_specdec.student_eval", ["--config", C3],
                        lambda: _count("results/task3/student_eval.jsonl") >= 120 * cfg["eval"]["reps"] * (len(names) + 2)),
                   Step("analysis", "task3_specdec.analysis", ["--config", C3], lambda: False, gpu=False)])
    raise ValueError(task)


def _count(p):
    p = repo_path(p)
    return sum(1 for _ in open(p)) if p.exists() else 0


def kv_done():
    return _count("results/task2/kv/per_prompt.jsonl") >= 180 * len(load_yaml(C2)["kv"]["methods"])


def spec_done(part, n_prompts, cfg, n_drafts):
    return _count(f"results/task3/spec/{part}.jsonl") >= n_prompts * n_drafts * len(cfg["eval"]["gammas"]) * cfg["eval"]["reps"] * 2


def call(module, argv):
    return importlib.import_module(module).main(argv)


def pending(task, force=False, only=None):
    for s in steps(task):
        if only and s.name not in only:
            continue
        if not force and s.done and s.done():
            print(f"[skip] {s.name} (done)", flush=True)
            continue
        yield s


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", type=int, required=True, choices=[0, 1, 2, 3])
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", nargs="*")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    if a.list:
        for s in steps(a.task):
            print(f"{'done' if s.done and s.done() else 'todo':5} {s.name:28} {s.module} {' '.join(s.argv)}")
        return
    for s in pending(a.task, a.force, a.only):
        print(f"[step] {s.name}: {s.module} {' '.join(s.args(a.force))}", flush=True)
        call(s.module, s.args(a.force))


if __name__ == "__main__":
    main()
