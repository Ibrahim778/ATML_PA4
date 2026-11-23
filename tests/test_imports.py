"""Every module imports (catches syntax / import errors in scripts that the unit tests do not exercise)."""
import importlib

import pytest

MODULES = [
    "common.io", "common.runtime", "common.stats",
    "scripts.fetch_data", "scripts.record_env", "scripts.pipeline", "scripts.make_figures",
    "task1_compress.evaluate", "task1_compress.calib", "task1_compress.compress", "task1_compress.apply",
    "task1_compress.sensitivity", "task1_compress.allocate", "task1_compress.resources", "task1_compress.run",
    "task1_compress.analysis",
    "task2_attention.ops", "task2_attention.bench_ops", "task2_attention.mqar_model", "task2_attention.mqar_train",
    "task2_attention.mqar_bench", "task2_attention.kv_cache", "task2_attention.kv_eval", "task2_attention.kv_bench",
    "task2_attention.analysis",
    "task3_specdec.data", "task3_specdec.sampler", "task3_specdec.validate", "task3_specdec.distill",
    "task3_specdec.merge", "task3_specdec.banks", "task3_specdec.prefix_metrics", "task3_specdec.bench_spec",
    "task3_specdec.student_eval", "task3_specdec.analysis",
]


@pytest.mark.parametrize("name", MODULES)
def test_import(name):
    importlib.import_module(name)


def test_pipeline_steps_build():
    from scripts.pipeline import steps
    for t in (0, 1, 2, 3):
        assert steps(t)


def test_allocation_rule():
    from task1_compress.allocate import linear_alloc
    s = linear_alloc([0.1, 0.5, 0.9, 0.3], 0.5, 0.1, 0.1, 0.85)
    assert abs(sum(s) / 4 - 0.5) < 1e-12 and s[0] > s[2]
    s = linear_alloc(list(range(28)), 0.75, 0.12, 0.10, 0.85)
    assert max(s) <= 0.85 + 1e-12 and abs(sum(s) / 28 - 0.75) < 1e-9


def test_break_even():
    from task3_specdec.analysis import break_even, predicted_speedup
    a = break_even(4, 0.3, 1.1)
    assert a is not None and abs(predicted_speedup(a, 4, 0.3, 1.1) - 1) < 1e-6
    assert break_even(4, 2.0, 1.5) is None
