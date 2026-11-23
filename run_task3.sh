#!/usr/bin/env bash
# Task 3: sampler validation, teacher pool, 4 distillation runs, merge, banks, prefix metrics, benchmarks.
set -euo pipefail
python -m scripts.pipeline --task 3 ${FORCE:+--force} "$@"
python -m scripts.make_figures --task 3
