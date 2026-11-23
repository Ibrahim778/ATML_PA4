#!/usr/bin/env bash
# Task 2: attention operators, MQAR (14 runs x 3 seeds + test-time controls), KV-cache compression.
set -euo pipefail
python -m scripts.pipeline --task 2 ${FORCE:+--force} "$@"
python -m scripts.make_figures --task 2
