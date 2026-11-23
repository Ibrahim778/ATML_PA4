#!/usr/bin/env bash
# Task 1: compression. Steps whose outputs exist are skipped; FORCE=1 reruns everything.
# Order: sensitivity -> dev-split allocation selection -> every condition -> analysis.
set -euo pipefail
python -m scripts.pipeline --task 1 ${FORCE:+--force} "$@"
python -m scripts.make_figures --task 1
