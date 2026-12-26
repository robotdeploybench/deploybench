#!/usr/bin/env bash
# Run from the checkout root. Keep one renderer on the GPU and parallelize seeds.
# To check progress from a second shell, redirect this run to a fresh log and use
# python tools/validation/wait_for_log.py runs/collect.log --contains "Verified box_packing," --timeout 600
# A milestone covers one task. Check the script exit status for the entire collection.
set -euo pipefail
export MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
out=${OUT:-runs/expert-v1-parallel}
workers=${WORKERS:-2}
python=${PYTHON:-.venv-expert/bin/python}
tasks=("$@")
if (( ! ${#tasks[@]} )); then
    tasks=(box_folding_jig box_folding box_packing screw_sorting camshaft artichoke)
fi
for task in "${tasks[@]}"; do
    "$python" -m deploybench.cli demos collect "$task" --backend mujoco --renderer mujoco \
        --workers "$workers" --devices 0 --fps 30 --hours "${HOURS:-10}" --out "$out"
    "$python" -m deploybench.cli demos verify "$task" --out "$out"
    "$python" - "$out/$task/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text())
if not summary["target_met"]:
    raise SystemExit(f"Target missed for {summary['task']}")
print(f"Verified {summary['task']}, {summary['episodes']} episodes, {summary['hours']:.4f} hours")
PY
done
