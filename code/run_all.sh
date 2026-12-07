#!/usr/bin/env bash
# Reproduce every result from downloaded data (run scripts/00_download.py first).
# Usage: bash run_all.sh            (from the code/ directory)
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_ENABLE_MPS_FALLBACK=1
# Guard: retraining is not bit-exact on MPS, so a rerun would silently replace frozen numbers.
if [ -f ../results/summary.json ] && grep -q '"frozen_at": "' ../results/summary.json && [ "${FORCE:-0}" != "1" ]; then
  echo "results/summary.json is FROZEN; rerunning would overwrite it. Move results/ aside or set FORCE=1." >&2
  exit 1
fi
run() { echo; echo "=== $* ==="; uv run python "$@"; }

run scripts/01_build_windows.py          # 10 s windows, story strips, count checks, QA plot
run scripts/02_features.py               # signal-quality features
run scripts/03_train_gbm.py              # B1 LightGBM x 5 seeds + SHAP
run scripts/04_train_nets.py             # M1 FCN, M2 FCN+SQI x 5 seeds + main table
run scripts/04_train_nets.py --crossfit --models fcn_sqi   # OOF scores for the sample-size experiment
run scripts/05_certify.py                # certified triage, validity re-splits, sample size
run scripts/06_external.py               # Challenge 2015 external test + recalibration
run scripts/07_explain.py                # Integrated Gradients, deletion test, one-line reasons
run scripts/08_examples.py               # E1-E5 cards, waffle, night timeline
run scripts/09_summary.py --force        # figures + summary.json + numbers.tex (draft; then --freeze v1 to freeze)
uv run pytest -q
