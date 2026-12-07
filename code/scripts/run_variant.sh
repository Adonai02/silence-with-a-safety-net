#!/usr/bin/env bash
# Render a side-by-side variant of steps 05-09 into results/variants/<name>/ without touching results/.
#   bash scripts/run_variant.sh rep_certified --rep-rule median_certified
# Extra arguments go to 05_certify.py. Trained models/predictions are shared read-only via symlinks;
# per-variant outputs (ig_test.npz, metrics, figures, examples, summary.json) are written into the variant.
set -euo pipefail
cd "$(dirname "$0")/.."
name="$1"; shift
ROOT="$(cd .. && pwd)"
V="$ROOT/results/variants/$name"
mkdir -p "$V/models" "$V/metrics"
for f in "$ROOT"/results/models/{preds_,oof_,shap_,gbm_,fcn}*; do
  [ -e "$f" ] || continue
  ln -sf "$f" "$V/models/$(basename "$f")"
done
rm -f "$V/models/ig_test.npz"   # never a symlink: 07 writes it
for f in main_table.csv data_counts.json gbm_seeds.json train_log.txt; do
  [ -e "$ROOT/results/metrics/$f" ] && cp "$ROOT/results/metrics/$f" "$V/metrics/"
done
export ALARMTRIAGE_RESULTS="$V" PYTORCH_ENABLE_MPS_FALLBACK=1
uv run python scripts/05_certify.py "$@"
uv run python scripts/06_external.py
uv run python scripts/07_explain.py
uv run python scripts/08_examples.py
uv run python scripts/09_summary.py
echo "variant written to $V"
