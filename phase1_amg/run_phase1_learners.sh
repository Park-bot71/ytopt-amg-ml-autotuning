#!/bin/bash
# Phase 1 AMG 4-Learner Comparison: runs ET, GBRT, and DUMMY sequentially
# with the EXACT same protocol as search_rf (max_evals=40, ni=8, kappa=1.96, seed=1234, repeats=3).
# Runs strictly sequentially (1 AMG binary at a time) to avoid 20-core CPU oversubscription.
# Safe to re-run: skips any learner whose results.csv already has >= 41 lines.

set -euo pipefail

PROJ="$HOME/BT2024121/proj"
source "$PROJ/miniforge3/etc/profile.d/conda.sh"
export PYTHONNOUSERSITE=1
conda activate ytune

MAX_EVALS=40
NI=8
KAPPA=1.96
SEED=1234
REPEATS=3
GRID_N=100

echo "=== PHASE 1 AMG 4-LEARNER SWEEP START: $(date) ==="
uptime

for LRN in RF ET GBRT DUMMY; do
  LRN_LOW=$(echo "$LRN" | tr '[:upper:]' '[:lower:]')
  OUT_DIR="$PROJ/phase1_amg/search_${LRN_LOW}"
  CSV_FILE="$OUT_DIR/results.csv"
  LOG_FILE="$PROJ/logs/phase1_search_${LRN_LOW}.log"

  if [ -f "$CSV_FILE" ] && [ "$(wc -l < "$CSV_FILE")" -ge $((MAX_EVALS + 1)) ]; then
    echo "  [skip] $LRN already complete ($(wc -l < "$CSV_FILE") lines in $CSV_FILE)"
    continue
  fi

  echo ""
  echo "=== LAUNCHING AMG LEARNER: $LRN ($(date)) ==="
  mkdir -p "$OUT_DIR"
  (
    cd "$OUT_DIR"
    python "$PROJ/phase1_amg/run_amg_ytopt.py" \
      --learner "$LRN" \
      --max-evals "$MAX_EVALS" \
      --ni "$NI" \
      --kappa "$KAPPA" \
      --seed "$SEED" \
      --repeats "$REPEATS" \
      --grid-n "$GRID_N" \
      --amg-build-dir "$PROJ/phase1_amg/amg_build" \
      --out-dir "$OUT_DIR"
  ) > "$LOG_FILE" 2>&1

  echo "=== FINISHED AMG LEARNER: $LRN ($(date)) ==="
  uptime
  grep '^Best valid' "$LOG_FILE" || tail -n 3 "$LOG_FILE"
done

echo ""
echo "=== RUNNING 5-ROUND INTERLEAVED CONFIRMATION FOR ALL 4 AMG LEARNERS ==="
python "$PROJ/phase1_amg/confirm_amg_learners.py" \
  --phase1-dir "$PROJ/phase1_amg" \
  --amg-build-dir "$PROJ/phase1_amg/amg_build" \
  --out-dir "$PROJ/phase1_amg/confirm_all" \
  --grid-n "$GRID_N" \
  --repeats 5 | tee "$PROJ/logs/phase1_confirm_all.log"

echo ""
echo "=== RUNNING CROSS-DOMAIN ANALYSIS & GENERATING FIGURES ==="
python "$PROJ/phase1_amg/analyze_cross_domain.py" --proj-dir "$PROJ" | tee "$PROJ/logs/cross_domain_analysis.log"

ls -lh "$PROJ/figures"
echo "=== PHASE 1 AMG 4-LEARNER SWEEP + CONFIRMATION + CROSS-DOMAIN COMPLETE: $(date) ==="
