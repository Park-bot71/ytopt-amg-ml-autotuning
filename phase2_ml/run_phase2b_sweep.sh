#!/bin/bash
# Phase 2B Controlled Search-Learner Comparison (Option A: 4 learners x 3 seeds x 35 evals = 420 trials)
# Runs 4 single-core learners concurrently per seed (uses 4 of 20 cores, 100% deterministic val_acc).
# Safe to re-run: automatically skips any (learner, seed) with a complete 35-eval results.csv.

set -euo pipefail

PROJ="$HOME/BT2024121/proj"
source "$PROJ/miniforge3/etc/profile.d/conda.sh"
export PYTHONNOUSERSITE=1
conda activate ytune

# Strictly 1 thread per process so 4 parallel learners use 4 of 20 cores with zero contention
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

MAX_EVALS=35
NI=8
MAX_ITER=20
DATA_NPZ="$PROJ/phase2_ml/data/fashion_mnist_splits.npz"
cd "$PROJ/phase2_ml"

echo "=== PHASE 2B SWEEP START: $(date) ==="
uptime

for SEED in 101 202 303; do
  echo ""
  echo "=== SEED $SEED START: $(date) ==="
  PIDS=()
  for LRN in RF ET GBRT DUMMY; do
    LRN_LOW=$(echo "$LRN" | tr '[:upper:]' '[:lower:]')
    OUT_DIR="$PROJ/phase2_ml/learners/${LRN_LOW}/seed_${SEED}"
    CSV_FILE="$OUT_DIR/results.csv"
    LOG_FILE="$PROJ/logs/phase2b_${LRN_LOW}_s${SEED}.log"

    if [ -f "$CSV_FILE" ] && [ "$(wc -l < "$CSV_FILE")" -ge $((MAX_EVALS + 1)) ]; then
      echo "  [skip] $LRN seed=$SEED already complete ($(wc -l < "$CSV_FILE") lines)"
      continue
    fi

    echo "  [launch] $LRN seed=$SEED -> $LOG_FILE"
    mkdir -p "$OUT_DIR"
    (
      cd "$OUT_DIR"
      python "$PROJ/phase2_ml/run_ml_ytopt.py" \
        --mode hpo \
        --learner "$LRN" \
        --max-evals "$MAX_EVALS" \
        --ni "$NI" \
        --kappa 1.96 \
        --seed "$SEED" \
        --train-seed 42 \
        --max-iter "$MAX_ITER" \
        --cpu-threads 1 \
        --data-npz "$DATA_NPZ" \
        --out-dir "$OUT_DIR"
    ) > "$LOG_FILE" 2>&1 &
    PIDS+=($!)
  done

  if [ ${#PIDS[@]} -gt 0 ]; then
    for PID in "${PIDS[@]}"; do
      wait "$PID"
    done
  fi

  echo "=== SEED $SEED COMPLETE: $(date) ==="
  uptime
  for LRN in rf et gbrt dummy; do
    LOG_FILE="$PROJ/logs/phase2b_${LRN}_s${SEED}.log"
    echo "  [$LRN s$SEED] $(grep '^Best valid' "$LOG_FILE" || echo 'check log')"
  done
done

echo ""
echo "=== RUNNING 5-SEED UNTOUCHED TEST-SET CONFIRMATION: $(date) ==="
python confirm_ml.py \
  --learners-dir "$PROJ/phase2_ml/learners" \
  --data-npz "$DATA_NPZ" \
  --out-dir "$PROJ/phase2_ml/confirm" \
  --cpu-threads 1 \
  --max-iter "$MAX_ITER" | tee "$PROJ/logs/phase2b_confirm.log"

echo ""
echo "=== GENERATING ALL PHASE 2 FIGURES: $(date) ==="
python plot_ml.py \
  --phase2-dir "$PROJ/phase2_ml" \
  --fig-dir "$PROJ/figures"

ls -lh "$PROJ/figures"
echo "=== PHASE 2B SWEEP + CONFIRMATION + PLOTS COMPLETE: $(date) ==="
