#!/usr/bin/env bash
set -euo pipefail

DATASET_PATH="artifacts/datasets/dislocation_velocity_privileged.npz"
RUN_DIR="artifacts/runs/privileged_v1"

# Generate labels consistent with:
# v = W_ext * (s_target * tau_ext) + W_inner * tau_inner_tilde
python main.py generate \
  --num-samples 400000 \
  --image-order 3 \
  --velocity-mode legacy \
  --transparent-max-rows 50000 \
  --output "${DATASET_PATH}"

# Train the new multipole + near-field privileged-skip model.
python main.py train-privileged \
  --config configs/privileged_config.json \
  --dataset-path "${DATASET_PATH}" \
  --output-dir "${RUN_DIR}"

# Evaluate the best checkpoint and export per-sample predictions.
python main.py evaluate-privileged \
  --dataset-path "${DATASET_PATH}" \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --output-dir "${RUN_DIR}" \
  --batch-size 16384 \
  --num-workers 0 \
  --device cuda

# Export prediction figures, residual diagnostics, contribution plots,
# training curves, selected case comparisons, and two-dislocation field maps.
python main.py analyze-privileged \
  --run-dir "${RUN_DIR}" \
  --dataset-path "${DATASET_PATH}" \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --batch-size 16384 \
  --num-workers 0 \
  --field-grid 181 \
  --plot-dpi 360 \
  --quiver-stride 12 \
  --font-family "Microsoft YaHei" \
  --top-k 32

# Re-export the compact horizontal feature-importance chart from the best checkpoint.
python main.py importance-privileged \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --output-dir "${RUN_DIR}" \
  --dataset-path "${DATASET_PATH}" \
  --device cuda \
  --batch-size 16384 \
  --num-workers 0 \
  --top-k 32

# Distill the trained neural internal-stress probe into an explicit sparse
# evolution equation dx_i/dt = v_i.
python main.py derive-equation \
  --run-dir "${RUN_DIR}" \
  --dataset-path "${DATASET_PATH}" \
  --checkpoint "${RUN_DIR}/best_model.pt" \
  --device cuda \
  --batch-size 16384 \
  --num-workers 0 \
  --top-k 16 \
  --max-samples 80000 \
  --fit-method ridge_screen \
  --distill-target model \
  --min-nonzero 5 \
  --max-nonzero 64 \
  --plot-dpi 300 \
  --symbolic-library geometric \
  --basis-neighbor-ranks 2 \
  --basis-angular-order 4 \
  --basis-rbf-dim 16
