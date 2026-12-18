#!/bin/bash
# scripts/run_all.sh — Orchestrate B's full workflow (smoke → Stage A → B → D+E+E+ → bench → figures)
# PLAN_v4 §10: timeline, GPU freeze 19/10
# Run on Kaggle GPU kernel after attaching pv-split-v2 + class_mapping.csv + pd pool

set -euo pipefail

# ── CONFIG ────────────────────────────────────────────────
PV_ROOT="/kaggle/input/plantvillage-dataset/color"
SPLIT_CSV="/kaggle/input/pv-split-v2/pv_split.csv"
CLASS_MAP="/kaggle/input/class_mapping.csv"
PD_POOL="/kaggle/input/pd_pool_split.csv"
PD_ROOT="/kaggle/input/plantdoc-dataset"

SEEDS="0,1,2"
OUT_BASE="."
RESULTS_CSV="${OUT_BASE}/results.csv"

echo "=== B_person workflow | $(date) ==="

# ── SMOKE TEST (Phase 0, before 27/09) ────────────────────
echo "\n--- Smoke test ---"
python scripts/smoke_test.py \
  --pv-root "$PV_ROOT" \
  --pv-split "$SPLIT_CSV" \
  --class-mapping "$CLASS_MAP" \
  --config configs/S0_baseline.yaml

# ── STAGE A: SCREENING (27/09 – 03/10) ───────────────────
echo "\n=== STAGE A: Screening (4 configs x seed 0) ==="
for CFG in configs/S0_baseline.yaml configs/S1_basic_aug.yaml \
           configs/S2_cutmix.yaml configs/S3_field_aug.yaml; do
  echo "Running: $CFG (seed 0)"
  python scripts/train_source.py \
    --config "$CFG" --seed 0 \
    --split-csv "$SPLIT_CSV" --root "$PV_ROOT"
done
echo "\nCheck results.csv for PV-val macro-F1 | Apply survival rule: drop if < baseline - 2 pts"

# ── STAGE B: CONFIRMATION (04–11/10) ──────────────────────
# Uncomment after Stage A survivor list is decided (keep ≤2 survivors + baseline)
echo "\n=== STAGE B: Confirmation (baseline + survivor x seed 1,2) ==="
# for SEED in 1 2; do
#   python scripts/train_source.py --config configs/S0_baseline.yaml --seed $SEED \
#     --split-csv "$SPLIT_CSV" --root "$PV_ROOT"
#   python scripts/train_source.py --config configs/S<survivor>.yaml --seed $SEED \
#     --split-csv "$SPLIT_CSV" --root "$PV_ROOT"
# done
# >>> After Stage B: send best checkpoints to A for PD-test eval (≤3 unlocks) <<<

# ── STAGE D: FULL FINE-TUNE (12–19/10) ────────────────────
echo "\n=== STAGE D: Full fine-tune (6 budgets x 3 seeds = 18 runs) ==="
BUDGETS="27 54 108 216 432 864"
# for SEED in 0 1 2; do
#   for BUDGET in $BUDGETS; do
#     python scripts/train_source.py \
#       --config configs/S0_baseline.yaml --seed $SEED \
#       --epochs 3 --split-csv "$PD_POOL" --root "$PD_ROOT" \
#       --batch-size 16 --out-dir checkpoints/ft_budget_${BUDGET}
#   done
# done

# ── STAGE E: CNN FEATURES (zero-GPU after forward) ────────
echo "\n=== STAGE E: Extract CNN features (PD-fit + PD-val) ==="
# python scripts/extract_features.py \
#   --backbone cnn --checkpoint <best_checkpoint.pt> \
#   --pv-root "$PV_ROOT" --pv-split "$SPLIT_CSV" \
#   --pd-pool "$PD_POOL" --splits val --out features/

# ── STAGE E+: FOUNDATION FEATURES + BN ADAPT ──────────────
echo "\n=== STAGE E+: DINOv2 features + BN adaptation ==="
# python scripts/extract_features.py --backbone dinov2 \
#   --pv-root "$PV_ROOT" --pv-split "$SPLIT_CSV" \
#   --pd-pool "$PD_POOL" --out features/
#
# python scripts/bn_adapt.py \
#   --checkpoint <best_checkpoint.pt> \
#   --pd-fit-manifest "$PD_POOL" --pd-root "$PD_ROOT" \
#   --out checkpoints/bn_adapt.pt

# ── STAGE E: LEARNING CURVE (CPU) ─────────────────────────
echo "\n=== STAGE E/E+: Learning curve (CPU, 240 fits) ==="
# python scripts/probe_curve.py \
#   --features-dir features/ --backbone cnn \
#   --out-budget-csv results/budget_curve_cnn.csv
# python scripts/probe_curve.py \
#   --features-dir features/ --backbone dinov2 \
#   --out-budget-csv results/budget_curve_dinov2.csv

# ── LATENCY BENCH ─────────────────────────────────────────
echo "\n=== Bench latency (CPU x3 repeats) ==="
# python scripts/bench_latency.py \
#   --checkpoint <best_checkpoint.pt> --arch resnet18 --repeat 3
# python scripts/bench_latency.py --arch efficientnet_b0 --repeat 3
# python scripts/bench_latency.py --arch mobilenetv3_small --repeat 3

# ── FIGURES ────────────────────────────────────────────────
echo "\n=== Figures ==="
# python scripts/make_figures.py --results "$RESULTS_CSV" \
#   --budget-curve results/budget_curve_cnn.csv --out figures/

echo "\n=== Done | $(date) ==="
