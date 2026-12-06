#!/usr/bin/env bash
# ==============================================================================
# TalkHier BTP: MATH Benchmark Runner (100 items)
# ==============================================================================
set -e

CONFIG="configs/gpu_qwen3_8b.yaml"

echo "=============================================================================="
echo "TALKHIER BTP: MATH BENCHMARK (100 ITEMS)"
echo "Start Time: $(date)"
echo "=============================================================================="

# 1. Proposed Framework
python -m experiments.run --config "$CONFIG" --dataset math --method proposed --limit 100

# 2. Baseline TalkHier
python -m experiments.run --config "$CONFIG" --dataset math --method talkhier --limit 100

# 3. Rescore & Replot
python -m experiments.score --runs_dir results/raw --output_dir results/metrics
python -m experiments.plot --metrics_dir results/metrics --figures_dir results/figures

echo "=============================================================================="
echo "MATH BENCHMARK COMPLETED SUCCESSFULLY: $(date)"
echo "=============================================================================="
