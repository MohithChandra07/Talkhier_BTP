#!/usr/bin/env bash
set -euo pipefail

cd /DATA/rishu_2422cs04/talkhier_research
PY="/DATA/rishu_2422cs04/miniconda3/bin/python"
export PYTHONPATH=src
export PYTHONUNBUFFERED=1

WORKERS=${WORKERS:-8}
CFG="configs/gpu_qwen3_8b.yaml"
SEED=0

echo "============================================================"
echo "TalkHier BTP Full Experimental Matrix Starting: $(date)"
echo "Workers: $WORKERS | Config: $CFG"
echo "============================================================"

# Verify vLLM alive
curl -sf http://127.0.0.1:8000/v1/models > /dev/null || {
    echo "[ERROR] vLLM server at http://127.0.0.1:8000/v1 is not responding!"
    exit 1
}

# Verify frozen calibration & RL artifacts exist
for f in reliability_calibrator.json correlation_matrices.json linucb_policy.json dqn_policy.json; do
    if [ ! -f "artifacts/$f" ]; then
        echo "[ERROR] Missing frozen Stage-1 artifact: artifacts/$f"
        exit 1
    fi
done

run_eval() {
    local ds="$1"
    local dom="$2"
    local meth="$3"
    local abl="${4:-A0}"
    local limit_flag=""
    if [ "${5:-}" != "" ]; then
        limit_flag="--limit $5"
    fi
    echo ""
    echo "[RUN $(date '+%Y-%m-%d %H:%M:%S')] dataset=$ds domain=$dom method=$meth ablation=$abl limit=${5:-ALL}"
    "$PY" experiments/run.py \
        --config "$CFG" \
        --dataset "$ds" \
        --domain "$dom" \
        --split test \
        --method "$meth" \
        --ablation "$abl" \
        --seed "$SEED" \
        --workers "$WORKERS" \
        $limit_flag
}

DATASETS=(
    "mmlu formal_logic"
    "mmlu college_physics"
    "mmlu machine_learning"
    "mmlu us_foreign_policy"
    "mmlu moral_scenarios"
    "wikiqa default"
    "camera default"
    "gsm8k default"
    "math default"
)

echo ">>> WAVE 1: Zero-Shot CoT (single), Reproduced TalkHier, Proposed (A0) across ALL 9 FULL Test Splits <<<"
for entry in "${DATASETS[@]}"; do
    read -r ds dom <<< "$entry"
    run_eval "$ds" "$dom" "single" "A0"
    run_eval "$ds" "$dom" "talkhier" "A0"
    run_eval "$ds" "$dom" "proposed" "A0"
done

echo ">>> CHECKPOINT 1 Analytics (single + talkhier + proposed) <<<"
"$PY" experiments/score.py --runs_dir results/raw --output_dir results/metrics
"$PY" experiments/stats.py --runs_dir results/raw --output_dir results/metrics

echo ">>> WAVE 2: SOTA Comparators (self_refine, majority, react, agentverse) across ALL 9 FULL Test Splits <<<"
for meth in self_refine react majority agentverse; do
    for entry in "${DATASETS[@]}"; do
        read -r ds dom <<< "$entry"
        run_eval "$ds" "$dom" "$meth" "A0"
    done
done

echo ">>> CHECKPOINT 2 Analytics (All 7 Matched Methods across All 5 Benchmarks) <<<"
"$PY" experiments/score.py --runs_dir results/raw --output_dir results/metrics
"$PY" experiments/stats.py --runs_dir results/raw --output_dir results/metrics

echo ">>> WAVE 3: Multi-Domain Component-Wise Ablations (A1, A3, A5, A7, A8, A9, A10) <<<"
# Evaluates across 4 distinct domains: MMLU Formal Logic (126 full), MMLU College Physics (102 full),
# WikiQA (243 full), and GSM8K (250 math items paired cleanly with A0)
for abl in A1 A3 A5 A7 A8 A9 A10; do
    run_eval "mmlu" "formal_logic" "proposed" "$abl"
    run_eval "mmlu" "college_physics" "proposed" "$abl"
    run_eval "wikiqa" "default" "proposed" "$abl"
    run_eval "gsm8k" "default" "proposed" "$abl" "250"
done

echo ">>> WAVE 4: Empirical Robustness Stress Suite + Final Scoring + Statistics + All 18 Figures <<<"
"$PY" experiments/robustness.py --runs_dir results/raw --artifacts_dir artifacts --output_dir results/metrics
"$PY" experiments/score.py --runs_dir results/raw --output_dir results/metrics
"$PY" experiments/stats.py --runs_dir results/raw --output_dir results/metrics
"$PY" experiments/plot.py --metrics_dir results/metrics --figures_dir results/figures

echo "============================================================"
echo "TalkHier BTP Full Experimental Matrix COMPLETED: $(date)"
echo "============================================================"
