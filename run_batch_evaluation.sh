#!/usr/bin/env bash
# ==============================================================================
# TalkHier BTP: Full Benchmark Matrix & Component Ablation Batch Runner
# Compliant with IEEE Transactions on Artificial Intelligence Guidelines
# Hardware: NVIDIA GPU (vLLM on port 8000)
# ==============================================================================

set -e

CONFIG="configs/gpu_qwen3_8b.yaml"
OUTPUT_DIR="results/raw"
METRICS_DIR="results/metrics"
FIGURES_DIR="results/figures"

echo "=============================================================================="
echo "TALKHIER BTP: AUTOMATED FULL BENCHMARK BATCH RUNNER"
echo "Start Time: $(date)"
echo "Config    : $CONFIG"
echo "=============================================================================="

# 0. Healthcheck vLLM
echo "[Check] Verifying vLLM inference server on port 8000..."
if ! curl -s http://127.0.0.1:8000/v1/models > /dev/null; then
    echo "ERROR: vLLM server is not responding on http://127.0.0.1:8000/v1"
    echo "Please ensure vLLM is running before starting the batch runner."
    exit 1
fi
echo "[Check] vLLM server is active and responding!"

# 1. MMLU Five Core Domains (Table I & Dossier Section 05)
DOMAINS=("formal_logic" "college_physics" "machine_learning" "moral_scenarios" "us_foreign_policy")

for domain in "${DOMAINS[@]}"; do
    echo ""
    echo "------------------------------------------------------------------------------"
    echo "Running MMLU Domain: $domain (Proposed vs Baseline TalkHier)"
    echo "------------------------------------------------------------------------------"
    
    LIMIT_ARG=""
    if [ "$domain" = "moral_scenarios" ]; then
        LIMIT_ARG="--limit 100"
    fi

    # Proposed Framework
    python -m experiments.run --config "$CONFIG" --dataset mmlu --domain "$domain" --method proposed $LIMIT_ARG
    
    # Baseline TalkHier (matched backbone)
    python -m experiments.run --config "$CONFIG" --dataset mmlu --domain "$domain" --method talkhier $LIMIT_ARG
done

# 2. Key Component Ablations on Formal Logic (Dossier Section 13)
ABLATIONS=("A1" "A3" "A5" "A7")

for abl in "${ABLATIONS[@]}"; do
    echo ""
    echo "------------------------------------------------------------------------------"
    echo "Running Component Ablation: $abl on Formal Logic"
    echo "------------------------------------------------------------------------------"
    python -m experiments.run --config "$CONFIG" --dataset mmlu --domain formal_logic --method proposed --ablation "$abl"
done

# 3. Multi-Step Math Reasoning (GSM8K)
echo ""
echo "------------------------------------------------------------------------------"
echo "Running GSM8K Multi-Step Math Reasoning (limit 100)"
echo "------------------------------------------------------------------------------"
python -m experiments.run --config "$CONFIG" --dataset gsm8k --method proposed --limit 100
python -m experiments.run --config "$CONFIG" --dataset gsm8k --method talkhier --limit 100

# 4. Open-Domain Question Answering (WikiQA)
echo ""
echo "------------------------------------------------------------------------------"
echo "Running WikiQA Open-Domain QA (limit 100)"
echo "------------------------------------------------------------------------------"
python -m experiments.run --config "$CONFIG" --dataset wikiqa --method proposed --limit 100
python -m experiments.run --config "$CONFIG" --dataset wikiqa --method talkhier --limit 100

# 5. Score all runs & compute metrics
echo ""
echo "=============================================================================="
echo "SCORING ALL BENCHMARK RUNS"
echo "=============================================================================="
python -m experiments.score --runs_dir "$OUTPUT_DIR" --output_dir "$METRICS_DIR"

# 6. Generate all 18 publication figures
echo ""
echo "=============================================================================="
echo "STRICT FIGURE CREATION GATE: GENERATING FIG 01 - FIG 18"
echo "=============================================================================="
python -m experiments.plot --metrics_dir "$METRICS_DIR" --figures_dir "$FIGURES_DIR"

echo ""
echo "=============================================================================="
echo "ALL BATCH EXPERIMENTS COMPLETED SUCCESSFULLY!"
echo "End Time: $(date)"
echo "Metrics summary: $METRICS_DIR/summary_table.csv"
echo "Figures saved  : $FIGURES_DIR/"
echo "=============================================================================="
