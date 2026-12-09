"""
Cross-Backbone Verification Runner (Meta-Llama-3.1-8B-Instruct-AWQ-INT4 on vLLM)
TalkHier BTP — Reviewer Requirement 3

Executes strictly leak-free two-stage validation on a second model family:
1. Stage 1 Disjoint Calibration & RL Fit on Llama-3.1-8B-Instruct (artifacts_llama31/)
2. Stage 2 Matched Paired Evaluation (single, talkhier, react, agentverse, proposed)
   across 6 representative domains spanning Reasoning, Knowledge QA, Ad-Tech & Math (N=776 items).
3. Automated Scoring & Statistical Comparison (cross_backbone_llama31_summary.csv & stats).
"""

import argparse
import os
import subprocess
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8005/v1")
    parser.add_argument("--model", type=str, default="hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    print("=== [Llama-3.1-8B Stage 1] Disjoint Calibration & LinUCB Training ===", flush=True)
    subprocess.check_call([
        PY, "experiments/train_calibration_and_rl.py",
        "--base_url", args.base_url,
        "--model", args.model,
        "--workers", str(args.workers),
        "--limit_per_split", "20",
        "--out_dir", "results/calibration_rollouts_llama31",
        "--artifacts_dir", "artifacts_llama31",
        "--metrics_dir", "results/metrics_llama31",
    ], cwd=ROOT_DIR)

    split_plan = [
        ("mmlu", "formal_logic", 126),
        ("mmlu", "moral_scenarios", 150),
        ("wikiqa", "wikiqa", 120),
        ("camera", "camera", 120),
        ("gsm8k", "gsm8k", 130),
        ("math", "math", 130),
    ]
    methods = ["single", "talkhier", "react", "agentverse", "proposed"]

    print("=== [Llama-3.1-8B Stage 2] Matched Paired Benchmark Runs (N=776 x 5 methods) ===", flush=True)
    for meth in methods:
        for ds, dom, lim in split_plan:
            print(f"  -> [Llama-3.1] Running {meth} on {ds}/{dom} (N={lim})...", flush=True)
            subprocess.check_call([
                PY, "experiments/run.py",
                "--model", args.model,
                "--base_url", args.base_url,
                "--dataset", ds,
                "--domain", dom,
                "--method", meth,
                "--limit", str(lim),
                "--workers", str(args.workers),
                "--artifacts_dir", "artifacts_llama31",
                "--output_dir", "results/raw_llama31",
            ], cwd=ROOT_DIR)

    print("=== [Llama-3.1-8B Stage 3] Scoring & Statistical Tests ===", flush=True)
    subprocess.check_call([
        PY, "experiments/score.py",
        "--runs_dir", "results/raw_llama31",
        "--output_dir", "results/metrics_llama31",
    ], cwd=ROOT_DIR)
    subprocess.check_call([
        PY, "experiments/stats.py",
        "--runs_dir", "results/raw_llama31",
        "--output_dir", "results/metrics_llama31",
    ], cwd=ROOT_DIR)
    print("=== LLAMA-3.1-8B CROSS-BACKBONE SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
