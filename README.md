# TalkHier BTP: Reliability-Calibrated, Correlation-Aware, Order-Robust & RL-Adaptive Hierarchical Multi-Agent Reasoning

<div align="center">

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Test Suite](https://img.shields.io/badge/Pytest-92%20passed-brightgreen?logo=pytest&logoColor=white)](./results/test_suite_log.txt)
[![Backbone](https://img.shields.io/badge/Backbones-Qwen2.5--7B%20%26%20Llama--3.1--8B%20(vLLM)-purple)](./configs/gpu_qwen3_8b.yaml)
[![Evaluation](https://img.shields.io/badge/Benchmarks-4%2C269%20Full%20Test%20Items%20(5%20Datasets)-orange)](#-3-benchmark-suite--track-a-vs-track-b-protocol)
[![Pooled Accuracy](https://img.shields.io/badge/Pooled%20Micro-71.94%25%20(%2B3.72pp%20vs%20TalkHier)-success)](#-4-main-results-matched-qwen25-7b-instruct)
[![Harmful Revisions](https://img.shields.io/badge/Harmful%20Revisions-0%20%2F%204%2C269%20(0.00%25)-brightgreen)](#-4-main-results-matched-qwen25-7b-instruct)
[![Base Paper](https://img.shields.io/badge/Base%20Paper-arXiv%3A2502.11098-red?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2502.11098)
[![License](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey)](./LICENSE)

**A Leak-Free Multi-Agent Reasoning Framework Eliminating Harmful Revisions via Platt Reliability Calibration, Ledoit-Wolf Correlation Discounting, Canonical Set Aggregation, and Contextual Bandit Control**

*Bachelor Thesis Project (BTP) — Mohith Chandra Gugulothu (`2403CS04`, [@MohithChandra07](https://github.com/MohithChandra07)) & Aashish Devatiya (`2403CS03`)*  
*GitHub: [https://github.com/MohithChandra07/Talkhier_BTP](https://github.com/MohithChandra07/Talkhier_BTP) · Final Write-Ups: [2-Page Research PDF](./results/TalkHier_BTP_2Page_Project_Writeup.pdf) | [12-Page Technical Report PDF](./results/TalkHier_BTP_Final_Technical_Report.pdf)*

</div>

---

## Table of Contents
- [1. Overview & Key Contributions](#1-overview--key-contributions)
- [2. Architecture Overview](#2-architecture-overview)
- [3. Benchmark Suite & Track A vs. Track B Protocol](#3-benchmark-suite--track-a-vs-track-b-protocol)
- [4. Main Results (Matched `Qwen/Qwen2.5-7B-Instruct`)](#4-main-results-matched-qwen25-7b-instruct)
- [5. Multi-Domain Component Ablations & RL Diagnostics](#5-multi-domain-component-ablations--rl-diagnostics)
- [6. Robustness & Statistical Rigor](#6-robustness--statistical-rigor)
- [7. Repository Layout](#7-repository-layout)
- [8. Reproduction & Execution Guide](#8-reproduction--execution-guide)
- [9. Technical Reports, PRD & Interactive PM Dashboard](#9-technical-reports-prd--interactive-pm-dashboard)

---

## 1. Overview & Key Contributions

Hierarchical multi-agent LLM refinement systems—such as Sony AI's **TalkHier** ([Wang et al., arXiv:2502.11098 / IEEE TAI 2026](https://arxiv.org/abs/2502.11098))—combine solver, evaluator, and revisor agents. However, when scaled to open-weight 7B models across diverse reasoning benchmarks, naive critique-and-revise pipelines suffer from four failure modes:

1. **Overconfident, Uncalibrated Evaluators:** Raw `0–10` evaluator scores misrepresent empirical accuracy ($\text{ECE} = 0.0454$ on Stage-1 calibration rollouts, reaching $0.3046$ on Moral Scenarios).
2. **Correlated Evaluator Echo Chambers:** Parallel LLM evaluators share errors ($\bar{\rho} \in [0.60, 0.90]$ across domains), shrinking $K = 4\text{–}5$ nominal voters down to **$N_{\text{eff}} = 1.08\text{–}1.43$** effective independent voters.
3. **Order & Verbosity Sway:** Serializing evaluator critiques in a prompt exposes revisors/supervisors to ordering permutations (`5.56%` live flip rate, `10/180`), position bias (`35%–40%` adversarial sway), and verbosity bias (`30%–65%` sway).
4. **Harmful Revisions ($C \to W$):** Blindly revising on uncalibrated peer pressure overwrites correct initial candidates $A_0$ (**`174` harmful revisions (`4.08%`)** in Reproduced TalkHier; **`261` (`6.11%`)** in AgentVerse).

### What This Framework Solves (Zero Test Leakage)
All calibration models, covariance/correlation matrices $\Sigma$, and reinforcement learning policies are fitted **strictly on 267 disjoint `validation`/`dev`/`train` items** (`artifacts/*.json`), frozen prior to test evaluation, and deployed read-only across **4,269 full test items**:
- **Platt Reliability Calibration (`EvaluatorReliabilityManager`):** Reduces out-of-fold ECE by **-65.4%** (`0.0454 -> 0.0157`) and boosts top-20% selective prediction accuracy to **98.11%**.
- **Ledoit-Wolf Error-Correlation Discounting (`correlation.py`):** Discounts redundant peers using domain-specific correlation matrices $\Sigma$, enabling **100% (179/179)** recovery when 3 correlated noisy voters contradict 1 calibrated specialist.
- **Order-Robust Canonical Set Aggregation (`OrderRobustAggregator`):** Aggregates canonical `EvaluatorEvidence` dictionaries over sets rather than serialized prose, guaranteeing **0.00% permutation flip rate** (`0/3,600` trials) and **0.00% position/verbosity bias sway**.
- **Contextual Bandit RL Controller (`LinUCBPolicy`) + Deterministic Domain Verifiers (`verifiers.py`):** Dynamically chooses among `ACCEPT`, `REVISE`, `VERIFY_MORE` (CAMERA Japanese weighted-char/JSON checks, SymPy math equation checks, SymPy SAT & Top-2 cross-examination), and `SUPPRESS` (outlier pruning), achieving **0 / 4,269 harmful revisions (`0.00%`)** and **`+3.72 pp` over Reproduced TalkHier ($p < 10^{-6}$)** while using **21.6% fewer tokens**.

---

## 2. Architecture Overview

```mermaid
flowchart TD
    Q["Task Input (MMLU / WikiQA / CAMERA / GSM8K / MATH-500)"] --> GEN["Generator Agent (Task-Aware CoT, A0)"]
    GEN --> EVAL["Parallel Domain Evaluators (K = 4 to 5 Specialized Roles)"]
    EVAL --> CAL["Platt Reliability Calibration & Choice-Contradiction Guard"]
    CAL --> CORR["Domain Error Correlation Matrix (Sigma) & Redundancy Discounting"]
    CORR --> AGG["Order-Robust Canonical Set Aggregator (7D State + Disagreement Index)"]
    AGG --> GATE{"Unanimous Low-Disagreement Gate (disag < 0.18, score >= 7.0, non-CAMERA)?"}
    GATE -- "Yes" --> END0["ACCEPT A0 (Fast Path)"]
    GATE -- "No" --> RL["Frozen LinUCB Controller (alpha = 0.0)"]
    RL -- "0: ACCEPT" --> END1["Return Current Candidate"]
    RL -- "1: REVISE" --> REV["Guarded Revisor (Calibrated Weighted Votes + Critiques)"]
    RL -- "2: VERIFY_MORE" --> VER["Domain Verifier (CAMERA CCV / SymPy Math / SAT / Top-2)"]
    RL -- "3: SUPPRESS" --> SUP["Outlier Pruner -> Re-aggregate"]
    VER -- "Deterministic Failure" --> REV
    VER -- "Deterministic Pass" --> END2["Return Verified Answer"]
    VER -- "Probabilistic LLM Check" --> AGG
    SUP --> AGG
    REV --> EVAL
```

---

## 3. Benchmark Suite & Track A vs. Track B Protocol

To prevent cross-model conflation, we strictly separate published proprietary **GPT-4o** TalkHier numbers (**Track A**) from controlled matched evaluations on open-weight **`Qwen/Qwen2.5-7B-Instruct`** (**Track B**, `T=0.0`, `max_tokens=2048`, `max_rounds=3`):

| Track | Backbone Model | Protocol | Scope & Comparability |
| :--- | :--- | :--- | :--- |
| **Track A (Base Paper Literature)** | Proprietary `GPT-4o` (Wang et al., IEEE TAI 2026) | `GPT-4o` proprietary API, `36K–65K` tok/item (`88.38%` MMLU macro; WikiQA `0.3461 R1 / 0.2807 RL`; CAMERA `0.04 BLEU-4 / 0.20 R1`) | External proprietary reference only (different backbone & token budget). |
| **Track B (Ours — Matched Open-Weight)** | `Qwen/Qwen2.5-7B-Instruct` via `vLLM` | Identical items, `T=0.0` decoding, shared domain evaluators & exact `vLLM` token accounting across all **7 comparators** & **8 ablations** | Direct apples-to-apples paired statistical evaluation (`10,000`-resample bootstrap CI + McNemar's test). |

### Full Test Splits Evaluated (`4,269` Total Items Across 5 Benchmarks)
- **MMLU (`1,335` items across 5 reasoning domains):** `formal_logic` (`126`), `college_physics` (`102`), `machine_learning` (`112`), `us_foreign_policy` (`100`), `moral_scenarios` (`895`).
- **WikiQA (`243` positive QA items / `6,165` pairs):** Multiple-choice answer selection + English ROUGE-1/2/L against reference answers.
- **CAMERA (`872` items, `cyberagent/camera` `without-lp-images`):** Japanese search ad headline ($\le 30$ weighted chars) & description ($\le 90$ weighted chars) generation, scored with strict constraint pass rate, CCV%, CJK character-level BLEU-4 / ROUGE-1 / ROUGE-L, and keyword coverage.
- **GSM8K (`1,319` items):** Grade-school mathematical reasoning scored via exact numeric extraction.
- **MATH-500 (`500` items, `HuggingFaceH4/MATH-500`):** Competition math scored via SymPy symbolic/LaTeX equivalence.

---

## 4. Main Results (Matched `Qwen/Qwen2.5-7B-Instruct`)

### Pooled Performance, Efficiency & Paired Significance (`N = 4,269`)
From [`results/metrics/efficiency_summary.csv`](./results/metrics/efficiency_summary.csv) and [`results/metrics/statistical_tests.csv`](./results/metrics/statistical_tests.csv):

| Method | Items | Micro Acc (%) | Macro Acc (%) | Helpful (`W→C`) | Harmful (`C→W`) | Mean Tokens / Item | LLM Calls | Latency (s) | Paired $\Delta$ (`Proposed − Base`, 95% CI) | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed` (Ours)** | **4,269** | **71.94%** | **71.32%** | 112 (`2.62%`) | **0 (`0.00%`)** | 3,714.7 | 5.83 | 19.21s | — | — |
| `talkhier` (Repro.) | 4,269 | 68.21% | 68.51% | 133 (`3.12%`) | 174 (`4.08%`) | 4,739.7 | 7.08 | 25.28s | **+3.72 pp** `[+2.67, +4.78]` | **`< 1e-6`** |
| `single` (Zero-Shot CoT) | 4,269 | 69.27% | 70.19% | 0 (`0.00%`) | 0 (`0.00%`) | 501.2 | 1.00 | 11.27s | **+2.67 pp** `[+1.85, +3.51]` | **`< 1e-6`** |
| `self_refine` | 4,269 | 69.13% | 70.44% | 12 (`0.28%`) | 12 (`0.28%`) | 1,217.3 | 2.03 | 18.26s | **+2.81 pp** `[+1.99, +3.63]` | **`< 1e-6`** |
| `majority` (5× Voters) | 4,269 | 69.57% | 70.01% | 118 (`2.76%`) | 88 (`2.06%`) | 2,527.4 | 5.00 | 20.57s | **+2.37 pp** `[+1.55, +3.21]` | **`< 1e-6`** |
| `agentverse` | 4,269 | 70.02% | 67.72% | 312 (`7.31%`) | 261 (`6.11%`) | 4,140.0 | 5.00 | 46.87s | **+1.92 pp** `[+0.80, +3.02]` | **`0.00065`** |
| `react`* (`N=4,258`) | 4,258* | 73.74% | 69.79% | 321 (`7.54%`) | 155 (`3.64%`) | 2,419.0 | 3.62 | 20.95s | -1.83 pp `[-2.84, -0.87]` | `0.000361` |

*\*11 out of 872 CAMERA items exceeded vLLM `max_model_len=4096` (`4,097` input tokens) under `react`'s prompt and are excluded from `react`'s paired row. While `react` excels on CAMERA (`80.60%` vs `67.32%`), **Proposed achieves the highest pooled macro accuracy (`71.32%`), `0` harmful revisions (vs `155` for `react`), and outperforms `react` on 6 of the remaining 8 tasks (`+10.71 pp` on ML $p=0.0169$, `+6.86 pp` on College Physics, `+5.56 pp` on Formal Logic, `+1.65 pp` on WikiQA, `+1.60 pp` on MATH-500, `+1.00 pp` on US Foreign Policy, `+0.45 pp` on GSM8K).***

### Per-Benchmark Breakdown (`results/metrics/summary_table.csv`)

| Benchmark (`N`) | `single` | `self_refine` | `majority` | `react` | `agentverse` | `talkhier` | **`proposed`** | `Proposed − TalkHier` ($p$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMLU Formal Logic** (`126`) | 60.32% | 60.32% | **63.49%** | 53.97% | 57.14% | 60.32% | 59.52% | -0.79 pp (`1.000`) |
| **MMLU College Physics** (`102`) | 80.39% | **82.35%** | 74.51% | 71.57% | 65.69% | 77.45% | 78.43% | +0.98 pp (`1.000`) |
| **MMLU Machine Learning** (`112`) | 66.07% | **67.86%** | 66.96% | 55.36% | 57.14% | 63.39% | 66.07% | +2.68 pp (`0.664`) |
| **MMLU US Foreign Policy** (`100`) | **85.00%** | 82.00% | 80.00% | 81.00% | 81.00% | 78.00% | 82.00% | +4.00 pp (`0.344`) |
| **MMLU Moral Scenarios** (`895`) | **45.92%** | 44.58% | 44.58% | **45.92%** | 42.12% | 40.78% | **45.14%** | **+4.36 pp (`0.0185`)** |
| **WikiQA** (`243`) | 74.90% | 77.37% | **78.60%** | 76.13% | 76.13% | 76.13% | **77.78%** | +1.65 pp (`0.503`) |
| **CAMERA Ad-Copy** (`872`) | 55.16% | 54.24% | 55.50% | **80.60%*** | 67.32% | 54.82% | **67.32%** | **+12.50 pp (`< 1e-6`)** |
| **GSM8K** (`1,319`) | 91.13% | 91.21% | **91.89%** | 91.36% | 90.52% | 91.74% | **91.81%** | +0.08 pp (`1.000`) |
| **MATH-500** (`500`) | 72.80% | 74.00% | **74.60%** | 72.20% | 72.40% | 74.00% | 73.80% | -0.20 pp (`1.000`) |

- **CAMERA Text & Constraint Quality ([`camera_metrics.csv`](./results/metrics/camera_metrics.csv)):** `Proposed` yields **67.32% strict pass rate** (`+111` helpful / `0` harmful revisions vs. `54.59%` $A_0$), lowering Character Constraint Violations (CCV) from **44.04% (`TalkHier`) $\to$ 31.08%** (`BLEU-4 = 0.2661`, `BERTScore F1 = 0.8389`, `ROUGE-1 = 0.3947`, `ROUGE-L = 0.3725`, `Keyword Coverage = 70.80%`), with blinded 1–5 LLM-judge scores (`N=120`) of Faithfulness `3.833`, Fluency `4.808`, and Attractiveness `3.908`.
- **WikiQA ROUGE & BERTScore ([`wikiqa_rouge_metrics.csv`](./results/metrics/wikiqa_rouge_metrics.csv)):** `Proposed` achieves `ROUGE-1 = 0.8312`, `ROUGE-2 = 0.7887`, `ROUGE-L = 0.8178`, `BLEU-4 = 0.7834`, and `BERTScore F1 = 0.9459` (vs. `TalkHier` `0.9419` F1).
- **Gain Attribution & Ex-CAMERA Pooled Audit ([`gain_attribution_decomposition.csv`](./results/metrics/gain_attribution_decomposition.csv), [`react_fair_comparison.csv`](./results/metrics/react_fair_comparison.csv)):** **93.08%** of net `+159` gain vs. `TalkHier` stems from `CAMERA` (`+109`, `68.55%`) and `Moral Scenarios` (`+39`, `24.53%`, where `TalkHier` suffered `138` harmful flips). Excluding `CAMERA` (`N=3,397`), `Proposed` (**73.12%**) significantly beats `TalkHier` (`71.65%`, $p=0.0125$), `AgentVerse` (`70.71%`, $p=2.5 \times 10^{-5}$), and `ReAct` (`72.00%`, $p=0.0216$, `0` vs. `155` regressions).

### 2024–2026 SOTA Matched Benchmark (`N = 940`) & Cross-Backbone (`Meta-Llama-3.1-8B-Instruct-AWQ`, `N = 776`)
- **2024–2026 SOTA ([`sota_2025_matched_summary.csv`](./results/metrics/sota_2025_matched_summary.csv)):** Across 13 matched comparators (`N=940`), `Proposed` (**71.91% micro / 72.34% macro**, `15` helpful / **`0` harm**) outperforms `Optima` (`66.28%`, `75` harm, $p_{\text{Holm}}=0.0003$), `TalkHier` (`68.09%`, $p_{\text{Holm}}=0.0157$), `AgentPrune` (`68.19%`, $p_{\text{Holm}}=0.0242$), `AgentDropout` (`68.62%`, $p_{\text{Holm}}=0.0378$), `MasRouter` (`69.47%`), and `GPTSwarm` (`70.11%`), while matching `ConfRouter/UA-MAS` (`72.23%`, `34` harm vs. `0`, $p_{\text{Holm}}=0.8376$).
- **Cross-Backbone `Meta-Llama-3.1-8B-Instruct-AWQ` ([`results/metrics_llama31/efficiency_summary.csv`](./results/metrics_llama31/efficiency_summary.csv)):** Across 6 Stage-2 domains (`N=776`), `Proposed` achieves **53.22% micro / 53.38% macro** with **`9/1` help/harm (`0.13%` harm)**, cutting regressions by **98.4%** vs. `TalkHier` (`51.67%`, `57/61` = `7.86%` harm) and **98.8%** vs. `AgentVerse` (`50.90%`, `60/80` = `10.31%` harm) while reducing tokens by **49.3%** (`5,100.3` vs. `10,052.8`) and latency by **53.6%** (`30.43s` vs. `65.54s`). `Proposed` beats `ReAct` and `TalkHier` on `GSM8K`, `MATH`, and `Moral Scenarios`, while `ReAct`'s `Llama-3.1` pooled accuracy (`57.03%` on `775` items, `51` harm) is driven by tool-assisted character checks on `CAMERA` (`66.67%` vs. `36.67%`).

<p align="center">
  <img src="./results/figures/fig01_mmlu_domain_accuracy.png" width="49%" alt="Benchmark Accuracy Across 9 Full Splits" />
  <img src="./results/figures/fig02_paired_accuracy_forest.png" width="49%" alt="Paired Bootstrap Confidence Intervals and McNemar Tests" />
</p>
<p align="center">
  <img src="./results/figures/fig04_accuracy_token_pareto.png" width="49%" alt="Accuracy-Token Pareto Trade-Off" />
  <img src="./results/figures/fig06_revision_harm_help.png" width="49%" alt="Helpful vs Harmful Revision Rates" />
</p>

---

## 5. Multi-Domain Component Ablations & RL Diagnostics

Evaluated `A0` (Full Proposed), `A1` (No Calibration), `A3` (No Correlation, $\Sigma=I$), `A5` (Order-Sensitive Shuffle), `A7` (Fixed Threshold), `A8` (Random Cost-Matched), `A9` (Lightweight DQN), and `A10` (No Verifier) across **4 distinct domains** (`formal_logic` `126`, `college_physics` `102`, `wikiqa` `243`, `gsm8k` `250`) in [`ablation_summary.csv`](./results/metrics/ablation_summary.csv):

- **WikiQA (`N=243`) Significant Component Drops:** `A0 Full` (**77.78%**) beats `A10 No Verifier` (`74.07%`, **+3.70 pp**, $p=0.0117$), `A3 No Correlation` (`74.49%`, **+3.29 pp**, $p=0.0386$), `A9 DQN` (`74.90%`, **+2.88 pp**, $p=0.0391$), and `A1 No Calibration` (`75.31%`, `+2.47 pp`).
- **Controller Harm Prevention:** Replacing frozen `LinUCB` (`0` harmful revisions globally) with `A7 Fixed Threshold` produced **`8` harmful flips** in Formal Logic (`56.35%`) and **`5` harmful flips** in College Physics (`76.47%`), while `A8 Random` caused `4`, `6`, and `2` harmful flips across Logic, Physics, and GSM8K. *(Note: on saturated `gsm8k` `250` where $A_0$ is already `92%–94%` and low-disagreement items fast-path `ACCEPT`, individual `A1/A3/A5` accuracies sit within `±1.2 pp`.)*
- **RL Action Stratification ([`rl_action_distribution.csv`](./results/metrics/rl_action_distribution.csv)):** `Low (u < 0.30, n=4,365)` $\to$ `64.51% ACCEPT / 18.51% VERIFY_MORE / 10.61% SUPPRESS / 6.37% REVISE`; `Medium (0.30 <= u < 0.55, n=396)` $\to$ `75.25% ACCEPT / 24.24% VERIFY_MORE / 0.51% SUPPRESS`; `High (u >= 0.55, n=800)` $\to$ `89.38% ACCEPT / 10.62% VERIFY_MORE`.

<p align="center">
  <img src="./results/figures/fig16_policy_learning_curve.png" width="49%" alt="RL Training Convergence Curve" />
  <img src="./results/figures/fig18_component_ablation.png" width="49%" alt="Multi-Domain Component Ablations" />
</p>

---

## 6. Robustness & Statistical Rigor

| Robustness Stress Experiment | CSV Result File | Baseline / Unconstrained | **Proposed Framework** |
| :--- | :--- | :---: | :---: |
| **Feedback Ordering Permutation** (`Live` vs. `Real Trace`) | [`robustness_permutation.csv`](./results/metrics/robustness_permutation.csv) | `5.56%` flips (`10/180` live LLM), `0.47%` (`17/3,600` heuristic) | **`0.00%` (`0 / 3,600` trials)** |
| **Position Bias (First/Middle/Last)** (`Live GPU`) | [`robustness_bias.csv`](./results/metrics/robustness_bias.csv) | `35.0% / 40.0% / 30.0%` sway | **`0.0% / 0.0% / 0.0%` sway** |
| **Verbosity Bias (`1x / 2x / 4x`)** (`Live GPU`) | [`robustness_bias.csv`](./results/metrics/robustness_bias.csv) | `30.0% / 55.0% / 65.0%` sway | **`0.0% / 0.0% / 0.0%` sway** |
| **Live GPU Correlated Peer-Injection (`k=2`, `N=60`)** | [`robustness_live_adversarial_peers.csv`](./results/metrics/robustness_live_adversarial_peers.csv) | `13.33%` (`Serialized LLM`, down from `63.33%`) | **`56.67%` (`+43.34 pp`)** |
| **Real Unmodified Trace Audit (`311` noisy splits)** | [`natural_llm_minority_audit.csv`](./results/metrics/natural_llm_minority_audit.csv) | `38.78%–84.38%` retention (`TalkHier`) | **`100.0%` retention (`0` harm)** |
| **Synthetic Fault Injection (`80%` fault rate)** | [`robustness_correlated_faults.csv`](./results/metrics/robustness_correlated_faults.csv) | `20.0%` (`Naive Majority`) | **`99.44%` (`99.44%–100.0%` sweep)** |
| **Synthetic Minority Recovery (`3v1` Correlated)** | [`robustness_minority_recovery.csv`](./results/metrics/robustness_minority_recovery.csv) | `0.0%` (`0/179` across Naive, TalkHier, Uncalibrated, Uncorrelated) | **`100.0%` (`179 / 179` recovered)** |

---

## 7. Repository Layout

```text
talkhier_research/
├── artifacts/                         # Frozen Stage-1 calibrators, domain Sigma matrices & RL policies
│   ├── reliability_calibrator.json
│   ├── correlation_matrices.json
│   ├── linucb_policy.json
│   └── dqn_policy.json
├── configs/
│   └── gpu_qwen3_8b.yaml              # Backbone & decoding config (Qwen2.5-7B-Instruct, T=0.0)
├── src/
│   ├── datasets_loader.py             # Leak-free calib/test split loader + local manifest caching
│   └── multiagent/
│       ├── baselines.py               # single, self_refine, majority, react, agentverse
│       ├── domain_prompts.py          # Task-aware prompts & evaluator roles across all 9 benchmarks
│       ├── graph_dispatch_reliable.py # Core LangGraph engine (calibration, Sigma, set agg, RL, gates)
│       ├── reliability.py             # Platt scaling, Isotonic calibration, ECE/Brier metrics
│       ├── correlation.py             # Ledoit-Wolf shrinkage covariance & N_eff calculation
│       ├── robust_aggregator.py       # Order-robust canonical Evidence Set Aggregator
│       ├── policy.py                  # LinUCB, Lightweight DQN & Fixed Threshold policies
│       ├── rl_env.py                  # 7D MDP RefinementState & reward computation
│       ├── verifiers.py               # CAMERA CCV/JSON, SymPy math & SAT/Top-2 verifiers
│       └── task_scoring.py            # Strict unified evaluator (SymPy, CJK ROUGE/BLEU, MCQ)
├── experiments/
│   ├── train_calibration_and_rl.py    # Stage 1: disjoint calibration + Sigma + RL training
│   ├── run.py                         # Multi-threaded vLLM experiment runner with auto-resume
│   ├── robustness.py                  # Permutation, position/verbosity bias, fault & minority tests
│   ├── score.py                       # Unified scoring across all traces -> results/metrics/*.csv
│   ├── stats.py                       # 10,000-resample paired bootstrap CI & exact McNemar test
│   └── plot.py                        # Strict CSV-only generator for all 18 figures (--strict_real_data)
├── results/
│   ├── calibration_rollouts/          # 267 Stage-1 Qwen2.5-7B + 167 Llama-3.1-8B rollouts
│   ├── raw/                           # Primary Qwen2.5-7B runs + raw_sota_2025 + raw_llama31 (~44k JSON traces)
│   ├── metrics/                       # Full CSVs: primary, 2025-2026 SOTA, 5-fold LinUCB CV, live/synthetic robustness, stats
│   ├── metrics_llama31/               # Cross-backbone Meta-Llama-3.1-8B-AWQ CSVs & stats
│   ├── figures/                       # All 18 regenerated PNG (300 DPI) & PDF figures
│   ├── TalkHier_BTP_2Page_Project_Writeup.pdf    # Camera-ready 2-page research summary PDF
│   ├── TalkHier_BTP_Final_Technical_Report.pdf   # Complete 12-page technical validation report PDF
│   └── test_suite_log.txt             # Saved pytest output (92/92 passing)
├── tests/                             # Unit & end-to-end tests (92/92 passing)
├── Progress reports/                  # Full technical & sprint chronology reports (00..09)
└── run_full_btp_matrix.sh             # Reproducible end-to-end Wave 1-4 benchmark orchestration
```

---

## 8. Reproduction & Execution Guide

### 1. Environment & Test Suite Verification
```bash
pip install -r requirements-core.txt
PYTHONPATH=src python -m pytest tests/ -v
# Expected: 92 passed
```

### 2. Serve Local Model via vLLM (`NVIDIA A100-40GB`)
```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --port 8000 \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.45
```

### 3. Stage 1 — Leak-Free Calibration & RL Training (Disjoint Splits Only)
```bash
PYTHONPATH=src python experiments/train_calibration_and_rl.py \
  --limit_per_split 40 \
  --workers 8
# Outputs: artifacts/*.json, calibration_bins.csv, risk_coverage.csv, rl_training_curve.csv
```

### 4. Stage 2 — Full Benchmark Matrix, Ablations, Robustness, Stats & Plots (in `tmux`)
```bash
tmux new-session -d -s talkhier_btp \
  "WORKERS=8 ./run_full_btp_matrix.sh > full_btp_run.log 2>&1"
```
To regenerate metrics, paired statistical significance, and all 18 figures independently from `results/raw/`:
```bash
PYTHONPATH=src python experiments/robustness.py --runs_dir results/raw --artifacts_dir artifacts --output_dir results/metrics
PYTHONPATH=src python experiments/score.py --runs_dir results/raw --output_dir results/metrics
PYTHONPATH=src python experiments/stats.py --runs_dir results/raw --output_dir results/metrics
PYTHONPATH=src python experiments/plot.py --metrics_dir results/metrics --figures_dir results/figures --strict_real_data
```

---

## 9. Technical Reports, PRD & Interactive PM Dashboard

- **Submission-Ready Research PDFs:**
  - **2-Page Research Summary PDF:** [`results/TalkHier_BTP_2Page_Project_Writeup.pdf`](./results/TalkHier_BTP_2Page_Project_Writeup.pdf) ([Markdown](./docs/TWO_PAGE_PROJECT_WRITEUP.md))
  - **12-Page Complete Technical Validation Report PDF:** [`results/TalkHier_BTP_Final_Technical_Report.pdf`](./results/TalkHier_BTP_Final_Technical_Report.pdf)
- **Live Static Portfolio Website (Free GitHub Pages, Zero Backend Required):**
  - Published target URL: [`https://mohithchandra07.github.io/Talkhier_BTP/`](https://mohithchandra07.github.io/Talkhier_BTP/) (served from [`docs/index.html`](./docs/index.html) + [`docs/figures/`](./docs/figures/))
  - Regenerate static site from latest CSV/PNG artifacts:
    ```bash
    PYTHONPATH=src python experiments/build_static_site.py
    ```
- **AI Product Case Study & PRD:** [`docs/PRODUCT_CASE_STUDY_AND_PRD.md`](./docs/PRODUCT_CASE_STUDY_AND_PRD.md)
- **Interactive PM Cost-Quality & Guardrail Explorer (CPU, FastAPI / Replit-Ready):**
  ```bash
  # Local run or 1-click Replit via .replit & main.py (uses lightweight requirements-replit.txt):
  pip install -r requirements-replit.txt
  python main.py
  ```
- **Final Full-Split Experimental Report:** [`Progress reports/09_Final_Experimental_Report_Full_Splits.md`](./Progress%20reports/09_Final_Experimental_Report_Full_Splits.md)
- **v2 Protocol & Stage-1 Calibration/RL Report:** [`Progress reports/08_V2_Full_Benchmark_Protocol_and_Stage1_RL_Report.md`](./Progress%20reports/08_V2_Full_Benchmark_Protocol_and_Stage1_RL_Report.md)
- **Sprint Chronology (Sprints 1–4.3):** [`Progress reports/00_BTP_EXECUTIVE_SUMMARY_AND_SPRINT_CHRONOLOGY.md`](./Progress%20reports/00_BTP_EXECUTIVE_SUMMARY_AND_SPRINT_CHRONOLOGY.md)

### Acknowledgements
Built upon the hierarchical multi-agent communication formulation introduced by **TalkHier** ([Wang et al., *Talk Structurally, Act Hierarchically: A Collaborative Framework for LLM Multi-Agent Systems*, arXiv:2502.11098](https://arxiv.org/abs/2502.11098)).
