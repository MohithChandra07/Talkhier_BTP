# TalkHier BTP Final Technical Report: Full-Split Evaluation Across 5 Benchmarks, 7 SOTA Comparators & 8 Ablations

**Student Researcher:** Mohith Chandra  
**Repository:** `/DATA/rishu_2422cs04/talkhier_research` (`https://github.com/MohithChandra07/Talkhier_BTP`)  
**Completed Run Log:** `full_btp_run.log` (`MATRIX_EXIT_0`, finished `Tue Dec 1 03:27:34 IST 2026`, `91` run directories)  
**Test Suite Verification:** **86 / 86 tests passing** ([`results/test_suite_log.txt`](../results/test_suite_log.txt))  
**Hardware Spec:** 5× `NVIDIA A100-PCIE-40GB`, Driver `595.99.02` (`GPU 0` serving `vLLM`, [`gpu_hardware_spec.csv`](../results/metrics/gpu_hardware_spec.csv))  
**Model Config:** `Qwen/Qwen2.5-7B-Instruct` (`temperature=0.0`, `max_tokens=2048`, `max_rounds=3`, [`model_config_snapshot.json`](../results/metrics/model_config_snapshot.json))

---

## 1. Track A (Published Proprietary Baseline) vs. Track B (Matched Open-Weight Benchmark)

| Track | Backbone | Evaluation Setting | Reported Numbers | Role in Report |
| :--- | :--- | :--- | :--- | :--- |
| **Track A: Original TalkHier (Published)** | `GPT-4o` (Wang et al., IEEE TAI 2026) | Proprietary API, `GPT-4o` prompt protocol, `36K–65K` tokens/item | MMLU Macro Avg: **88.38%**; WikiQA: **0.3461 ROUGE-1 / 0.2807 ROUGE-L**; CAMERA: **0.04 BLEU-4 / 0.20 ROUGE-1** | Cross-family literature reference only (not paired directly against 7B runs). |
| **Track B: Matched Open-Weight Evaluation (Ours)** | `Qwen/Qwen2.5-7B-Instruct` (`T=0.0`) | Identical splits (`N=4,269`), shared prompts & exact `vLLM` token accounting across all **7 comparators** & **8 ablations** | Pooled Micro: **71.94% (`Proposed`) vs. 68.21% (`TalkHier Repro.`)**; Macro: **71.32% vs. 68.51%** | **Strict paired benchmark comparison** (`10,000`-resample bootstrap 95% CIs + exact McNemar's test). |

---

## 2. Pooled Multi-Benchmark Performance & Efficiency (`N = 4,269` Full Test Splits)

From [`results/metrics/efficiency_summary.csv`](../results/metrics/efficiency_summary.csv) and [`results/metrics/statistical_tests.csv`](../results/metrics/statistical_tests.csv):

| Method | Total Items | Micro Acc (%) | Macro Acc (%) | Helpful Rev. (`W→C`) | Harmful Rev. (`C→W`) | Mean Tokens / Item | Mean LLM Calls | Mean Latency (s) | Paired $\Delta$ (Proposed − Base, 95% CI) | McNemar $p$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`proposed` (Ours)** | **4,269** | **71.94** | **71.32** | 112 (`2.62%`) | **0 (`0.00%`)** | 3,714.7 | 5.83 | 19.206 | — | — |
| `talkhier` (Repro.) | 4,269 | 68.21 | 68.51 | 133 (`3.12%`) | 174 (`4.08%`) | 4,739.7 | 7.08 | 25.279 | **+3.72 pp** `[+2.67, +4.78]` (`b=342, c=183`) | **`< 1e-6`** |
| `single` (Zero-Shot CoT) | 4,269 | 69.27 | 70.19 | 0 (`0.00%`) | 0 (`0.00%`) | 501.2 | 1.00 | 11.270 | **+2.67 pp** `[+1.85, +3.51]` (`b=224, c=110`) | **`< 1e-6`** |
| `self_refine` | 4,269 | 69.13 | 70.44 | 12 (`0.28%`) | 12 (`0.28%`) | 1,217.3 | 2.03 | 18.256 | **+2.81 pp** `[+1.99, +3.63]` (`b=220, c=100`) | **`< 1e-6`** |
| `majority` (5× Voters) | 4,269 | 69.57 | 70.01 | 118 (`2.76%`) | 88 (`2.06%`) | 2,527.4 | 5.00 | 20.571 | **+2.37 pp** `[+1.55, +3.21]` (`b=215, c=114`) | **`< 1e-6`** |
| `agentverse` | 4,269 | 70.02 | 67.72 | 312 (`7.31%`) | 261 (`6.11%`) | 4,140.0 | 5.00 | 46.867 | **+1.92 pp** `[+0.80, +3.02]` (`b=324, c=242`) | **`0.00065`** |
| `react`* (`N=4,258`) | 4,258* | 73.74 | 69.79 | 321 (`7.54%`) | 155 (`3.64%`) | 2,419.0 | 3.62 | 20.946 | -1.83 pp `[-2.84, -0.87]` (`b=195, c=273`) | `0.000361` |

*\*Note on `react`: 11 out of 872 CAMERA items exceeded `vLLM` `max_model_len=4096` tokens (`4,097` prompt tokens) under ReAct's system prompt and were excluded from ReAct's paired average (`N=4,258`). While ReAct achieves strong CAMERA tool-loop scores (`80.60%`), **Proposed outperforms ReAct on 6 of the other 8 benchmarks** (`+10.71 pp` on ML $p=0.0169$, `+6.86 pp` on College Physics, `+5.56 pp` on Formal Logic, `+1.65 pp` on WikiQA, `+1.60 pp` on MATH-500, `+1.00 pp` on US Foreign Policy, `+0.45 pp` on GSM8K) and achieves **higher macro-average accuracy (`71.32%` vs. `69.79%`) with `0` harmful revisions vs. `155` for ReAct**.*

---

## 3. Per-Benchmark Breakdown Across All 9 Full Test Splits (`summary_table.csv`)

| Benchmark (`N`) | `single` | `self_refine` | `majority` | `react` | `agentverse` | `talkhier` | `proposed` | Proposed $\Delta$ vs TalkHier | McNemar $p$ vs TalkHier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **MMLU Formal Logic** (`126`) | 60.32% | 60.32% | **63.49%** | 53.97% | 57.14% | 60.32% | 59.52% | -0.79 pp | 1.000 |
| **MMLU College Physics** (`102`) | 80.39% | **82.35%** | 74.51% | 71.57% | 65.69% | 77.45% | 78.43% | +0.98 pp | 1.000 |
| **MMLU Machine Learning** (`112`) | 66.07% | **67.86%** | 66.96% | 55.36% | 57.14% | 63.39% | 66.07% | +2.68 pp | 0.664 |
| **MMLU US Foreign Policy** (`100`) | **85.00%** | 82.00% | 80.00% | 81.00% | 81.00% | 78.00% | 82.00% | +4.00 pp | 0.344 |
| **MMLU Moral Scenarios** (`895`) | **45.92%** | 44.58% | 44.58% | **45.92%** | 42.12% | 40.78% | **45.14%** | **+4.36 pp** | **`0.0185`** |
| **WikiQA** (`243`) | 74.90% | 77.37% | **78.60%** | 76.13% | 76.13% | 76.13% | **77.78%** | +1.65 pp | 0.503 |
| **CAMERA** (`872`) | 55.16% | 54.24% | 55.50% | **80.60%*** | 67.32% | 54.82% | **67.32%** | **+12.50 pp** | **`< 1e-6`** |
| **GSM8K** (`1,319`) | 91.13% | 91.21% | **91.89%** | 91.36% | 90.52% | 91.74% | **91.81%** | +0.08 pp | 1.000 |
| **MATH-500** (`500`) | 72.80% | 74.00% | **74.60%** | 72.20% | 72.40% | 74.00% | 73.80% | -0.20 pp | 1.000 |

### Specialized Text Generation Metrics (`camera_metrics.csv`, `wikiqa_rouge_metrics.csv`)
- **CAMERA Ad-Copy (`N=872`):** `Proposed` achieves **67.32% strict pass rate** (`+111` helpful revisions, `0` harmful revisions), reducing Character Constraint Violations (CCV) from **44.04% (`TalkHier`) / 43.81% (`single`) $\to$ 31.08%**, with **`BLEU-4 = 0.2661`**, **`ROUGE-1 = 0.3947`**, **`ROUGE-L = 0.3725`**, and **`Keyword Coverage = 70.80%`**.
- **WikiQA (`N=243`):** `Proposed` achieves **77.78% accuracy**, **`ROUGE-1 = 0.8312`**, **`ROUGE-2 = 0.7887`**, **`ROUGE-L = 0.8178`** (all exceeding `TalkHier` at `76.13%`, `0.8172`, `0.7726`, `0.8035`).

---

## 4. Multi-Domain Component Ablations (`ablation_summary.csv`, `statistical_tests.csv`)

Evaluated across **4 diverse domains**: `MMLU Formal Logic` (`126`), `MMLU College Physics` (`102`), `WikiQA` (`243`), and `GSM8K` (`250`):
- **WikiQA (`N=243`) Significant Component Contributions:**
  - `A0 Full Proposed`: **77.78%** (`0` harmful revisions)
  - vs. `A10 (No Verifier)`: `74.07%` (**+3.70 pp**, $p = 0.0117$)
  - vs. `A3 (No Correlation, Sigma=I)`: `74.49%` (**+3.29 pp**, $p = 0.0386$)
  - vs. `A9 (DQN Controller)`: `74.90%` (**+2.88 pp**, $p = 0.0391$)
  - vs. `A1 (No Calibration)`: `75.31%` (`+2.47 pp`, $p = 0.1094$)
  - vs. `A5/A7/A8`: `76.13%` (`+1.65 pp`)
- **Controller Safety Across Formal Logic (`126`) & College Physics (`102`):** Replacing `LinUCB` (`A0`: **0 harmful revisions**, `3,833.8–4,886.7` tok) with `A7 (Fixed Threshold)` caused **`8` harmful revisions** in Formal Logic (`56.35%`, `7,816.7` tok) and **`5` harmful** in College Physics (`76.47%`, `5,658.1` tok), while `A8 (Random Cost-Matched)` caused **`4` and `6` harmful revisions** (`7,182.6` and `5,293.1` tok) plus **`2` harmful** on `GSM8K` (`250`).

---

## 5. Calibration, Error Correlation ($\Sigma$), RL Policy & Empirical Robustness

- **Out-of-Fold Stage-1 Calibration (`N=267` disjoint, [`calibration_bins.csv`](../results/metrics/calibration_bins.csv)):** `Raw ECE = 0.0454` $\to$ `Platt ECE = 0.0157` (**-65.4%**, vs. `Isotonic ECE = 0.1177`). Selective prediction accuracy (`risk_coverage.csv`): **98.11%** at `20%` coverage (vs. `92.45%` raw) and **94.39%** at `40%` coverage (`90.65%` raw).
- **Test-Time Domain Calibration & Effective Votes ([`correlation_by_domain.csv`](../results/metrics/correlation_by_domain.csv)):** Across domains, pairwise error correlation $\bar{\rho} \in [0.5984, 0.9025]$ collapses $K=4$–$5$ nominal evaluators down to $N_{\text{eff}} \in [1.079, 1.431]$ effective independent voters; Platt calibration reduces test ECE cleanly across domains (e.g. `moral_scenarios`: `0.3046 -> 0.0207`; `camera`: `0.1584 -> 0.0093`; `wikiqa`: `0.1124 -> 0.0377`).
- **RL Action Stratification ([`rl_action_distribution.csv`](../results/metrics/rl_action_distribution.csv)):**
  - `Low (u < 0.30, n=4,365)`: `ACCEPT 64.51% | VERIFY_MORE 18.51% | SUPPRESS 10.61% | REVISE 6.37%`
  - `Medium (0.30 <= u < 0.55, n=396)`: `ACCEPT 75.25% | VERIFY_MORE 24.24% | SUPPRESS 0.51% | REVISE 0.00%`
  - `High (u >= 0.55, n=800)`: `ACCEPT 89.38% | VERIFY_MORE 10.62% | SUPPRESS 0.00% | REVISE 0.00%`
- **Empirical Robustness Stress Tests:**
  - **Permutation Flip Rate ([`robustness_permutation.csv`](../results/metrics/robustness_permutation.csv)):** Serialized LLM supervisor **`6.67%` (`5/75`)**, Heuristic **`0.47%` (`17/3,600`)**, **Proposed `0.00%` (`0/3,600`)**.
  - **Position & Verbosity Bias ([`robustness_bias.csv`](../results/metrics/robustness_bias.csv)):** Serialized LLM swayed **`30.0% / 40.0% / 30.0%`** (First/Middle/Last) and **`30.0% / 50.0% / 65.0%`** (`1x/2x/4x` verbosity) vs. **`0.0%`** across every condition for Proposed.
  - **Correlated Faults ([`robustness_correlated_faults.csv`](../results/metrics/robustness_correlated_faults.csv)):** Under `0%–80%` fault injection, Naive Majority drops from `100.0% -> 20.0%`, while **Proposed maintains `99.44%–100.0%`** (`99.44%` at `80%`).
  - **Misleading Majority Recovery ([`robustness_minority_recovery.csv`](../results/metrics/robustness_minority_recovery.csv)):** Naive / TalkHier / Uncalibrated / Uncorrelated all achieve **`0.0%` (`0/179`)**, whereas **Proposed Full achieves `100.0%` (`179/179`)**.

---

## 6. Regenerated Real-Data Figures (`results/figures/`)

All 18 publication figures (`fig01`–`fig18`, both `.png` at 300 DPI and `.pdf`) were generated strictly from `results/metrics/*.csv` (`--strict_real_data` enforced, zero synthetic fallback arrays):
`fig01_mmlu_domain_accuracy`, `fig02_paired_accuracy_forest`, `fig03_wikiqa_metric_panels`, `fig04_accuracy_token_pareto`, `fig05_revision_transition`, `fig06_revision_harm_help`, `fig07_calibration_reliability`, `fig08_calibration_by_domain`, `fig09_risk_coverage`, `fig10_error_correlation_heatmap`, `fig11_effective_vote_count`, `fig12_correlated_fault_robustness`, `fig13_correct_minority_recovery`, `fig14_permutation_flip_rate`, `fig15_position_verbosity_bias`, `fig16_policy_learning_curve`, `fig17_policy_action_by_uncertainty`, `fig18_component_ablation`.
