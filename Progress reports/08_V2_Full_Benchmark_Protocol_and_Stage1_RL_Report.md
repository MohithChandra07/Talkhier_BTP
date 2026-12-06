# TalkHier BTP v2 Technical Report: Leak-Free Calibration, Contextual RL Control, Multi-Domain Evaluation Protocol & Stage 1 Empirical Results

**Repository:** `/DATA/rishu_2422cs04/talkhier_research` (`https://github.com/MohithChandra07/Talkhier_BTP`)  
**Backbone (Track B Matched Open-Weight Protocol):** `Qwen/Qwen2.5-7B-Instruct` via `vllm` (`T=0.0`, `max_tokens=2048`, `max_rounds=3`)  
**Hardware:** `NVIDIA A100-PCIE-40GB` (`GPU 0`, Driver `595.99.02`, KV-cache concurrency up to `12.64x`)  
**Test Suite Verification:** **86 / 86 tests passing** (`results/test_suite_log.txt`)  

---

## 1. Track A vs. Track B Protocol Separation (No Cross-Model Conflation)

| Evaluation Track | Backbone Model | Protocol & Source | Reference Published Metrics (Original TalkHier Paper) | Direct Comparability Scope |
| :--- | :--- | :--- | :--- | :--- |
| **Track A (Published Base Paper)** | Proprietary **GPT-4o** | Wang et al. (IEEE TAI 2026), published hierarchical prompts | MMLU Macro Avg: **88.38%**; WikiQA: **0.3461 ROUGE-1 / 0.2807 ROUGE-L**; CAMERA: **0.04 BLEU-4 / 0.20 ROUGE-1**; Token Budget: **36K–65K tokens/item** | Cross-family literature reference only (different proprietary backbone, prompting budget, and subset sampling). |
| **Track B (Matched Local Open-Weight)** | Open-Weight **Qwen/Qwen2.5-7B-Instruct** | Matched item splits, identical decoding (`T=0.0`), exact `vLLM` token accounting across all **7 comparators** + **8 ablations** | Reproduced TalkHier vs. Single, Self-Refine, Majority Vote, ReAct, AgentVerse, and Proposed | **Strict apples-to-apples paired statistical comparison** (`McNemar's test`, `10,000`-resample paired bootstrap `95% CI`). |

---

## 2. Root-Cause Audit & Architectural Upgrades (v2 Pipeline)

Prior preliminary 100-item experiments yielded a flat `+1.35 pp` change (`65.27% -> 66.62%`) because of five implementation gaps fixed in v2:
1. **Activated Trained Artifacts (`experiments/run.py`, `experiments/train_calibration_and_rl.py`):** Earlier evaluation passed `policy=None`, leaving `LinUCBPolicy` with zero updates ($b_a = \mathbf{0}$) and stuck on Action `0` (`ACCEPT`). Stage 1 now fits `EvaluatorReliabilityManager`, domain $\Sigma$, `LinUCBPolicy`, and `LightweightDQNPolicy` strictly on **267 disjoint calibration/validation/train items** and freezes them into `artifacts/*.json` (`zero test leakage`).
2. **Task-Aware & Domain-Specialized Evaluation (`src/multiagent/domain_prompts.py`):** Replaced hardcoded Formal Logic evaluators and `"Option X"` prompting with specialized evaluator criteria across all 9 benchmarks (`formal_logic`, `college_physics`, `machine_learning`, `moral_scenarios`, `us_foreign_policy`, `wikiqa`, `camera`, `gsm8k`, `math`) and lossless LaTeX/numeric/Japanese-JSON extraction (`extract_task_answer`).
3. **Actionable Domain Verifiers (`src/multiagent/verifiers.py`, `src/multiagent/graph_dispatch_reliable.py`):** Action `2` (`VERIFY_MORE`) executes deterministic CAMERA weighted-character (`Headline <= 30`, `Description <= 90`, CJK double-width) & keyword checks, SymPy arithmetic equation checks on math derivations, and structured Top-2 cross-examination (`PASS`/`FAIL`) on MCQ, routing failures directly to `revisor` with structured failure reports.
4. **Choice-Contradiction Consistency & Epistemic Uncertainty:** Evaluators proposing a competing MCQ choice different from candidate $A_0$ cannot mark `ACCEPT` (`verdict="REVISE"`, score capped at `4.0`), and `disagreement_index` reflects both score variance and choice/verdict split.
5. **Exact Token & Unified Benchmark Scoring (`src/multiagent/task_scoring.py`, `experiments/score.py`):** Uses true `vLLM` `usage_metadata`/`token_usage`, SymPy equivalence for `MATH-500`, and character-level CJK ROUGE-1/L + BLEU-4 (`_JPCharTokenizer`) + CCV for CAMERA.

---

## 3. Stage 1 Disjoint Calibration & Contextual Bandit Results ($N = 267$)

Trained strictly on disjoint `calib` splits (`40` per split max: `107` MMLU `validation+dev`, `40` WikiQA `validation`, `40` CAMERA `dev`, `40` GSM8K `train`, `40` MATH-lighteval `train` — **zero test overlap**):

### 3.1 Calibration Improvement (`results/metrics/calibration_bins.csv`)
| Calibration Method | Measured ECE (5-bin) | Relative Change vs Raw |
| :--- | :---: | :---: |
| **Raw Evaluator Score ($s / 10$)** | `0.0454` | Baseline |
| **Isotonic Regression (`iso_mgr`)** | `0.1177` | Finite-sample step overfit on discrete 0–10 bins |
| **Platt Scaling (`platt_mgr`, Deployed)** | **`0.0157`** | **-65.4% ECE reduction** |

### 3.2 Domain Error-Correlation & Effective Voter Shrinkage (`results/metrics/correlation_by_domain.csv`)
| Domain | Nominal $K$ | Mean Pairwise $\bar{\rho}$ | Effective Voters $N_{\text{eff}}$ |
| :--- | :---: | :---: | :---: |
| `camera` | 4 | 0.9039 | 1.078 |
| `gsm8k` | 4 | 0.8490 | 1.128 |
| `math` | 4 | 0.9561 | 1.034 |
| `mmlu_college_physics` | 4 | 0.4289 | 1.749 |
| `mmlu_formal_logic` | 5 | 0.9519 | 1.040 |
| `mmlu_machine_learning` | 4 | 0.6906 | 1.302 |
| `mmlu_moral_scenarios` | 4 | 0.6407 | 1.369 |
| `mmlu_us_foreign_policy` | 4 | 0.0000 | 4.000 |
| `wikiqa` | 4 | 0.8272 | 1.149 |

### 3.3 Counterfactual Policy Evaluation & 5-Fold Out-of-Sample CV (`N = 267`)
| Control Strategy | Accuracy (%) | Helpful ($W \to C$) | Harmful ($C \to W$) | Net Gain | Mean Tokens / Item |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Action 0 (`ACCEPT` / $A_0$ Baseline)** | 79.40% | 0 | 0 | +0 | 3,087 |
| **Action 1 (`REVISE` Unconditional / TalkHier-style)** | 77.15% | 10 | **16** | **-6 (-2.25 pp)** | 4,057 |
| **Action 3 (`SUPPRESS` Outlier Evaluator)** | 78.65% | 4 | 6 | -2 | 3,211 |
| **Fixed Threshold Policy (`accept>=7.0, revise<4.0`)** | 79.78% | 1 | 0 | +1 | — |
| **Action 2 (`VERIFY_MORE` Fixed)** | 81.27% | 7 | 2 | +5 | 3,757 |
| **5-Fold Held-Out CV `LinUCB` ($\alpha=0.0$)** | **81.27%** | **5** | **0** | **+5 (+1.87 pp)** | Reward `0.6256` vs Fixed `0.6031` |
| **Full Disjoint Warm-Start `LinUCB` ($\alpha=0.0$, Deployed)** | **81.65%** | **6** | **0** | **+6 (+2.25 pp)** | Action mix: `ACCEPT=93, REVISE=30, VERIFY=109, SUPPRESS=35` |

*Key CAMERA calibration finding:* `Action 2 VERIFY_MORE` raised CAMERA constraint-pass rate from `72.5% -> 87.5%` (`+15.0 pp`) on disjoint `dev` items; `WikiQA` improved `82.5% -> 85.0%` (`+2.5 pp`).

---

## 4. Verified Pre-Matrix Live Smoke Test (`Qwen/Qwen2.5-7B-Instruct`, `N=10` each)

Executed live via `vLLM` prior to full matrix launch:
- **CAMERA (`test[:10]`):** `A0 = 70.0%` matched; Reproduced TalkHier = `70.0%` (`Help=0, Harm=0, CCV=30.0%`); **Proposed = `90.0%` (`+20.0 pp`, `Help=2, Harm=0`, `CCV=10.0%`, `BLEU-4=0.3380` vs `0.3338`, `ROUGE-L=0.3922` vs `0.3877`)**.
- **MMLU Formal Logic (`test[:10]`):** `A0 = 50.0%` matched; Reproduced TalkHier = `60.0%` (`8,873.6` tok, `12.0` calls, `29.53s/item`); **Proposed = `60.0%` with `31.0%` fewer tokens (`6,123.5` vs `8,873.6` tok), fewer calls (`9.2` vs `12.0`), and `0` harmful revisions**.

---

## 5. Full Experimental Matrix Execution Plan (`tmux` Session `talkhier_btp`)

Script [`run_full_btp_matrix.sh`](../run_full_btp_matrix.sh) is actively executing unattended inside `tmux` session `talkhier_btp`:
- **Wave 1 & 2 (7 Matched Methods × All 9 Full Test Splits = 4,269 items/method):**
  - MMLU Formal Logic (`126`), College Physics (`102`), Machine Learning (`112`), US Foreign Policy (`100`), Moral Scenarios (`895`) = `1,335` MMLU items
  - WikiQA Positive QA (`243` questions / `6,165` pairs)
  - CAMERA (`872` items, `cyberagent/camera` `without-lp-images`)
  - GSM8K (`1,319` items)
  - MATH-500 (`500` items, `HuggingFaceH4/MATH-500`)
  - Methods: `single`, `self_refine`, `majority`, `react`, `agentverse`, `talkhier`, `proposed`
- **Wave 3 (Multi-Domain Ablations across 4 Domains):** `A1`, `A3`, `A5`, `A7`, `A8`, `A9`, `A10` on `mmlu/formal_logic` (`126`), `mmlu/college_physics` (`102`), `wikiqa` (`243`), and `gsm8k` (`250`).
- **Wave 4 (Post-Processing & Strict Real-Data Plotting):** `experiments/robustness.py`, `experiments/score.py`, `experiments/stats.py` (`10,000`-resample bootstrap 95% CIs + McNemar's test), and `experiments/plot.py` regenerating all 18 PDF/PNG figures strictly from `results/metrics/*.csv`.
