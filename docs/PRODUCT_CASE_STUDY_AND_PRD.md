# Product Case Study: Eliminating Silent Quality Regressions & Optimizing Unit Economics in Multi-Agent GenAI Workflows

**Author:** Mohith Chandra · IIM Bodh Gaya (DBM — Digital Business & Management Portfolio)  
**Product Scope:** Multi-Agent AI Reliability, Calibration & Guardrail Control Plane  
**Evaluation Scale:** `4,269` Unseen Full-Split Queries (`5` Benchmarks / `9` Domains) · `7` Matched Systems  
**Source & Interactive Demo:** [GitHub Repository](https://github.com/MohithChandra07/Talkhier_BTP) · [Interactive CPU Dashboard (`app/pm_dashboard.py`)](../app/pm_dashboard.py)

---

## Executive Summary (TL;DR)

Multi-agent "generate → critique → revise" LLM workflows are widely adopted to raise reasoning accuracy, yet they introduce a costly production failure mode: **peer agents frequently talk the system *out* of right answers**. Across `4,269` benchmark queries on `Qwen/Qwen2.5-7B-Instruct`, baseline multi-agent frameworks (**TalkHier** and **AgentVerse**) suffered **`174` (`4.08%`)** and **`261` (`6.11%`)** harmful revisions while consuming **`8×–9.5×` more tokens** than single-pass generation.

Acting as Product Lead & AI Architect, I diagnosed the underlying failure mechanics, designed a **leak-free calibrated control & deterministic verification engine**, and validated the redesign via controlled paired experimentation (`McNemar's test`, `10,000`-resample bootstrap CIs):

| Product Outcome Metric | Baseline (`TalkHier Repro.`) | **Redesigned System (`Proposed`)** | Measured Impact |
| :--- | :---: | :---: | :--- |
| **Overall Pooled Accuracy** (`N = 4,269`) | `68.21%` micro (`68.51%` macro) | **`71.94%` micro (`71.32%` macro)** | **`+3.72 pp`** (`95% CI [+2.67, +4.78]`, $p < 10^{-6}$) |
| **Harmful Regressions ($C \to W$)** | `174 / 4,269` (`4.08%`) | **`0 / 4,269` (`0.00%`)** | **`-100%` regressions eliminated** |
| **Inference COGS (Tokens / Query)** | `4,739.7` tokens | **`3,714.7` tokens** | **`-21.6%` token reduction** |
| **Response Latency (`8` vLLM Workers)** | `25.28s` / query | **`19.21s` / query** | **`-24.0%` latency reduction** |
| **Ad-Tech Policy Pass Rate (`CAMERA`, `N=872`)** | `54.82%` (`CCV = 44.04%`) | **`67.32%` (`CCV = 31.08%`)** | **`+12.50 pp`** (`+111` fixes, `0` breaks, $p < 10^{-6}$) |
| **Confidence Calibration (`ECE`)** | `0.0454` (Stage-1 raw) | **`0.0157` (Platt scaling)** | **`-65.4%` calibration error** |

---

## 1. Product Problem & Root-Cause Audit

### The Business Pain
Teams building LLM copilots for high-stakes tasks (automated ad copy compliance, financial/quantitative reasoning, knowledge QA) face an accuracy–cost–trust trilemma:
- **Quality Regressions Erode User Trust:** When a second-pass reviewer corrupts a valid draft (`4.08%` in TalkHier, `6.11%` in AgentVerse), users experience worse reliability *despite* waiting longer and paying ~9× more compute.
- **Unreliable Confidence Scores Break Escalation SLAs:** Raw self-reported `0–10` evaluator scores cannot safely automate human-in-the-loop triage (raw ECE reached `0.3046` on Moral Scenarios).
- **Wasted Parallel Agent Spend:** Paying for `4–5` peer judges looks diverse on paper, but measured error correlation $\bar{\rho} \in [0.60, 0.90]$ collapses `K=4–5` nominal judges down to **`1.08–1.43` effective independent voters**.
- **Prompt Formatting Fragility:** Serializing critiques into prose exposes judges to ordering flips (`6.67%` under permutations) and framing traps (`30%–65%` sway under position and verbosity changes).

---

## 2. Target Customer Workflows & Value Proposition

| Segment | Primary Job-to-be-Done | Product Mechanism Used | Verified Result |
| :--- | :--- | :--- | :--- |
| **Performance Marketing / Ad-Tech (`CAMERA`, `N=872`)** | Generate Japanese search headlines ($\le 30$ weighted chars) & descriptions ($\le 90$) with zero policy violations | Zero-token deterministic constraint checker inside `VERIFY_MORE` routing failures to guarded `Revisor` | **`+12.50 pp`** strict pass rate vs. TalkHier (`67.32%` vs. `54.82%`), `0` regressions |
| **EdTech / Quantitative Ops (`GSM8K` `1,319` + `MATH-500` `500`)** | Catch arithmetic mistakes without overwriting valid multi-step derivations | Unanimous low-disagreement `ACCEPT` fast-path + deterministic SymPy expression checks | **`91.81%`** GSM8K, **`73.80%`** MATH-500, **`0` harmful regressions** |
| **Enterprise Policy & Knowledge QA (`MMLU` `1,335` + `WikiQA` `243`)** | Auto-accept clear consensus cheaply; escalate genuine conflicts conservatively | Platt calibration + redundancy-discounted set voting + frozen `LinUCB` router | **`+4.36 pp`** vs. TalkHier on Moral Scenarios ($p=0.0185$); **`98.11%`** acc at top-20% confidence |

---

## 3. Product Strategy & Key Design Trade-Offs

Rather than tuning prompts on test benchmarks (data leakage), all components were engineered around **generalizable product principles**:

1. **Leak-Free Two-Stage Separation:** Calibrators, correlation matrices $\Sigma$, and `LinUCB` weights were fitted strictly on **`267` disjoint validation/train examples** and frozen in `artifacts/*.json` before touching `4,269` test items.
2. **Platt Scaling vs. Isotonic Regression:** On realistic finite calibration sets (`N=267`), parametric **Platt scaling** cut ECE by `65.4%` (`0.0454 -> 0.0157`), whereas non-parametric Isotonic regression overfit sparse `0–10` score bins (`ECE = 0.1177`). *Product decision: ship Platt scaling for stable confidence SLAs.*
3. **Asymmetric Escalation Split (`Deterministic` vs. `Probabilistic`):**
   - **Deterministic check fails** (ad length/schema check or SymPy equation check) $\to$ force immediate targeted `Revisor` repair (high precision: `+111` fixes on CAMERA, `0` breaks).
   - **Probabilistic LLM cross-exam** (MMLU/WikiQA) $\to$ route back into **calibrated redundancy-discounted set consensus** instead of letting one noisy critique hijack the initial draft.
4. **Contextual Bandit (`LinUCB`) vs. Fixed Thresholds / `DQN`:** On WikiQA (`N=243`), replacing `LinUCB` with `DQN` (`A9`) dropped accuracy `-2.88 pp` ($p=0.0391$); on Formal Logic & College Physics, fixed thresholds (`A7`) and random routing (`A8`) caused `4–8` harmful regressions vs. **`0` regressions** for `LinUCB`.

<p align="center">
  <img src="../results/figures/fig04_accuracy_token_pareto.png" width="48%" alt="Accuracy vs Token Cost Pareto Trade-Off" />
  <img src="../results/figures/fig06_revision_harm_help.png" width="48%" alt="Helpful vs Harmful Revision Comparison" />
</p>

---

## 4. Controlled Validation Results & Modeled Business Unit Economics

### Multi-Comparator Competitive Benchmark (`N = 4,269`, Track B `Qwen/Qwen2.5-7B-Instruct`)
*(Track A published `GPT-4o` TalkHier numbers—`88.38%` MMLU macro at `36K–65K` tok/item—are separated as a distinct proprietary reference baseline.)*

- **`Proposed` (`71.94%` micro / `71.32%` macro, `0` harm)** statistically beats `TalkHier Repro.` (**`+3.72 pp`**, $p<10^{-6}$), `Self-Refine` (**`+2.81 pp`**, $p<10^{-6}$), `Zero-Shot CoT` (**`+2.67 pp`**, $p<10^{-6}$), `Majority Vote` (**`+2.37 pp`**, $p<10^{-6}$), and `AgentVerse` (**`+1.92 pp`**, $p=0.00065$).
- **Empirical Guardrails:** `0.00%` (`0/3,600`) permutation flips vs. `6.67%` serialized LLM; `0.0%` position/verbosity bias vs. `30%–65%`; `99.44%` accuracy under `80%` correlated faults vs. `20.0%` naive majority; `100.0%` (`179/179`) minority recovery vs. `0.0%` Naive/TalkHier.

### Illustrative Monthly Unit-Economics Impact (`1,000,000 Queries/Mo @ $0.80 / 1M Tokens`)
Using exact measured per-item telemetry from [`efficiency_summary.csv`](../results/metrics/efficiency_summary.csv) and the calculator in [`app/pm_dashboard.py`](../app/pm_dashboard.py):

| Baseline Replaced | Accuracy Uplift | Token Delta / Query | Monthly Compute Savings | Customer Regressions Prevented / Mo | Compute Latency Saved / Mo |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **vs. TalkHier (Repro.)** | **`+3.73 pp`** (`71.94` vs `68.21`) | `-1,025.0` tok (`-21.6%`) | **`+$820 / mo`** | **`40,800`** broken answers avoided | **`1,687 hrs`** saved |
| **vs. AgentVerse** | **`+1.92 pp`** (`71.94` vs `70.02`) | `-425.3` tok (`-10.3%`) | **`+$340 / mo`** | **`61,100`** broken answers avoided | **`7,684 hrs`** saved |

### Honest Product Trade-Off Insight (`Proposed` vs. `ReAct`)
On `CAMERA` ad-copy (`N=861`), iterative tool-calling (`ReAct`) outperformed Proposed (`80.60%` vs. `67.32%`) because drafting inside an interactive length-checker loop iteratively trimmed characters. However, `ReAct` failed `11` long prompts exceeding `4,096` tokens, caused **`155` regressions (`3.64%`)**, and trailed Proposed on **macro accuracy (`69.79%` vs. `71.32%`)** as well as `6/8` other benchmarks (`-10.71 pp` on ML, `-6.86 pp` on Physics, `-5.56 pp` on Formal Logic). **Takeaway:** Workflow-specific tool loops beat debate for iterative formatting, whereas calibrated consensus wins on safety and general reasoning.

<p align="center">
  <img src="../results/figures/fig02_paired_accuracy_forest.png" width="48%" alt="Paired Accuracy Forest Plot" />
  <img src="../results/figures/fig15_position_verbosity_bias.png" width="48%" alt="Position and Verbosity Bias Robustness" />
</p>

---

## 5. Condensed Product Requirements Document (PRD Snippet)

| Field | Specification |
| :--- | :--- |
| **Product Feature** | Adaptive Multi-Agent Consensus & Deterministic Guardrail Controller (v2.1 → v3) |
| **Problem Statement** | Eliminate $C \to W$ quality regressions while cutting unnecessary peer-critique token overhead under 7B–14B open-weight inference budgets. |
| **In Scope** | Offline disjoint calibration (`Platt`, $\Sigma$), order-invariant set voting, `LinUCB` 4-action triage (`ACCEPT`, `REVISE`, `VERIFY_MORE`, `SUPPRESS`), deterministic schema/math/SAT verifiers, and FastAPI telemetry explorer. |
| **Out of Scope (Non-Goals)** | Test-time prompt/weight tuning, proprietary GPT-4o API dependency, and unstructured prose aggregation. |

### Core Requirements & Release Gate Criteria
- **FR-1 (Zero-Leakage Calibrator Store):** Load frozen validation-only `reliability_calibrator.json`, `correlation_matrices.json`, and `linucb_policy.json` ($\alpha=0.0$ deterministic exploitation at inference).
- **FR-2 (Fast-Path SLA Gate):** Skip revision/verification overhead when peer disagreement $< 0.18$ and mean calibrated score $\ge 7.0$ (non-deterministic tasks).
- **FR-3 (Deterministic Verifier Bypass):** Only machine-verifiable errors (`CAMERA CCV/JSON`, `SymPy` equation/SAT failures) directly trigger `Revisor` re-drafting; LLM cross-checks must win discounted panel consensus.
- **FR-4 (Order Invariance Guarantee):** Canonical evidence dicts sorted deterministically before aggregation $\implies$ `0.00%` permutation flip rate (`0/3,600`).
- **Release Gate (Verified Met):** `90/90` automated `pytest` checks passing (`results/test_suite_log.txt`), $0.00\%$ harmful regressions, positive significant pooled delta vs. TalkHier ($p < 10^{-6}$), and $\ge 20\%$ token savings.

### Prioritized v3 Roadmap (RICE Framing)

| Priority | Initiative | Expected Impact | Confidence | Effort | Rationale |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **P0** | **Hybrid Iterative Length-Trimmer in `VERIFY_MORE`** | High (`+10–13 pp` Ad-Copy) | High | Medium | Port ReAct's iterative char-trimming loop inside CAMERA `VERIFY_MORE` while retaining Proposed's `0`-regression consensus guard elsewhere. |
| **P1** | **Context-Length Budget Summarizer** | Medium (`100%` completion) | High | Low | Auto-compress landing pages exceeding `3,200` tokens so `0` items drop at `4,096` context caps (`11/872` prevented for ReAct-style prompts). |
| **P2** | **Confidence-Gated Human Escalation Webhook** | High (Enterprise SLA) | Medium | Medium | Expose `Platt` confidence scores (`98.11%` precision at top-20%) via FastAPI to route lowest-confidence `10%–15%` edge cases to human QA. |
