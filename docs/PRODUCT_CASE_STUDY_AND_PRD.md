# AI Product Case Study & PRD: Reliability-Calibrated Multi-Agent Guardrail & Routing Engine

**Product Owner / Author:** Mohith Chandra (IIM Bodh Gaya — DBM Portfolio Artifact)  
**Repository:** [MohithChandra07/Talkhier_BTP](https://github.com/MohithChandra07/Talkhier_BTP)  
**Model & Compute Baseline:** `Qwen/Qwen2.5-7B-Instruct` via `vLLM` (`NVIDIA A100-PCIE-40GB`, `T=0.0`)  
**Evaluation Scale:** `4,269` full test queries across `5` benchmarks (`9` splits) + `267` disjoint Stage-1 calibration rollouts  

---

## 1. Executive Summary (PM One-Pager)

Enterprise GenAI workflows increasingly deploy multi-agent "critique-and-revise" loops to improve LLM output quality. However, benchmarking existing multi-agent architectures (TalkHier, AgentVerse, Majority Vote, Self-Refine) on open-weight 7B models revealed a critical product reliability flaw: **multi-agent peer feedback frequently introduced silent quality regressions**, overwriting initially correct answers in **4.08%–6.11%** of queries (`174` regressions in Reproduced TalkHier, `261` in AgentVerse) while inflating token consumption **`9.5x`** over single-pass CoT (`4,739.7` vs `501.2` tokens/query).

I led the product problem framing, root-cause diagnosis, guardrail architecture redesign, and `4,269`-item statistical benchmarking of a **Leak-Free Calibrated Routing & Deterministic Guardrail Engine** that delivers:
- **Higher Quality:** **`71.94%` micro / `71.32%` macro accuracy** (`+3.72 pp` over Reproduced TalkHier, `95% CI [+2.67, +4.78]`, McNemar $p < 10^{-6}$).
- **Zero Quality Regressions:** Reduced harmful revisions from **`174 -> 0` (`0 / 4,269 = 0.00%`)** globally across all 5 benchmarks.
- **Lower Unit Economics:** Reduced tokens by **`21.6%`** (`4,739.7 -> 3,714.7` tok/query), LLM calls by **`17.7%`** (`7.08 -> 5.83`), and inference latency by **`24.0%`** (`25.28s -> 19.21s`).
- **Ad-Tech Compliance Impact (`CAMERA`, `N=872`):** Boosted Japanese search-ad policy compliance by **`+12.50 pp`** (`54.82% -> 67.32%`, $p < 10^{-6}$), cutting character-limit violations from `44.04%` to `31.08%`.

---

## 2. Problem Statement & Root-Cause Discovery

| Observed Failure Mode | Product & Business Risk | Measured Pre-Fix Evidence |
| :--- | :--- | :--- |
| **1. Harmful Revisions ($C \to W$)** | AI "double-checking" actively corrupts right answers shipped to users, destroying trust. | TalkHier flipped `174` correct answers wrong (`4.08%`); AgentVerse flipped `261` (`6.11%`). |
| **2. Overconfident Calibration** | Confidence scores cannot drive automated triage / human-in-the-loop escalation SLAs. | Raw scores showed `ECE = 0.0454` (Stage 1) and up to `0.3046` on Moral Scenarios. |
| **3. Echo-Chamber Peers ($\Sigma$)** | Paying for `4–5` peer agents buys redundant errors rather than diverse checks. | Measured pairwise error correlation $\bar{\rho} \in [0.60, 0.90]$ shrinks $K=4\text{–}5$ down to $N_{\text{eff}} = 1.08\text{–}1.43$. |
| **4. Prompt Ordering & Verbosity Bias** | Serialized feedback text causes arbitrary decision flips depending on position or length. | Serialized LLM supervisor flipped `6.67%` under permutation and `30%–65%` under position/verbosity bias. |

---

## 3. Target User Personas & Enterprise Use Cases

1. **Performance Marketing & Ad-Ops Platform PMs (`CAMERA` Ad-Copy Use Case):**
   - *Job-to-be-Done:* Auto-generate compliant search headlines ($\le 30$ weighted East Asian/ASCII characters) & descriptions ($\le 90$ chars) containing mandatory brand keywords.
   - *Value Delivered:* Deterministic schema + weighted-char verification inside `Action 2 (VERIFY_MORE)` delivered `+111` helpful fixes with `0` harmful edits (`+12.50 pp` pass rate vs. TalkHier).
2. **EdTech / Quantitative Verification Teams (`GSM8K`, `MATH-500`):**
   - *Job-to-be-Done:* Verify multi-step numerical derivations without corrupting sound calculations.
   - *Value Delivered:* Achieved `91.81%` on GSM8K (`N=1,319`) and `73.80%` on MATH-500 (`N=500`) with `0` harmful revisions via SymPy expression checks + unanimous fast-path gating.
3. **Enterprise Knowledge / Policy Compliance Teams (`MMLU`, `WikiQA`):**
   - *Job-to-be-Done:* Route routine unanimous queries cheaply (`ACCEPT`) while escalating conflicted queries safely.
   - *Value Delivered:* `LinUCB` + calibrated gating outperformed TalkHier by `+4.36 pp` on MMLU Moral Scenarios (`N=895`, $p = 0.0185$) and reached `98.11%` accuracy at top-20% calibrated confidence coverage.

---

## 4. Product Architecture & Feature Specification

### Key Functional Requirements Implemented
- **FR1 — Disjoint Offline Calibration & Policy Freeze (Zero Leakage):** Fit Platt scalers, domain correlation matrices $\Sigma$, and `LinUCB` weights strictly on `267` held-out validation/train examples (`artifacts/*.json`), preventing benchmark contamination.
- **FR2 — Unanimous Low-Disagreement Fast-Path Gate:** Automatically terminates non-deterministic queries at `ACCEPT` when peer disagreement $< 0.18$ and aggregate score $\ge 7.0$, eliminating needless compute and regression exposure.
- **FR3 — Deterministic vs. Probabilistic Escalation Split (`Action 2 VERIFY_MORE`):**
  - *Deterministic failures* (CAMERA JSON/CCV violation, SymPy arithmetic/SAT refutation) route straight to `Revisor` with structured failure diagnostics.
  - *Probabilistic LLM checks* (general MCQ/QA cross-exam) re-enter redundancy-discounted set consensus so a single noisy critique cannot hijack $A_0$.
- **FR4 — Order-Invariant Aggregation (`OrderRobustAggregator`):** Guarantees `0.00%` flip rate under critique reordering (`0 / 3,600` trials) and `0.00%` position/verbosity bias sway.

### Product Metrics & SLA Framework

| Metric Category | Metric | Baseline (`TalkHier`) | **Target System (`Proposed`)** | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **North Star Quality** | Pooled Micro Accuracy (`N=4,269`) | 68.21% | **71.94%** | **+3.72 pp** (`p < 1e-6`) |
| **Macro Generalization** | Pooled Macro Accuracy (`9` tasks) | 68.51% | **71.32%** | **+2.81 pp** |
| **Safety Guardrail** | Harmful Regression Rate ($C \to W$) | 4.08% (`174`) | **0.00% (`0`)** | **-100% regressions** |
| **Cost Efficiency** | Mean Tokens / Query | 4,739.7 | **3,714.7** | **-21.6% tokens** |
| **Latency SLA** | Mean End-to-End Latency (`8` workers) | 25.28s | **19.21s** | **-24.0% latency** |
| **Confidence Trust** | Out-of-Fold Calibration ECE | 0.0454 (raw) | **0.0157 (Platt)** | **-65.4% ECE** |

---

## 5. Competitive Trade-Off Analysis & Honest Product Insights

Comparing 7 matched architectures (`Qwen/Qwen2.5-7B-Instruct`) highlights critical product-strategy trade-offs:
- **Proposed vs. Iterative Tool Use (`ReAct`):** On `CAMERA` ad-copy (`N=861`), `ReAct` reached `80.60%` (`CCV=17.77%`) vs. Proposed's `67.32%` (`CCV=31.08%`) because `ReAct` executed inline character counting inside an iterative tool-observation draft loop. However, `ReAct` exceeded the `4,096`-token context limit on `11` long prompts, suffered **`155` harmful regressions (`3.64%`)**, and trailed Proposed in **macro accuracy (`69.79%` vs. `71.32%`)** as well as on `6/8` other tasks (e.g., MMLU ML `-10.71 pp`, Physics `-6.86 pp`, Formal Logic `-5.56 pp`).
- **Component Attribution (Multi-Domain Ablations):** On `WikiQA` (`N=243`), removing the verifier (`-3.70 pp`, $p=0.0117$), correlation discounting (`-3.29 pp`, $p=0.0386$), or switching `LinUCB` to `DQN` (`-2.88 pp`, $p=0.0391$) significantly hurts accuracy. Fixed-threshold (`A7`) and random (`A8`) controllers re-introduced `4–8` harmful regressions on Logic/Physics.

---

## 6. v3 Product Roadmap (Prioritized Next Iterations)

1. **P0 — Hybrid `ReAct`-Inside-`VERIFY_MORE` Ad-Copy Trimmer:** Combine Proposed's `0`-regression consensus safety with ReAct's iterative character-trimming tool loop inside `verify_camera_constraints` to close the `80.6%` CAMERA gap without risking non-CAMERA regressions.
2. **P1 — Context Window Budget Guard:** Add dynamic landing-page summarization when prompt length exceeds `3,200` tokens so zero queries drop at `4,096` context limits (`11/872` prevented).
3. **P2 — Selective Human-in-the-Loop Escalation API:** Use calibrated Platt posteriors (`98.11%` accuracy at top-20% / `94.39%` at top-40% coverage) to route the bottom `10%–15%` lowest-confidence queries to human reviewers via FastAPI webhook.

---

## 7. Interactive Product Explorer (Local CPU Demo)

Run the included FastAPI PM Dashboard to explore the `4,269`-item Pareto & domain matrices, model unit-economics savings, and live-test deterministic ad-copy and math guardrails:
```bash
PYTHONPATH=src uvicorn app.pm_dashboard:app --host 0.0.0.0 --port 8080
```
