# Eliminating Silent Quality Regressions in Multi-Agent Reasoning via Calibrated Consensus, Redundancy Discounting, and Adaptive Verification

**Mohith Chandra Gugulothu (2403CS04) · Aashish Devatiya (2403CS03)**  
*BTP Research Project | Code & Raw Traces: https://github.com/MohithChandra07/Talkhier_BTP*

## 1. Research Summary
- **Primary Matched Evaluation (`Qwen/Qwen2.5-7B-Instruct`, `N = 4,269`):** `Proposed` achieves **71.94%** micro / **71.32%** macro with **0 harmful regressions** (vs. TalkHier `68.21%` / `174` regressions, `+3.72 pp`, Holm $p<10^-4$, `-21.6%` tokens, `-24.0%` latency).
- **Gain Attribution & Ex-CAMERA (`N = 3,397`):** `CAMERA` (`+109`) + `Moral Scenarios` (`+39`) account for `93.08%` of net gain over TalkHier; excluding CAMERA, `Proposed` (`73.12%`) still significantly beats `TalkHier` (`71.65%`, $p=0.0125$), `AgentVerse` (`70.71%`, $p=2.5\times10^-5$), and `ReAct` (`72.00%`, $p=0.0216$, `0` vs `155` regressions).
- **2024–2026 SOTA Matched (`N = 940`):** `Proposed` (`71.91%`, `0` harm) beats `Optima` (`+5.64 pp`), `TalkHier` (`+3.83 pp`), `AgentPrune` (`+3.72 pp`), `AgentDropout` (`+3.30 pp`), `MasRouter` (`+2.45 pp`), and matches `ConfRouter/UA-MAS` (`72.23%`, `34` regressions vs `0`).
- **5-Fold CV LinUCB (`N = 267`):** Held-out reward **0.506** (`81.62%` acc, `0.0%` harm) outperforms Fixed Threshold (`0.4757`) and DQN (`0.4524`).
- **Formatted 2-Page Academic PDF:** [`results/TalkHier_BTP_2Page_Project_Writeup.pdf`](../results/TalkHier_BTP_2Page_Project_Writeup.pdf)
