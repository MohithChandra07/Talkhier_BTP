"""
Stage 1: Leak-Free Calibration, Correlation Matrix Sigma, and Counterfactual RL Policy Trainer.
TalkHier BTP — Sections 04, 08, 09, 10, 11 (Zero Test-Set Leakage Protocol)

Executes strictly on disjoint validation / dev / train splits:
  - MMLU: validation + dev splits across all 5 domains
  - WikiQA: validation split
  - CAMERA: dev split
  - GSM8K: train split subset
  - MATH: DigitalLearningGmbH/MATH-lighteval train split subset

Generates real counterfactual GPU rollouts for Actions {0: ACCEPT, 1: REVISE, 2: VERIFY_MORE, 3: SUPPRESS},
fits Platt/Isotonic calibrators & domain Sigma matrices, trains LinUCB + LightweightDQN policies,
saves frozen artifacts to artifacts/, and outputs real CSV diagnostics for Figs 7, 9, 10, 11, 16.
"""

import os
import sys
import csv
import glob
import json
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List

import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from langchain_core.messages import HumanMessage
from datasets_loader import load_dataset_manifest, MMLU_CORE_DOMAINS
from multiagent.llm import LLM
from multiagent.domain_prompts import (
    get_task_type,
    get_domain_evaluators,
    extract_task_answer,
)
from multiagent.graph_dispatch_reliable import (
    ReliableAgentNode,
    extract_score_and_choice,
)
from multiagent.verifiers import verify_camera_constraints, verify_math_reasoning, verify_mcq_or_logic
from multiagent.reliability import (
    EvaluatorReliabilityManager,
    PlattScaler,
    IsotonicCalibrator,
    compute_ece,
    compute_brier_score,
)
from multiagent.correlation import compute_pairwise_correlation, compute_effective_vote_count
from multiagent.rl_env import RefinementState, MultiAgentRefinementEnv, ACTION_NAMES
from multiagent.policy import LinUCBPolicy, LightweightDQNPolicy, FixedThresholdPolicy
from multiagent.task_scoring import evaluate_trace_round


def format_item_prompt(item: Dict[str, Any]) -> str:
    raw_prompt = item.get("question", item.get("prompt", ""))
    choices = item.get("choices", [])
    if choices:
        choices_formatted = "\n".join([f"{i}) {c}" for i, c in enumerate(choices)])
        return (
            f"Question:\n{raw_prompt}\n\n"
            f"Choices:\n{choices_formatted}\n\n"
            "Please analyze each option carefully and state 'Final Answer: Option X'."
        )
    return str(raw_prompt)


def collect_rollout_for_item(item: Dict[str, Any], llm_adapter: Any, out_dir: str) -> Dict[str, Any]:
    qid = item["question_id"]
    fpath = os.path.join(out_dir, f"calib_{qid.replace('/', '_')}.json")
    if os.path.exists(fpath):
        try:
            with open(fpath, "r") as f:
                cached = json.load(f)
            if cached.get("evaluators") and cached.get("actions"):
                return cached
        except Exception:
            pass

    dataset = item.get("dataset", "mmlu")
    domain = item.get("domain", "formal_logic")
    task_type = get_task_type(dataset)
    eval_specs = get_domain_evaluators(dataset, domain)
    prompt_text = format_item_prompt(item)
    gt = item.get("ground_truth")
    refs = item.get("references")
    kw = item.get("keywords", item.get("product", ""))

    gen_node = ReliableAgentNode(llm_adapter, name="Generator", task_type=task_type)
    rev_node = ReliableAgentNode(llm_adapter, name="Revisor", task_type=task_type, guard_harmful=True)
    eval_nodes = {
        name: ReliableAgentNode(llm_adapter, name=name, task_type=task_type, criteria=crit)
        for name, crit in eval_specs
    }

    # 1. Generate A0
    msg0, pt0, ct0 = gen_node.run_with_usage(HumanMessage(content=prompt_text))
    txt0 = msg0.content
    ans0 = extract_task_answer(txt0, task_type)
    tok0 = pt0 + ct0
    res0 = evaluate_trace_round(dataset, ans0, txt0, gt, references=refs, keyword=kw)

    # 2. Run domain evaluators in parallel
    def _run_eval(spec_name: str):
        p = (
            f"{prompt_text}\n\nProposed Answer: {ans0}\nCandidate Reasoning:\n{txt0}\n\n"
            f"Evaluate strictly according to {spec_name}. Provide 'Correctness Score: X/10'"
            + (" and 'Suggested Choice: Y'." if task_type == "mcq" else ".")
        )
        m, ept, ect = eval_nodes[spec_name].run_with_usage(HumanMessage(content=p))
        sc, sug = extract_score_and_choice(m.content, spec_name)
        return {
            "evaluator_id": spec_name,
            "raw_score": float(sc),
            "verdict": "ACCEPT" if sc >= 6.5 else "REVISE",
            "suggested_choice": sug,
            "raw_text": m.content[:350],
            "tokens": ept + ect,
        }

    with ThreadPoolExecutor(max_workers=len(eval_specs)) as ex:
        eval_reports = list(ex.map(lambda sp: _run_eval(sp[0]), eval_specs))

    tok_eval = sum(e["tokens"] for e in eval_reports)
    base_tokens = tok0 + tok_eval

    # Helper to invoke Revisor on specific critique set
    def _run_revisor(critiques: List[Dict[str, Any]], extra_note: str = ""):
        csum = "\n".join([
            f"- [{e['evaluator_id']}] Score={e['raw_score']:.1f}/10 | Verdict={e['verdict']}"
            + (f" | Suggested={e['suggested_choice']}" if e.get("suggested_choice") is not None else "")
            + f"\n  Critique: {e['raw_text'][:220]}"
            for e in critiques
        ])
        rp = (
            f"Problem:\n{prompt_text}\n\nCurrent Candidate: {ans0}\nCurrent Reasoning:\n{txt0}\n\n"
            f"Critiques:\n{csum}\n{extra_note}\nRevise ONLY if verified errors justify changing."
        )
        mr, rpt, rct = rev_node.run_with_usage(HumanMessage(content=rp))
        ans_r = extract_task_answer(mr.content, task_type) or ans0
        eval_r = evaluate_trace_round(dataset, ans_r, mr.content, gt, references=refs, keyword=kw)
        return ans_r, mr.content, bool(eval_r["is_correct"]), rpt + rct

    # 3. Counterfactual Actions (1: REVISE, 2: VERIFY_MORE, 3: SUPPRESS)
    # Action 0: ACCEPT
    act0 = {"correct": bool(res0["is_correct"]), "changed": False, "tokens": base_tokens}

    # Action 1: REVISE
    ans1, _, c1, tok1 = _run_revisor(eval_reports)
    act1 = {"correct": c1, "changed": (ans1 != ans0), "tokens": base_tokens + tok1}

    # Action 2: VERIFY_MORE (+ Revisor if verification detects error)
    if task_type == "ad_copy":
        vres = verify_camera_constraints(ans0, keyword=kw)
        v_tok = 0
    elif task_type == "math":
        vres = verify_math_reasoning(prompt_text, ans0, txt0, llm=llm_adapter)
        v_tok = vres.get("prompt_tokens", 0) + vres.get("completion_tokens", 0)
    else:
        sugs = [r["suggested_choice"] for r in eval_reports if r.get("suggested_choice") is not None and str(r["suggested_choice"]) != str(ans0)]
        comp = max(set(sugs), key=sugs.count) if sugs else None
        vres = verify_mcq_or_logic(domain, prompt_text, ans0, comp, llm=llm_adapter)
        v_tok = vres.get("prompt_tokens", 0) + vres.get("completion_tokens", 0)

    if not vres.get("is_valid", True):
        ver_note = f"Verifier Report ({vres.get('verdict')}): {vres.get('report', '')}"
        ans2, _, c2, tok2_rev = _run_revisor(eval_reports, extra_note=ver_note)
        act2 = {"correct": c2, "changed": (ans2 != ans0), "tokens": base_tokens + v_tok + tok2_rev}
    else:
        act2 = {"correct": bool(res0["is_correct"]), "changed": False, "tokens": base_tokens + v_tok}

    # Action 3: SUPPRESS outlier evaluator -> re-aggregate mean -> ACCEPT if >= 6.5 else REVISE with filtered set
    if len(eval_reports) > 2:
        # Remove evaluator deviating most from weighted consensus / lowest confidence
        med = float(np.median([e["raw_score"] for e in eval_reports]))
        outlier = max(eval_reports, key=lambda e: abs(e["raw_score"] - med))
        filtered = [e for e in eval_reports if e is not outlier]
    else:
        filtered = eval_reports
    mean_filtered = float(np.mean([e["raw_score"] for e in filtered])) if filtered else 5.0
    if mean_filtered >= 6.5:
        act3 = {"correct": bool(res0["is_correct"]), "changed": False, "tokens": base_tokens + 50}
    else:
        ans3, _, c3, tok3_rev = _run_revisor(filtered)
        act3 = {"correct": c3, "changed": (ans3 != ans0), "tokens": base_tokens + 50 + tok3_rev}

    record = {
        "question_id": qid,
        "dataset": dataset,
        "domain": domain,
        "task_type": task_type,
        "a0_correct": bool(res0["is_correct"]),
        "a0_answer": ans0,
        "base_tokens": base_tokens,
        "evaluators": eval_reports,
        "actions": {"0": act0, "1": act1, "2": act2, "3": act3},
    }
    with open(fpath, "w") as f:
        json.dump(record, f, indent=2)
    return record


def main():
    parser = argparse.ArgumentParser(description="Leak-Free Calibration & RL Policy Training")
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit_per_split", type=int, default=60)
    parser.add_argument("--out_dir", type=str, default="results/calibration_rollouts")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts")
    parser.add_argument("--metrics_dir", type=str, default="results/metrics")
    args = parser.parse_args()

    out_dir = args.out_dir
    art_dir = args.artifacts_dir
    metrics_dir = args.metrics_dir
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(art_dir, exist_ok=True)
    os.makedirs(metrics_dir, exist_ok=True)

    llm_cfg = {
        "LLM": {
            "provider": "vllm",
            "model": args.model,
            "base_url": args.base_url,
            "temperature": "0.0",
            "num_predict": "1024",
            "think": "false",
        },
        "KEYS": {"OPENAI_API_KEY": "EMPTY"},
    }
    llm_adapter = LLM(llm_cfg).llm

    # Gather disjoint calibration/training items (ZERO test overlap)
    calib_items: List[Dict[str, Any]] = []
    for d in MMLU_CORE_DOMAINS:
        calib_items.extend(load_dataset_manifest("mmlu", domain=d, split="calib", max_samples=args.limit_per_split))
    calib_items.extend(load_dataset_manifest("wikiqa", split="calib", max_samples=args.limit_per_split))
    calib_items.extend(load_dataset_manifest("camera", split="calib", max_samples=args.limit_per_split))
    calib_items.extend(load_dataset_manifest("gsm8k", split="calib", max_samples=args.limit_per_split))
    calib_items.extend(load_dataset_manifest("math", split="calib", max_samples=args.limit_per_split))

    print(f"[Stage 1] Collecting real counterfactual rollouts on {len(calib_items)} DISJOINT calibration items...")
    t0 = time.time()
    records: List[Dict[str, Any]] = []

    def _safe_collect(it):
        try:
            return collect_rollout_for_item(it, llm_adapter, out_dir)
        except Exception as exc:
            print(f"  [WARN] Skipping calibration item {it.get('item_id')}: {exc}", flush=True)
            return None

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, rec in enumerate(ex.map(_safe_collect, calib_items)):
            if rec is not None:
                records.append(rec)
            if (i + 1) % 25 == 0 or (i + 1) == len(calib_items):
                print(f"  [{i+1}/{len(calib_items)}] Calibration rollouts completed ({len(records)} ok, {time.time()-t0:.1f}s)", flush=True)

    if not records:
        raise RuntimeError("No valid calibration rollouts collected!")

    # 1. Fit Platt & Isotonic Reliability Calibrators per evaluator ID
    eval_scores: Dict[str, List[float]] = {}
    eval_labels: Dict[str, List[int]] = {}
    all_raw_probs, all_labels = [], []

    # Group error vectors by domain/dataset for Sigma estimation
    domain_err_matrices: Dict[str, List[List[int]]] = {}
    domain_eval_names: Dict[str, List[str]] = {}

    for rec in records:
        y0 = bool(rec["a0_correct"])
        dom_key = f"{rec['dataset']}_{rec['domain']}" if rec["dataset"] == "mmlu" else rec["dataset"]
        domain_err_matrices.setdefault(dom_key, [])
        domain_eval_names.setdefault(dom_key, [e["evaluator_id"] for e in rec["evaluators"]])
        row_err = []
        for e in rec["evaluators"]:
            eid = e["evaluator_id"]
            sc = float(e["raw_score"])
            v = e["verdict"]
            lbl = 1 if ((v == "ACCEPT" and y0) or (v == "REVISE" and not y0)) else 0
            eval_scores.setdefault(eid, []).append(sc)
            eval_labels.setdefault(eid, []).append(lbl)
            all_raw_probs.append(sc / 10.0)
            all_labels.append(lbl)
            row_err.append(0 if lbl == 1 else 1)
        if len(row_err) == len(domain_eval_names[dom_key]):
            domain_err_matrices[dom_key].append(row_err)

    platt_mgr = EvaluatorReliabilityManager(method="platt")
    iso_mgr = EvaluatorReliabilityManager(method="isotonic")
    global_platt = PlattScaler().fit([p * 10.0 for p in all_raw_probs] or [5.0], all_labels or [1])
    global_iso = IsotonicCalibrator().fit([p * 10.0 for p in all_raw_probs] or [5.0], all_labels or [1])
    platt_mgr.default_calibrator = global_platt
    iso_mgr.default_calibrator = global_iso

    for eid, scs in eval_scores.items():
        lbls = eval_labels[eid]
        if len(scs) >= 8 and len(set(lbls)) > 1:
            platt_mgr.fit_evaluator(eid, scs, lbls)
        else:
            platt_mgr.calibrators[eid] = global_platt
        if len(scs) >= 25 and len(set(lbls)) > 1:
            iso_mgr.fit_evaluator(eid, scs, lbls)
        else:
            iso_mgr.calibrators[eid] = global_iso

    platt_mgr.save(os.path.join(art_dir, "reliability_calibrator.json"))

    # Compute out-of-sample / pooled calibration bins for Fig 7 & Risk-Coverage for Fig 9
    all_platt_probs = []
    all_iso_probs = []
    for rec in records:
        for e in rec["evaluators"]:
            all_platt_probs.append(platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])))
            if e["evaluator_id"] in iso_mgr.calibrators:
                all_iso_probs.append(iso_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])))
            else:
                all_iso_probs.append(platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])))

    raw_ece, _ = compute_ece(all_labels, all_raw_probs, n_bins=5)
    platt_ece, _ = compute_ece(all_labels, all_platt_probs, n_bins=5)
    iso_ece, _ = compute_ece(all_labels, all_iso_probs, n_bins=5)
    print(f"[Calibration] Raw ECE={raw_ece:.4f} -> Platt ECE={platt_ece:.4f} | Isotonic ECE={iso_ece:.4f}")

    # Save 5-bin empirical reliability diagram CSV (Fig 7)
    y_arr = np.asarray(all_labels, dtype=float)
    raw_arr = np.asarray(all_raw_probs, dtype=float)
    platt_arr = np.asarray(all_platt_probs, dtype=float)
    iso_arr = np.asarray(all_iso_probs, dtype=float)
    bins = np.linspace(0.0, 1.0, 6)
    with open(os.path.join(metrics_dir, "calibration_bins.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_center", "raw_conf", "raw_acc", "platt_conf", "platt_acc", "iso_conf", "iso_acc", "raw_ece", "platt_ece", "iso_ece"])
        for b in range(5):
            lo, hi = bins[b], bins[b + 1]
            def bin_stats(arr):
                m = (arr >= lo) & (arr <= hi) if b == 4 else (arr >= lo) & (arr < hi)
                return (float(np.mean(arr[m])), float(np.mean(y_arr[m]))) if np.sum(m) > 0 else ("", "")
            rc, ra = bin_stats(raw_arr)
            pc, pa = bin_stats(platt_arr)
            ic, ia = bin_stats(iso_arr)
            w.writerow([round((lo + hi) / 2, 2), rc, ra, pc, pa, ic, ia, round(raw_ece, 4), round(platt_ece, 4), round(iso_ece, 4)])

    # Risk-Coverage Curve (Fig 9): sort items by calibrated mean confidence vs raw mean score
    item_metrics = []
    for rec in records:
        scs = [e["raw_score"] / 10.0 for e in rec["evaluators"]]
        cals = [platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])) for e in rec["evaluators"]]
        item_metrics.append({"corr": int(rec["a0_correct"]), "raw": float(np.mean(scs)), "cal": float(np.mean(cals))})
    with open(os.path.join(metrics_dir, "risk_coverage.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coverage_pct", "cal_accuracy_pct", "raw_accuracy_pct"])
        n_tot = len(item_metrics)
        sorted_cal = sorted(item_metrics, key=lambda x: x["cal"], reverse=True)
        sorted_raw = sorted(item_metrics, key=lambda x: x["raw"], reverse=True)
        for cov in np.linspace(0.2, 1.0, 9):
            k = max(1, int(round(cov * n_tot)))
            cal_acc = 100.0 * sum(x["corr"] for x in sorted_cal[:k]) / k
            raw_acc = 100.0 * sum(x["corr"] for x in sorted_raw[:k]) / k
            w.writerow([round(cov * 100, 1), round(cal_acc, 2), round(raw_acc, 2)])

    # 2. Estimate Pairwise Error Correlation Matrices Sigma per Domain
    corr_artifact: Dict[str, Any] = {}
    corr_domain_rows = []
    for dom_key, mat in sorted(domain_err_matrices.items()):
        names = domain_eval_names[dom_key]
        sig = compute_pairwise_correlation(np.asarray(mat, dtype=float))
        # Equal & calibrated typical weights for N_eff measurement
        n_eff = compute_effective_vote_count([1.0] * sig.shape[0], sig)
        off_diag = sig[~np.eye(sig.shape[0], dtype=bool)]
        mean_rho = float(np.mean(off_diag)) if len(off_diag) > 0 else 0.0
        corr_artifact[dom_key] = {"evaluator_names": names, "sigma": sig.tolist(), "n_eff": n_eff}
        corr_domain_rows.append({"domain": dom_key, "k_evaluators": sig.shape[0], "mean_rho": round(mean_rho, 4), "n_eff": round(n_eff, 3)})

    with open(os.path.join(art_dir, "correlation_matrices.json"), "w") as f:
        json.dump(corr_artifact, f, indent=2)
    with open(os.path.join(metrics_dir, "correlation_by_domain.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["domain", "k_evaluators", "mean_rho", "n_eff"])
        w.writeheader()
        w.writerows(corr_domain_rows)

    # 3. Online Contextual Bandit RL Training & Convergence Logging (Fig 16)
    env = MultiAgentRefinementEnv(c_harmful=3.0, c_token=0.35, c_flip=1.0)
    rng = random.Random(42)

    linucb = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.35)
    dqn = LightweightDQNPolicy(state_dim=7, n_actions=4, lr=0.08, gamma=0.95, epsilon=0.20)
    fixed_pol = FixedThresholdPolicy(accept_threshold=7.0, revise_threshold=4.0)

    curve_rows = []
    cum_lin, cum_dqn, cum_fix, cum_orc = [], [], [], []
    ep_idx = 0

    for pass_idx in range(3):
        shuffled = list(records)
        rng.shuffle(shuffled)
        for rec in shuffled:
            ep_idx += 1
            linucb.alpha = max(0.02, 0.35 / np.sqrt(ep_idx / 25.0 + 1.0))
            dqn.epsilon = max(0.02, 0.20 / np.sqrt(ep_idx / 25.0 + 1.0))
            dom_key = f"{rec['dataset']}_{rec['domain']}" if rec["dataset"] == "mmlu" else rec["dataset"]
            sig = np.asarray(corr_artifact.get(dom_key, {}).get("sigma", np.eye(len(rec["evaluators"]))), dtype=float)
            scs = [float(e["raw_score"]) for e in rec["evaluators"]]
            cals = [platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])) for e in rec["evaluators"]]
            off = sig.copy()
            if off.shape[0] > 1:
                np.fill_diagonal(off, -1.0)
                max_rho = float(np.max(off))
            else:
                max_rho = 0.0

            st = RefinementState(
                mean_reliability=float(np.mean(cals)) if cals else 0.5,
                var_reliability=float(np.var(cals)) if cals else 0.0,
                disagreement_index=float(np.clip(max(
                    np.std(scs) / 5.0 if scs else 0.0,
                    0.55 * (2.0 * min(sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"])), 1.0 - sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"]))) if sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) < len(rec["evaluators"]) else 0.85)
                    + 0.45 * (sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"]))),
                ), 0.0, 1.0)),
                max_correlation=max_rho,
                aggregate_score=float(np.mean(scs)) if scs else 5.0,
                cumulative_tokens=int(rec["base_tokens"]),
                round_index=0,
            )

            # Compute true observed rewards for each counterfactual arm
            arm_rewards = {}
            for a_id in (0, 1, 2, 3):
                act_info = rec["actions"][str(a_id)]
                arm_rewards[a_id] = env.compute_reward(
                    final_correct=bool(act_info["correct"]),
                    a0_correct=bool(rec["a0_correct"]),
                    answer_changed=bool(act_info["changed"]),
                    cumulative_tokens=int(act_info["tokens"]),
                )
            oracle_r = max(arm_rewards.values())

            # Online LinUCB step
            a_lin = linucb.select_action(st)
            r_lin = arm_rewards[a_lin]
            linucb.update(st, a_lin, r_lin)

            # Online DQN step
            a_dqn = dqn.select_action(st)
            r_dqn = arm_rewards[a_dqn]
            dqn.update(st, a_dqn, r_dqn)

            # Fixed baseline step
            a_fix = fixed_pol.select_action(st)
            r_fix = arm_rewards[a_fix]

            cum_lin.append(r_lin)
            cum_dqn.append(r_dqn)
            cum_fix.append(r_fix)
            cum_orc.append(oracle_r)

            curve_rows.append({
                "episode": ep_idx,
                "linucb_reward": round(r_lin, 4),
                "linucb_cum_mean": round(float(np.mean(cum_lin)), 4),
                "dqn_cum_mean": round(float(np.mean(cum_dqn)), 4),
                "fixed_cum_mean": round(float(np.mean(cum_fix)), 4),
                "oracle_cum_mean": round(float(np.mean(cum_orc)), 4),
                "linucb_regret": round(float(np.sum(cum_orc) - np.sum(cum_lin)), 4),
                "linucb_action": ACTION_NAMES[a_lin],
                "fixed_action": ACTION_NAMES[a_fix],
            })

    with open(os.path.join(metrics_dir, "rl_training_curve.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    # Counterfactual full-arm warm-start refinement for clean exploitation at frozen test time
    for epoch in range(2):
        for rec in list(records):
            dom_key = f"{rec['dataset']}_{rec['domain']}" if rec["dataset"] == "mmlu" else rec["dataset"]
            sig = np.asarray(corr_artifact.get(dom_key, {}).get("sigma", np.eye(len(rec["evaluators"]))), dtype=float)
            scs = [float(e["raw_score"]) for e in rec["evaluators"]]
            cals = [platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])) for e in rec["evaluators"]]
            off = sig.copy()
            max_rho = float(np.max(off - np.eye(off.shape[0]))) if off.shape[0] > 1 else 0.0
            st = RefinementState(
                mean_reliability=float(np.mean(cals)) if cals else 0.5,
                var_reliability=float(np.var(cals)) if cals else 0.0,
                disagreement_index=float(np.clip(max(
                    np.std(scs) / 5.0 if scs else 0.0,
                    0.55 * (2.0 * min(sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"])), 1.0 - sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"]))) if sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) < len(rec["evaluators"]) else 0.85)
                    + 0.45 * (sum(1 for e in rec["evaluators"] if e.get("verdict") == "REVISE" or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))) / max(1, len(rec["evaluators"]))),
                ), 0.0, 1.0)),
                max_correlation=max_rho,
                aggregate_score=float(np.mean(scs)) if scs else 5.0,
                cumulative_tokens=int(rec["base_tokens"]),
                round_index=0,
            )
            for a_id in (0, 1, 2, 3):
                info = rec["actions"][str(a_id)]
                rew = env.compute_reward(
                    final_correct=bool(info["correct"]),
                    a0_correct=bool(rec["a0_correct"]),
                    answer_changed=bool(info["changed"]),
                    cumulative_tokens=int(info["tokens"]),
                )
                linucb.update(st, a_id, rew)
                dqn.update(st, a_id, rew)

    # Deterministic pure exploitation at frozen test deployment (zero random exploration)
    linucb.alpha = 0.0
    dqn.epsilon = 0.0
    linucb.save(os.path.join(art_dir, "linucb_policy.json"))
    dqn.save(os.path.join(art_dir, "dqn_policy.json"))

    print("\n[Stage 1 Complete]")
    print(f"  Online LinUCB Mean Reward : {np.mean(cum_lin):.4f}")
    print(f"  Online DQN Mean Reward    : {np.mean(cum_dqn):.4f}")
    print(f"  Fixed Threshold Mean Rew  : {np.mean(cum_fix):.4f}")
    print(f"  Artifacts saved in        : {art_dir}/")


if __name__ == "__main__":
    main()
