"""
Deep Research Analytics & Diagnostic Validation Suite
TalkHier BTP — Reviewer Requirements 1, 2, 6, 7, 8

Outputs cleanly from raw experimental traces & Stage-1 validation rollouts:
1. results/metrics/gain_attribution_decomposition.csv   (Req 1: 93% CAMERA+Moral attribution & with/without CAMERA)
2. results/metrics/math_logic_failure_audit.csv         (Req 1: root-cause trace telemetry on Math & Formal Logic)
3. results/metrics/react_fair_comparison.csv            (Req 2: Exact N=4,258 matched vs N=4,269 ITT vs ex-CAMERA)
4. results/metrics/natural_llm_minority_audit.csv       (Req 7: Real natural LLM minority recovery from 4,269 traces)
5. results/metrics/linucb_cv_and_policies.csv           (Req 8: 5-fold Train vs Held-Out CV across decision policies)
6. results/metrics/linucb_sensitivity_pareto.csv        (Req 8: Sensitivity & Acc-Token Pareto across alpha, c_harm, c_tok)
7. artifacts/gptswarm_edge_weights.json                 (Req 4: Validation-only evaluator utilities for GPTSwarm/Dropout)
"""

import csv
import glob
import json
import math
import os
import random
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from multiagent.correlation import compute_pairwise_correlation
from multiagent.policy import FixedThresholdPolicy, LightweightDQNPolicy, LinUCBPolicy
from multiagent.reliability import EvaluatorReliabilityManager, PlattScaler
from multiagent.rl_env import ACTION_NAMES, MultiAgentRefinementEnv, RefinementState
from multiagent.task_scoring import evaluate_trace_round


def _wilson_ci(k: int, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4 * n)) / n)) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


def _load_correctness_and_traces(run_dir: str) -> Dict[str, Dict[str, Any]]:
    out = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(p, "r") as f:
            tr = json.load(f)
        iid = str(tr.get("item_id", os.path.basename(p)))
        ds = str(tr.get("dataset", "")).lower().strip()
        crs = tr.get("candidate_rounds", [])
        rf_raw = str(crs[-1].get("raw_text", "")) if crs else ""
        r0_raw = str(crs[0].get("raw_text", "")) if crs else ""
        a0_ans = crs[0].get("answer", "") if crs else ""
        if ds in ("gsm8k", "math", "math500") and len(crs) > 1:
            if any(ph in rf_raw.lower() for ph in ["no changes are necessary", "original answer remains", "remains accurate", "original answer was correct"]) and "\\boxed{" not in rf_raw:
                rf_raw = r0_raw
        ev_a0 = evaluate_trace_round(ds, a0_ans, r0_raw, tr.get("ground_truth"), references=tr.get("references"), keyword=tr.get("keyword", ""))
        ev_fin = evaluate_trace_round(ds, tr.get("final_answer"), rf_raw, tr.get("ground_truth"), references=tr.get("references"), keyword=tr.get("keyword", ""))
        out[iid] = {
            "trace": tr,
            "a0_ok": int(bool(ev_a0.get("is_correct"))),
            "fin_ok": int(bool(ev_fin.get("is_correct"))),
        }
    return out


def build_validation_graph_weights(rollouts_dir: str, artifacts_dir: str) -> None:
    """Computes validation-only per-role reliability utilities for GPTSwarm & AgentDropout (zero test leakage)."""
    files = sorted(glob.glob(os.path.join(rollouts_dir, "*.json")))
    stats: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for p in files:
        with open(p, "r") as f:
            rec = json.load(f)
        ds = str(rec.get("dataset", "")).lower()
        dom = str(rec.get("domain", "")).lower()
        dom_key = f"{ds}_{dom}" if ds == "mmlu" else ds
        y0 = bool(rec.get("a0_correct"))
        for e in rec.get("evaluators", []):
            eid = str(e.get("evaluator_id", ""))
            v = str(e.get("verdict", "ACCEPT"))
            correct_judge = int((v == "ACCEPT" and y0) or (v == "REVISE" and not y0))
            stats[dom_key][eid].append(correct_judge)

    weights = {}
    for dom_key, eval_map in sorted(stats.items()):
        weights[dom_key] = {eid: round(float(np.mean(vals)), 4) for eid, vals in eval_map.items()}
    os.makedirs(artifacts_dir, exist_ok=True)
    with open(os.path.join(artifacts_dir, "gptswarm_edge_weights.json"), "w") as f:
        json.dump(weights, f, indent=2)
    print(f"[GPTSwarm] Saved disjoint validation edge weights for {len(weights)} domains -> {artifacts_dir}/gptswarm_edge_weights.json")


def analyze_gain_attribution_and_react(runs_dir: str, out_dir: str) -> None:
    """Req 1 & Req 2: 93% gain decomposition, With/Without CAMERA, & fair ReAct intersection vs ITT."""
    splits = [
        ("camera", "camera"),
        ("mmlu_formal_logic", "mmlu_formal_logic"),
        ("mmlu_college_physics", "mmlu_college_physics"),
        ("mmlu_machine_learning", "mmlu_machine_learning"),
        ("mmlu_us_foreign_policy", "mmlu_us_foreign_policy"),
        ("mmlu_moral_scenarios", "mmlu_moral_scenarios"),
        ("wikiqa", "wikiqa"),
        ("gsm8k", "gsm8k"),
        ("math", "math"),
    ]
    methods = ["proposed", "talkhier", "single", "self_refine", "majority", "agentverse", "react"]
    loaded: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for sp_prefix, _ in splits:
        for m in methods:
            rdir = os.path.join(runs_dir, f"{sp_prefix}_{m}_A0_seed0")
            if os.path.isdir(rdir):
                loaded[sp_prefix][m] = _load_correctness_and_traces(rdir)

    # 1. Domain-by-domain delta vs TalkHier attribution
    attr_rows = []
    tot_net_items = 0
    for sp_prefix, label in splits:
        pmap = loaded[sp_prefix].get("proposed", {})
        tmap = loaded[sp_prefix].get("talkhier", {})
        common = sorted(set(pmap.keys()) & set(tmap.keys()))
        p_wins = sum(pmap[i]["fin_ok"] for i in common)
        t_wins = sum(tmap[i]["fin_ok"] for i in common)
        net = p_wins - t_wins
        tot_net_items += net
        p_help = sum(1 for i in common if pmap[i]["a0_ok"] == 0 and pmap[i]["fin_ok"] == 1)
        p_harm = sum(1 for i in common if pmap[i]["a0_ok"] == 1 and pmap[i]["fin_ok"] == 0)
        t_help = sum(1 for i in common if tmap[i]["a0_ok"] == 0 and tmap[i]["fin_ok"] == 1)
        t_harm = sum(1 for i in common if tmap[i]["a0_ok"] == 1 and tmap[i]["fin_ok"] == 0)
        attr_rows.append({
            "split": label,
            "n_items": len(common),
            "proposed_correct": p_wins,
            "talkhier_correct": t_wins,
            "net_item_gain_vs_talkhier": net,
            "proposed_helpful": p_help,
            "proposed_harmful": p_harm,
            "talkhier_helpful": t_help,
            "talkhier_harmful": t_harm,
        })
    for r in attr_rows:
        r["share_of_total_net_gain_pct"] = round(100.0 * r["net_item_gain_vs_talkhier"] / max(1, tot_net_items), 2)

    with open(os.path.join(out_dir, "gain_attribution_decomposition.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(attr_rows[0].keys()))
        w.writeheader()
        w.writerows(attr_rows)

    # 2. Fair Subset Regimes: Full N=4,269 ITT vs Ex-CAMERA (N=3,397) vs Paired-Complete (N=4,258)
    regimes = [
        ("ALL_POOLED_ITT_4269", [s for s, _ in splits], True),
        ("WITHOUT_CAMERA_3397", [s for s, _ in splits if s != "camera"], True),
        ("CAMERA_ONLY_872_ITT", ["camera"], True),
        ("CAMERA_ONLY_861_SHARED", ["camera"], False),
        ("ALL_SHARED_PAIRED_4258", [s for s, _ in splits], False),
    ]
    fair_rows = []
    for reg_name, sp_list, itt_fill_zero in regimes:
        # Collect anchor item list from Proposed
        for base_m in ["talkhier", "single", "self_refine", "majority", "agentverse", "react"]:
            yp, yb = [], []
            tok_p, tok_b = [], []
            missing_b = 0
            for sp in sp_list:
                pmap = loaded[sp].get("proposed", {})
                bmap = loaded[sp].get(base_m, {})
                for iid in sorted(pmap.keys()):
                    if iid in bmap:
                        yp.append(pmap[iid]["fin_ok"])
                        yb.append(bmap[iid]["fin_ok"])
                        tp = pmap[iid]["trace"]
                        tb = bmap[iid]["trace"]
                        tok_p.append(int(tp.get("prompt_tokens", 0)) + int(tp.get("completion_tokens", 0)))
                        tok_b.append(int(tb.get("prompt_tokens", 0)) + int(tb.get("completion_tokens", 0)))
                    elif itt_fill_zero:
                        missing_b += 1
                        yp.append(pmap[iid]["fin_ok"])
                        yb.append(0)
                        tp = pmap[iid]["trace"]
                        tok_p.append(int(tp.get("prompt_tokens", 0)) + int(tp.get("completion_tokens", 0)))
                        tok_b.append(4096)

            yp_a, yb_a = np.asarray(yp), np.asarray(yb)
            b_win = int(np.sum((yp_a == 1) & (yb_a == 0)))
            c_win = int(np.sum((yp_a == 0) & (yb_a == 1)))
            disc = b_win + c_win
            pval = float(binomtest(b_win, n=disc, p=0.5).pvalue) if disc > 0 else 1.0
            fair_rows.append({
                "regime": reg_name,
                "comparator": base_m,
                "n_items": len(yp),
                "missing_as_fail": missing_b,
                "proposed_acc_pct": round(100.0 * float(np.mean(yp_a)), 2),
                "comparator_acc_pct": round(100.0 * float(np.mean(yb_a)), 2),
                "delta_pp": round(100.0 * float(np.mean(yp_a) - np.mean(yb_a)), 2),
                "mcnemar_b_prop": b_win,
                "mcnemar_c_comp": c_win,
                "mcnemar_p": round(pval, 6),
                "prop_mean_tokens": round(float(np.mean(tok_p)), 1),
                "comp_mean_tokens": round(float(np.mean(tok_b)), 1),
            })

    with open(os.path.join(out_dir, "react_fair_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fair_rows[0].keys()))
        w.writeheader()
        w.writerows(fair_rows)

    # 3. Root-Cause Audit on Math, GSM8K & Formal Logic (Req 1 second half)
    ml_rows = []
    for sp in ("gsm8k", "math", "mmlu_formal_logic", "mmlu_college_physics", "mmlu_machine_learning", "mmlu_moral_scenarios", "wikiqa", "camera"):
        pmap = loaded[sp].get("proposed", {})
        if not pmap:
            continue
        n_tot = len(pmap)
        wrong_a0 = [v for v in pmap.values() if v["a0_ok"] == 0]
        fast_path_wrong = 0
        verify_triggered_wrong = 0
        revise_triggered_wrong = 0
        unanimous_wrong_score_ge7 = 0
        for v in wrong_a0:
            tr = v["trace"]
            dlog = tr.get("decision_log", [])
            acts = [d.get("action_name") for d in dlog]
            scores = [float(e.get("raw_score", 5.0)) for e in tr.get("evaluators", []) if e.get("round", 0) == 0 and e.get("evaluator_id") != "Specialist_Verifier_Action2"]
            mean_sc = float(np.mean(scores)) if scores else 5.0
            if mean_sc >= 7.0:
                unanimous_wrong_score_ge7 += 1
            if acts == ["ACCEPT"]:
                fast_path_wrong += 1
            if "VERIFY_MORE" in acts:
                verify_triggered_wrong += 1
            if "REVISE" in acts:
                revise_triggered_wrong += 1
        ml_rows.append({
            "split": sp,
            "n_total": n_tot,
            "n_wrong_a0": len(wrong_a0),
            "wrong_a0_endorsed_score_ge7": unanimous_wrong_score_ge7,
            "wrong_a0_fastpath_accept": fast_path_wrong,
            "wrong_a0_verify_more_called": verify_triggered_wrong,
            "wrong_a0_revise_called": revise_triggered_wrong,
            "wrong_a0_pct_bypassed_by_accept": round(100.0 * fast_path_wrong / max(1, len(wrong_a0)), 2),
        })

    with open(os.path.join(out_dir, "math_logic_failure_audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ml_rows[0].keys()))
        w.writeheader()
        w.writerows(ml_rows)
    print(f"[DeepAudit] Saved gain_attribution_decomposition.csv, react_fair_comparison.csv, math_logic_failure_audit.csv -> {out_dir}/")


def analyze_natural_llm_minority(runs_dir: str, out_dir: str) -> None:
    """Req 7: Empirical audit of natural minority-evaluator disagreement on real saved MCQ traces (NO synthetic oracle!)."""
    rows = []
    for sp in ("mmlu_formal_logic", "mmlu_college_physics", "mmlu_machine_learning", "mmlu_us_foreign_policy", "mmlu_moral_scenarios", "wikiqa"):
        pmap = _load_correctness_and_traces(os.path.join(runs_dir, f"{sp}_proposed_A0_seed0"))
        tmap = _load_correctness_and_traces(os.path.join(runs_dir, f"{sp}_talkhier_A0_seed0"))
        mmap = _load_correctness_and_traces(os.path.join(runs_dir, f"{sp}_majority_A0_seed0"))
        common = sorted(set(pmap.keys()) & set(tmap.keys()) & set(mmap.keys()))

        # Case A: Split panel where A0 is wrong and >=1 evaluator rightly flags REVISE with suggested_choice==gt
        # Case B: Split panel where A0 is right and >=1 evaluator wrongly flags REVISE
        split_wrong_a0_with_right_minority = []
        split_right_a0_with_wrong_majority = []

        for iid in common:
            tr = pmap[iid]["trace"]
            gt = str(tr.get("ground_truth", ""))
            r0_evals = [e for e in tr.get("evaluators", []) if e.get("round", 0) == 0 and e.get("evaluator_id") != "Specialist_Verifier_Action2"]
            n_rev = sum(1 for e in r0_evals if e.get("verdict") == "REVISE")
            if pmap[iid]["a0_ok"] == 0 and 1 <= n_rev < len(r0_evals):
                if any(str(e.get("suggested_choice")) == gt for e in r0_evals):
                    split_wrong_a0_with_right_minority.append(iid)
            elif pmap[iid]["a0_ok"] == 1 and n_rev >= max(2, len(r0_evals) // 2):
                split_right_a0_with_wrong_majority.append(iid)

        def _rate(id_list, mp):
            return round(100.0 * sum(mp[i]["fin_ok"] for i in id_list) / len(id_list), 2) if id_list else ""

        rows.append({
            "split": sp,
            "n_wrong_a0_dissent_gt_cases": len(split_wrong_a0_with_right_minority),
            "proposed_recovers_pct": _rate(split_wrong_a0_with_right_minority, pmap),
            "talkhier_recovers_pct": _rate(split_wrong_a0_with_right_minority, tmap),
            "majority_recovers_pct": _rate(split_wrong_a0_with_right_minority, mmap),
            "n_right_a0_noisy_critique_cases": len(split_right_a0_with_wrong_majority),
            "proposed_retains_pct": _rate(split_right_a0_with_wrong_majority, pmap),
            "talkhier_retains_pct": _rate(split_right_a0_with_wrong_majority, tmap),
            "majority_retains_pct": _rate(split_right_a0_with_wrong_majority, mmap),
        })

    with open(os.path.join(out_dir, "natural_llm_minority_audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[NaturalMinority] Saved natural_llm_minority_audit.csv -> {out_dir}/")


def _extract_state(rec: Dict[str, Any], platt_mgr: EvaluatorReliabilityManager, corr_artifact: Dict[str, Any]) -> RefinementState:
    dom_key = f"{rec['dataset']}_{rec['domain']}" if rec["dataset"] == "mmlu" else rec["dataset"]
    sig = np.asarray(corr_artifact.get(dom_key, {}).get("sigma", np.eye(len(rec["evaluators"]))), dtype=float)
    scs = [float(e["raw_score"]) for e in rec["evaluators"]]
    cals = [platt_mgr.predict_proba(e["evaluator_id"], float(e["raw_score"])) for e in rec["evaluators"]]
    max_rho = float(np.max(sig - np.eye(sig.shape[0]))) if sig.shape[0] > 1 else 0.0
    n_ev = max(1, len(rec["evaluators"]))
    n_rev = sum(
        1 for e in rec["evaluators"]
        if e.get("verdict") == "REVISE"
        or (rec.get("task_type") == "mcq" and e.get("suggested_choice") is not None and str(rec.get("a0_answer", "")).isdigit() and int(e["suggested_choice"]) != int(rec["a0_answer"]))
    )
    rev_frac = n_rev / n_ev
    split_d = 2.0 * min(rev_frac, 1.0 - rev_frac) if n_rev < n_ev else 0.85
    disag = float(np.clip(max(np.std(scs) / 5.0 if scs else 0.0, 0.55 * split_d + 0.45 * rev_frac), 0.0, 1.0))
    return RefinementState(
        mean_reliability=float(np.mean(cals)) if cals else 0.5,
        var_reliability=float(np.var(cals)) if cals else 0.0,
        disagreement_index=disag,
        max_correlation=max_rho,
        aggregate_score=float(np.mean(scs)) if scs else 5.0,
        cumulative_tokens=int(rec["base_tokens"]),
        round_index=0,
    )


def analyze_linucb_cv_and_sensitivity(rollouts_dir: str, artifacts_dir: str, out_dir: str) -> None:
    """Req 8: Disjoint 5-fold CV (train vs held-out reward), policy benchmarks, & sensitivity Pareto sweep."""
    files = sorted(glob.glob(os.path.join(rollouts_dir, "*.json")))
    records = [json.load(open(p, "r")) for p in files]
    if not records:
        return

    platt_mgr = EvaluatorReliabilityManager.load(os.path.join(artifacts_dir, "reliability_calibrator.json"))
    with open(os.path.join(artifacts_dir, "correlation_matrices.json"), "r") as f:
        corr_artifact = json.load(f)

    # 1. 5-Fold Cross Validation over policies
    rng = random.Random(2026)
    shuffled = list(records)
    rng.shuffle(shuffled)
    folds = [shuffled[i::5] for i in range(5)]
    env = MultiAgentRefinementEnv(c_harmful=3.0, c_token=0.35, c_flip=1.0)

    policy_names = ["LinUCB (alpha=0.35->0.0)", "LightweightDQN", "FixedThreshold", "Always_ACCEPT", "Always_VERIFY_MORE", "Always_REVISE", "Random_Policy", "Oracle_UpperBound"]
    cv_stats = {pn: {"train_rew": [], "val_rew": [], "val_acc": [], "val_harm": [], "val_tok": [], "acts": [0, 0, 0, 0]} for pn in policy_names}

    for fold_idx in range(5):
        val_set = folds[fold_idx]
        train_set = [r for k, fd in enumerate(folds) if k != fold_idx for r in fd]

        lin = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.35)
        dqn = LightweightDQNPolicy(state_dim=7, n_actions=4, lr=0.08, gamma=0.95, epsilon=0.20)
        fix = FixedThresholdPolicy(accept_threshold=7.0, revise_threshold=4.0)

        for pass_i in range(3):
            for rec in train_set:
                st = _extract_state(rec, platt_mgr, corr_artifact)
                for aid in (0, 1, 2, 3):
                    info = rec["actions"][str(aid)]
                    rew = env.compute_reward(bool(info["correct"]), bool(rec["a0_correct"]), bool(info["changed"]), int(info["tokens"]))
                    lin.update(st, aid, rew)
                    dqn.update(st, aid, rew)
        lin.alpha = 0.0
        dqn.epsilon = 0.0

        def _eval_pol(pol_name: str, subset: List[Dict[str, Any]], is_val: bool):
            rews, accs, harms, toks = [], [], [], []
            for idx_item, rec in enumerate(subset):
                st = _extract_state(rec, platt_mgr, corr_artifact)
                arm_r = {a: env.compute_reward(bool(rec["actions"][str(a)]["correct"]), bool(rec["a0_correct"]), bool(rec["actions"][str(a)]["changed"]), int(rec["actions"][str(a)]["tokens"])) for a in (0, 1, 2, 3)}
                if pol_name.startswith("LinUCB"):
                    a = lin.select_action(st)
                elif pol_name == "LightweightDQN":
                    a = dqn.select_action(st)
                elif pol_name == "FixedThreshold":
                    a = fix.select_action(st)
                elif pol_name == "Always_ACCEPT":
                    a = 0
                elif pol_name == "Always_VERIFY_MORE":
                    a = 2
                elif pol_name == "Always_REVISE":
                    a = 1
                elif pol_name == "Random_Policy":
                    a = (fold_idx + idx_item) % 4
                else:
                    a = max(arm_r.items(), key=lambda kv: kv[1])[0]
                info = rec["actions"][str(a)]
                rews.append(arm_r[a])
                accs.append(int(bool(info["correct"])))
                harms.append(int(bool(rec["a0_correct"]) and (not bool(info["correct"])) and bool(info["changed"])))
                toks.append(int(info["tokens"]))
                if is_val:
                    cv_stats[pol_name]["acts"][a] += 1
            return float(np.mean(rews)), 100.0 * float(np.mean(accs)), 100.0 * float(np.mean(harms)), float(np.mean(toks))

        for pn in policy_names:
            tr_r, _, _, _ = _eval_pol(pn, train_set, False)
            va_r, va_acc, va_harm, va_tok = _eval_pol(pn, val_set, True)
            cv_stats[pn]["train_rew"].append(tr_r)
            cv_stats[pn]["val_rew"].append(va_r)
            cv_stats[pn]["val_acc"].append(va_acc)
            cv_stats[pn]["val_harm"].append(va_harm)
            cv_stats[pn]["val_tok"].append(va_tok)

    cv_rows = []
    for pn in policy_names:
        d = cv_stats[pn]
        tot_a = max(1, sum(d["acts"]))
        cv_rows.append({
            "policy": pn,
            "train_reward_mean": round(float(np.mean(d["train_rew"])), 4),
            "heldout_reward_mean": round(float(np.mean(d["val_rew"])), 4),
            "heldout_reward_std": round(float(np.std(d["val_rew"])), 4),
            "heldout_accuracy_pct": round(float(np.mean(d["val_acc"])), 2),
            "heldout_harm_pct": round(float(np.mean(d["val_harm"])), 2),
            "heldout_mean_tokens": round(float(np.mean(d["val_tok"])), 1),
            "pct_ACCEPT": round(100.0 * d["acts"][0] / tot_a, 1),
            "pct_REVISE": round(100.0 * d["acts"][1] / tot_a, 1),
            "pct_VERIFY_MORE": round(100.0 * d["acts"][2] / tot_a, 1),
            "pct_SUPPRESS": round(100.0 * d["acts"][3] / tot_a, 1),
        })
    with open(os.path.join(out_dir, "linucb_cv_and_policies.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cv_rows[0].keys()))
        w.writeheader()
        w.writerows(cv_rows)

    # 2. Sensitivity & Accuracy-Cost Pareto Sweep (train 70% / heldout 30%)
    split_pt = int(len(shuffled) * 0.7)
    tr_s, ho_s = shuffled[:split_pt], shuffled[split_pt:]
    sens_rows = []
    for c_harm in (0.5, 1.5, 3.0, 5.0):
        for c_tok in (0.05, 0.20, 0.35, 0.75):
            e_sw = MultiAgentRefinementEnv(c_harmful=c_harm, c_token=c_tok, c_flip=1.0)
            for test_alpha in (0.0, 0.35):
                if c_harm != 3.0 and test_alpha != 0.0:
                    continue
                pol = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.35)
                for _ in range(3):
                    for rec in tr_s:
                        st = _extract_state(rec, platt_mgr, corr_artifact)
                        for a in (0, 1, 2, 3):
                            info = rec["actions"][str(a)]
                            pol.update(st, a, e_sw.compute_reward(bool(info["correct"]), bool(rec["a0_correct"]), bool(info["changed"]), int(info["tokens"])))
                pol.alpha = test_alpha
                ho_rew, ho_acc, ho_harm, ho_tok = [], [], [], []
                for rec in ho_s:
                    st = _extract_state(rec, platt_mgr, corr_artifact)
                    a = pol.select_action(st)
                    info = rec["actions"][str(a)]
                    ho_rew.append(e_sw.compute_reward(bool(info["correct"]), bool(rec["a0_correct"]), bool(info["changed"]), int(info["tokens"])))
                    ho_acc.append(int(bool(info["correct"])))
                    ho_harm.append(int(bool(rec["a0_correct"]) and (not bool(info["correct"])) and bool(info["changed"])))
                    ho_tok.append(int(info["tokens"]))
                sens_rows.append({
                    "c_harmful": c_harm,
                    "c_token": c_tok,
                    "eval_alpha": test_alpha,
                    "heldout_reward": round(float(np.mean(ho_rew)), 4),
                    "heldout_accuracy_pct": round(100.0 * float(np.mean(ho_acc)), 2),
                    "heldout_harm_pct": round(100.0 * float(np.mean(ho_harm)), 2),
                    "heldout_mean_tokens": round(float(np.mean(ho_tok)), 1),
                })

    with open(os.path.join(out_dir, "linucb_sensitivity_pareto.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
        w.writeheader()
        w.writerows(sens_rows)
    print(f"[LinUCB-Analysis] Saved linucb_cv_and_policies.csv & linucb_sensitivity_pareto.csv -> {out_dir}/")


def analyze_2025_sota_matched(raw_dir: str, raw_2025_dir: str, out_dir: str) -> None:
    """Req 4: Strict matched comparison on identical unseen items across 7 core + 6 2025-2026 SOTA MAS methods."""
    if not os.path.isdir(raw_2025_dir):
        return
    from statsmodels.stats.multitest import multipletests

    splits = [
        ("mmlu_formal_logic", "mmlu_formal_logic"),
        ("mmlu_college_physics", "mmlu_college_physics"),
        ("mmlu_machine_learning", "mmlu_machine_learning"),
        ("mmlu_us_foreign_policy", "mmlu_us_foreign_policy"),
        ("mmlu_moral_scenarios", "mmlu_moral_scenarios"),
        ("wikiqa", "wikiqa"),
        ("camera", "camera"),
        ("gsm8k", "gsm8k"),
        ("math", "math"),
    ]
    core_methods = ["proposed", "talkhier", "single", "self_refine", "majority", "react", "agentverse"]
    new_methods = ["agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter"]
    all_methods = core_methods + new_methods

    loaded: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    matched_ids_by_split: Dict[str, List[str]] = {}

    for sp, _ in splits:
        avail_sets = []
        for m in all_methods:
            base_dir = raw_dir if m in core_methods else raw_2025_dir
            rdir = os.path.join(base_dir, f"{sp}_{m}_A0_seed0")
            if os.path.isdir(rdir):
                mp = _load_correctness_and_traces(rdir)
                if mp:
                    loaded[sp][m] = mp
                    if m in new_methods:
                        avail_sets.append(set(mp.keys()))
        if avail_sets:
            common = set.intersection(*avail_sets)
            # Also intersect with core methods present on this split
            for cm in ("proposed", "talkhier"):
                if cm in loaded[sp]:
                    common &= set(loaded[sp][cm].keys())
            matched_ids_by_split[sp] = sorted(common)

    valid_splits = [sp for sp, _ in splits if matched_ids_by_split.get(sp)]
    if not valid_splits:
        return

    by_dom_rows = []
    pooled_yp: Dict[str, List[int]] = defaultdict(list)
    pooled_base_prop: Dict[str, List[int]] = defaultdict(list)
    meth_meta: Dict[str, Dict[str, Any]] = defaultdict(lambda: {"acc_list": [], "help": 0, "harm": 0, "tok": [], "calls": [], "lat": []})

    for sp in valid_splits:
        ids = matched_ids_by_split[sp]
        for m in all_methods:
            mp = loaded[sp].get(m)
            if not mp:
                continue
            sub = [mp[i] for i in ids if i in mp]
            if not sub:
                continue
            acc = 100.0 * float(np.mean([v["fin_ok"] for v in sub]))
            hlp = sum(1 for v in sub if v["a0_ok"] == 0 and v["fin_ok"] == 1)
            hrm = sum(1 for v in sub if v["a0_ok"] == 1 and v["fin_ok"] == 0)
            toks = [int(v["trace"].get("prompt_tokens", 0)) + int(v["trace"].get("completion_tokens", 0)) for v in sub]
            cls = [int(v["trace"].get("n_llm_calls", 1)) for v in sub]
            lts = [float(v["trace"].get("latency_s", 0.0)) for v in sub]
            by_dom_rows.append({
                "split": sp, "method": m, "n_items": len(sub), "accuracy_pct": round(acc, 2),
                "helpful": hlp, "harmful": hrm, "mean_tokens": round(float(np.mean(toks)), 1),
            })
            meth_meta[m]["acc_list"].append(acc)
            meth_meta[m]["help"] += hlp
            meth_meta[m]["harm"] += hrm
            meth_meta[m]["tok"].extend(toks)
            meth_meta[m]["calls"].extend(cls)
            meth_meta[m]["lat"].extend(lts)

        # Pair against Proposed on shared items
        pmap = loaded[sp].get("proposed", {})
        for m in all_methods:
            bmap = loaded[sp].get(m, {})
            shared_m = [i for i in ids if i in pmap and i in bmap]
            pooled_base_prop[m].extend(pmap[i]["fin_ok"] for i in shared_m)
            pooled_yp[m].extend(bmap[i]["fin_ok"] for i in shared_m)

    summary_rows = []
    raw_pvals = []
    row_methods = []
    for m in all_methods:
        if not pooled_yp[m]:
            continue
        yp = np.asarray(pooled_base_prop[m], dtype=float)
        yb = np.asarray(pooled_yp[m], dtype=float)
        b_win = int(np.sum((yp == 1) & (yb == 0)))
        c_win = int(np.sum((yp == 0) & (yb == 1)))
        disc = b_win + c_win
        pval = float(binomtest(b_win, n=disc, p=0.5).pvalue) if (m != "proposed" and disc > 0) else 1.0
        micro = 100.0 * float(np.mean(yb))
        lo, hi = _wilson_ci(int(np.sum(yb)), len(yb))
        summary_rows.append({
            "method": m,
            "n_items": len(yb),
            "micro_accuracy": round(micro, 2),
            "ci95_lo": lo,
            "ci95_hi": hi,
            "macro_accuracy": round(float(np.mean(meth_meta[m]["acc_list"])), 2),
            "helpful_revisions": meth_meta[m]["help"],
            "harmful_revisions": meth_meta[m]["harm"],
            "mean_tokens_per_item": round(float(np.mean(meth_meta[m]["tok"])), 1),
            "mean_llm_calls": round(float(np.mean(meth_meta[m]["calls"])), 2),
            "mean_latency_s": round(float(np.mean(meth_meta[m]["lat"])), 3),
            "delta_vs_proposed_pp": 0.0 if m == "proposed" else round(100.0 * float(np.mean(yp) - np.mean(yb)), 2),
            "mcnemar_b_prop": b_win,
            "mcnemar_c_comp": c_win,
            "mcnemar_p": round(pval, 8),
            "p_holm": 1.0,
        })
        if m != "proposed":
            raw_pvals.append(pval)
            row_methods.append(len(summary_rows) - 1)

    if raw_pvals:
        _, p_holm, _, _ = multipletests(raw_pvals, alpha=0.05, method="holm")
        for loc_i, row_i in enumerate(row_methods):
            summary_rows[row_i]["p_holm"] = round(float(p_holm[loc_i]), 8)

    summary_rows.sort(key=lambda r: -float(r["macro_accuracy"]))
    if summary_rows:
        with open(os.path.join(out_dir, "sota_2025_matched_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            w.writerows(summary_rows)
        with open(os.path.join(out_dir, "sota_2025_by_domain.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(by_dom_rows[0].keys()))
            w.writeheader()
            w.writerows(by_dom_rows)
        print(f"[SOTA-2025] Saved matched 13-method comparison -> {out_dir}/sota_2025_matched_summary.csv")


def main():
    runs_dir = os.path.join(ROOT_DIR, "results", "raw")
    runs_2025_dir = os.path.join(ROOT_DIR, "results", "raw_sota_2025")
    rollouts_dir = os.path.join(ROOT_DIR, "results", "calibration_rollouts")
    artifacts_dir = os.path.join(ROOT_DIR, "artifacts")
    out_dir = os.path.join(ROOT_DIR, "results", "metrics")
    os.makedirs(out_dir, exist_ok=True)

    build_validation_graph_weights(rollouts_dir, artifacts_dir)
    analyze_gain_attribution_and_react(runs_dir, out_dir)
    analyze_natural_llm_minority(runs_dir, out_dir)
    analyze_linucb_cv_and_sensitivity(rollouts_dir, artifacts_dir, out_dir)
    analyze_2025_sota_matched(runs_dir, runs_2025_dir, out_dir)


if __name__ == "__main__":
    main()
