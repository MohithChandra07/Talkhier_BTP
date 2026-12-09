"""
Unified Scoring, Text Metrics, Efficiency & RL Telemetry Module
TalkHier BTP — Sections 04, 08, 09, 14

Processes raw JSON execution traces from results/raw/<run_id>/ and outputs:
- results/metrics/summary_table.csv
- results/metrics/efficiency_summary.csv
- results/metrics/wikiqa_rouge_metrics.csv
- results/metrics/camera_metrics.csv
- results/metrics/rl_action_distribution.csv
- results/metrics/ablation_summary.csv
- results/metrics/correlation_fit.csv
- results/metrics/correlation_by_domain.csv
- results/metrics/gpu_hardware_spec.csv
"""

import os
import re
import sys
import csv
import json
import glob
import subprocess
import argparse
from typing import Dict, Any, List
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from multiagent.reliability import compute_ece, compute_brier_score, PlattScaler
from multiagent.correlation import compute_pairwise_correlation, compute_effective_vote_count
from multiagent.task_scoring import evaluate_trace_round, compute_text_rouge_en


def parse_args():
    parser = argparse.ArgumentParser(description="TalkHier BTP Unified Scoring Module")
    parser.add_argument("--runs_dir", type=str, default="results/raw", help="Path to raw execution runs")
    parser.add_argument("--output_dir", type=str, default="results/metrics", help="Path to write scored CSVs")
    return parser.parse_args()


def _extract_wikiqa_selected_sentence(prompt: str, ans_str: Any) -> str:
    if not prompt or "Choices:\n" not in prompt:
        return str(ans_str or "")
    block = prompt.split("Choices:\n", 1)[1].split("\n\nPlease analyze", 1)[0]
    matches = re.findall(r"(?:^|\n)(\d+)\)\s*(.*?)(?=(?:\n\d+\)|$))", block, re.DOTALL)
    cmap = {int(i): txt.strip() for i, txt in matches}
    m = re.search(r"\d+", str(ans_str or ""))
    if m and int(m.group(0)) in cmap:
        return cmap[int(m.group(0))]
    letters = "ABCD"
    s = str(ans_str or "").strip().upper()
    if len(s) == 1 and s in letters and letters.index(s) in cmap:
        return cmap[letters.index(s)]
    return str(ans_str or "")


def parse_run_metadata(run_name: str, sample_trace: Dict[str, Any]) -> Dict[str, str]:
    ds = str(sample_trace.get("dataset", "")).lower()
    dom = str(sample_trace.get("domain", "")).lower()
    method = str(sample_trace.get("method", "")).lower()
    ablation = str(sample_trace.get("ablation", "A0"))
    if not method:
        for cand in (
            "self_refine", "agentverse", "majority", "uniform", "react", "single", "talkhier", "proposed",
            "agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter",
        ):
            if f"_{cand}_" in run_name:
                method = cand
                break
    return {
        "dataset": ds,
        "domain": dom if ds == "mmlu" else ds,
        "method": method,
        "ablation": ablation,
    }


def score_run_directory(run_dir: str) -> Dict[str, Any]:
    trace_files = sorted(glob.glob(os.path.join(run_dir, "*.json")))
    if not trace_files:
        return {}

    run_name = os.path.basename(run_dir)
    n_items = len(trace_files)
    correct_count = 0
    a0_correct_count = 0
    helpful_rev = 0
    harmful_rev = 0
    retained_correct = 0
    retained_wrong = 0
    revision_actions = 0
    answer_changes = 0
    revisor_calls_count = 0

    total_pt = 0
    total_ct = 0
    total_calls = 0
    total_latency = 0.0

    # Domain evaluator alignment tracking
    eval_scores_by_id: Dict[str, List[float]] = {}
    eval_labels_by_id: Dict[str, List[int]] = {}
    ordered_eval_ids: List[str] = []
    error_rows: List[Dict[str, int]] = []

    # Task-specific metrics (WikiQA & CAMERA)
    wikiqa_r1, wikiqa_r2, wikiqa_rl = [], [], []
    cam_bleu4, cam_r1, cam_rl, cam_ccv, cam_kw = [], [], [], [], []

    # RL Action logs binned by uncertainty (std of raw scores / 5.0 or disagreement)
    unc_action_rows = []
    sample_trace: Dict[str, Any] = {}

    for fpath in trace_files:
        with open(fpath, "r") as f:
            tr = json.load(f)
        if not sample_trace:
            sample_trace = tr

        dataset_key = str(tr.get("dataset", "")).lower().strip()
        gt = tr.get("ground_truth")
        final_ans = tr.get("final_answer")
        candidate_rounds = tr.get("candidate_rounds", [])
        a0_rec = candidate_rounds[0] if candidate_rounds else {}
        rf_rec = candidate_rounds[-1] if candidate_rounds else {}

        r0_raw = str(a0_rec.get("raw_text", ""))
        rf_raw = str(rf_rec.get("raw_text", ""))
        a0_ans = a0_rec.get("answer", "")
        refs = tr.get("references")
        kw = tr.get("keyword", "")

        # Handle explicit 'no changes necessary' prose fallback in math Revisor
        if dataset_key in ("gsm8k", "math", "math500") and len(candidate_rounds) > 1:
            if any(
                ph in rf_raw.lower()
                for ph in ["no changes are necessary", "original answer remains", "remains accurate", "original answer was correct"]
            ) and "\\boxed{" not in rf_raw:
                rf_raw = r0_raw

        res_a0 = evaluate_trace_round(dataset_key, a0_ans, r0_raw, gt, references=refs, keyword=kw)
        res_fin = evaluate_trace_round(dataset_key, final_ans, rf_raw, gt, references=refs, keyword=kw)

        is_a0_corr = bool(res_a0["is_correct"])
        is_final_corr = bool(res_fin["is_correct"])

        if is_final_corr:
            correct_count += 1
        if is_a0_corr:
            a0_correct_count += 1

        if not is_a0_corr and is_final_corr:
            helpful_rev += 1
        elif is_a0_corr and not is_final_corr:
            harmful_rev += 1
        elif is_a0_corr and is_final_corr:
            retained_correct += 1
        else:
            retained_wrong += 1

        if str(final_ans).strip() != str(a0_ans).strip() or (is_a0_corr != is_final_corr):
            answer_changes += 1
        if len(candidate_rounds) > 1:
            revisor_calls_count += len(candidate_rounds) - 1
        rev_acts_item = sum(1 for dl in tr.get("decision_log", []) if str(dl.get("action_name", "")) == "REVISE")
        if rev_acts_item > 0 or len(candidate_rounds) > 1:
            revision_actions += max(1, rev_acts_item)

        if dataset_key == "wikiqa":
            ref_txt = tr.get("reference_answer") or _extract_wikiqa_selected_sentence(tr.get("prompt", ""), gt)
            pred_txt = _extract_wikiqa_selected_sentence(tr.get("prompt", ""), final_ans)
            rm = compute_text_rouge_en(pred_txt, ref_txt)
            wikiqa_r1.append(rm["rouge1"])
            wikiqa_r2.append(rm["rouge2"])
            wikiqa_rl.append(rm["rougeL"])

        if dataset_key == "camera":
            cam_bleu4.append(float(res_fin.get("bleu4", 0.0)))
            cam_r1.append(float(res_fin.get("rouge1", 0.0)))
            cam_rl.append(float(res_fin.get("rougeL", 0.0)))
            cam_ccv.append(float(res_fin.get("ccv", 0)))
            cam_kw.append(float(res_fin.get("kw_coverage", 0.0)))

        total_pt += int(tr.get("prompt_tokens", 0))
        total_ct += int(tr.get("completion_tokens", 0))
        total_calls += int(tr.get("n_llm_calls", max(1, len(tr.get("evaluators", [])) + len(candidate_rounds))))
        total_latency += float(tr.get("latency_s", 0.0))

        # Evaluator scores & calibration
        eval_reports = tr.get("evaluators", [])
        row_err: Dict[str, int] = {}
        r0_evals = [e for e in eval_reports if e.get("round", 0) == 0 and e.get("evaluator_id") != "Specialist_Verifier_Action2"]
        for e in r0_evals:
            eid = str(e.get("evaluator_id", ""))
            if not eid:
                continue
            if eid not in eval_scores_by_id:
                ordered_eval_ids.append(eid)
                eval_scores_by_id[eid] = []
                eval_labels_by_id[eid] = []
            sc = float(e.get("raw_score", 5.0))
            verdict = str(e.get("verdict", "ACCEPT"))
            eval_is_corr = (verdict == "ACCEPT" and is_a0_corr) or (verdict == "REVISE" and not is_a0_corr)
            eval_scores_by_id[eid].append(sc)
            eval_labels_by_id[eid].append(1 if eval_is_corr else 0)
            row_err[eid] = 0 if eval_is_corr else 1
        if row_err:
            error_rows.append(row_err)

        # RL action decisions vs uncertainty
        for dlog in tr.get("decision_log", []):
            act_name = str(dlog.get("action_name", ""))
            if act_name in ("ACCEPT", "REVISE", "VERIFY_MORE", "SUPPRESS"):
                disag = float(dlog.get("disagreement_index", 0.0))
                rel = float(dlog.get("mean_reliability", 0.5))
                # Epistemic uncertainty proxy combining evaluator disagreement and low reliability
                u = float(np.clip(0.5 * disag + 0.5 * (1.0 - rel), 0.0, 1.0))
                unc_action_rows.append((u, act_name))

    accuracy = (correct_count / n_items) * 100.0 if n_items else 0.0
    a0_acc = (a0_correct_count / n_items) * 100.0 if n_items else 0.0

    raw_eces, cal_eces = [], []
    raw_briers, cal_briers = [], []
    for eid in ordered_eval_ids:
        scs = eval_scores_by_id[eid]
        lbls = eval_labels_by_id[eid]
        if len(scs) >= 8 and len(set(lbls)) > 1:
            r_probs = [np.clip(s / 10.0, 0.01, 0.99) for s in scs]
            r_ece, _ = compute_ece(lbls, r_probs, n_bins=5)
            raw_eces.append(r_ece)
            raw_briers.append(compute_brier_score(lbls, r_probs))

            # Cross-validated calibration within run diagnostic (50/50 split)
            mid = len(scs) // 2
            sc_train, lbl_train = scs[:mid], lbls[:mid]
            sc_eval, lbl_eval = scs[mid:], lbls[mid:]
            if len(set(lbl_train)) > 1 and len(set(lbl_eval)) > 1:
                scaler = PlattScaler().fit(sc_train, lbl_train)
                c_probs = [scaler.predict_proba(s) for s in sc_eval]
                c_ece, _ = compute_ece(lbl_eval, c_probs, n_bins=5)
                cal_eces.append(c_ece)
                cal_briers.append(compute_brier_score(lbl_eval, c_probs))

    mean_raw_ece = float(np.mean(raw_eces)) if raw_eces else 0.0
    mean_cal_ece = float(np.mean(cal_eces)) if cal_eces else mean_raw_ece

    if error_rows and ordered_eval_ids:
        err_mat = np.array([[row.get(eid, 0) for eid in ordered_eval_ids] for row in error_rows], dtype=float)
        sigma = compute_pairwise_correlation(err_mat)
        n_eff = compute_effective_vote_count([1.0] * len(ordered_eval_ids), sigma)
    else:
        sigma = np.eye(1)
        n_eff = 1.0

    meta = parse_run_metadata(run_name, sample_trace)
    total_tokens = total_pt + total_ct
    out: Dict[str, Any] = {
        "run_id": run_name,
        "dataset": meta["dataset"],
        "domain": meta["domain"],
        "method": meta["method"],
        "ablation": meta["ablation"],
        "n_items": n_items,
        "accuracy": round(accuracy, 2),
        "a0_accuracy": round(a0_acc, 2),
        "helpful_revisions": helpful_rev,
        "harmful_revisions": harmful_rev,
        "retained_correct": retained_correct,
        "retained_wrong": retained_wrong,
        "total_revision_actions": revision_actions,
        "total_answer_changes": answer_changes,
        "total_revisor_calls": revisor_calls_count,
        "helpful_rate_pct": round(100.0 * helpful_rev / n_items, 2),
        "harmful_rate_pct": round(100.0 * harmful_rev / n_items, 2),
        "mean_raw_ece": round(mean_raw_ece, 4),
        "mean_cal_ece": round(mean_cal_ece, 4),
        "effective_voters_neff": round(n_eff, 3),
        "mean_prompt_tokens": round(total_pt / n_items, 1),
        "mean_completion_tokens": round(total_ct / n_items, 1),
        "mean_tokens_per_item": round(total_tokens / n_items, 1),
        "mean_llm_calls": round(total_calls / n_items, 2),
        "mean_latency_s": round(total_latency / n_items, 3),
        "evaluator_names": ordered_eval_ids,
        "sigma": sigma.tolist(),
        "unc_action_rows": unc_action_rows,
        "action_counts_raw": {
            act: sum(1 for _, a in unc_action_rows if a == act)
            for act in ("ACCEPT", "REVISE", "VERIFY_MORE", "SUPPRESS")
        },
    }
    if wikiqa_r1:
        out["wikiqa_rouge1"] = round(float(np.mean(wikiqa_r1)), 4)
        out["wikiqa_rouge2"] = round(float(np.mean(wikiqa_r2)), 4)
        out["wikiqa_rougeL"] = round(float(np.mean(wikiqa_rl)), 4)
    if cam_r1:
        out["camera_bleu4"] = round(float(np.mean(cam_bleu4)), 4)
        out["camera_rouge1"] = round(float(np.mean(cam_r1)), 4)
        out["camera_rougeL"] = round(float(np.mean(cam_rl)), 4)
        out["camera_ccv_pct"] = round(100.0 * float(np.mean(cam_ccv)), 2)
        out["camera_kw_pct"] = round(100.0 * float(np.mean(cam_kw)), 2)
    return out


def capture_gpu_hardware_spec(output_dir: str):
    """Records exact GPU hardware & cluster telemetry for reproducibility."""
    rows = []
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version", "--format=csv,noheader,nounits"],
            text=True,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 6:
                rows.append({
                    "gpu_index": parts[0],
                    "gpu_name": parts[1],
                    "memory_total_mib": parts[2],
                    "memory_used_mib": parts[3],
                    "memory_free_mib": parts[4],
                    "driver_version": parts[5],
                })
    except Exception:
        pass
    if rows:
        with open(os.path.join(output_dir, "gpu_hardware_spec.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.runs_dir, exist_ok=True)

    run_dirs = sorted(
        os.path.join(args.runs_dir, d)
        for d in os.listdir(args.runs_dir)
        if os.path.isdir(os.path.join(args.runs_dir, d))
    )
    if not run_dirs:
        print(f"No run directories found in '{args.runs_dir}'.")
        return

    print(f"Scoring {len(run_dirs)} runs from {args.runs_dir}...")
    summaries = []
    for rdir in run_dirs:
        res = score_run_directory(rdir)
        if res:
            summaries.append(res)
            print(
                f"Run {res['run_id']}: N={res['n_items']} | Acc={res['accuracy']}% (A0={res['a0_accuracy']}%) | "
                f"Help={res['helpful_revisions']} | Harm={res['harmful_revisions']} | Tok={res['mean_tokens_per_item']} | Calls={res['mean_llm_calls']}"
            )

    if not summaries:
        return

    # 1. Main summary_table.csv
    summary_csv = os.path.join(args.output_dir, "summary_table.csv")
    keys = [
        "run_id", "dataset", "domain", "method", "ablation", "n_items",
        "accuracy", "a0_accuracy", "helpful_revisions", "harmful_revisions",
        "retained_correct", "retained_wrong", "total_revision_actions",
        "total_answer_changes", "total_revisor_calls", "helpful_rate_pct", "harmful_rate_pct",
        "mean_raw_ece", "mean_cal_ece", "effective_voters_neff",
        "mean_prompt_tokens", "mean_completion_tokens", "mean_tokens_per_item",
        "mean_llm_calls", "mean_latency_s",
    ]
    with open(summary_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(summaries)
    print(f"\nSaved metrics summary to {summary_csv}")

    # 2. Efficiency summary across matched main runs (A0) aggregated by method
    by_method: Dict[str, List[Dict[str, Any]]] = {}
    for s in summaries:
        if s["ablation"] == "A0" and s["method"]:
            by_method.setdefault(s["method"], []).append(s)

    eff_rows = []
    for meth, items in sorted(by_method.items()):
        tot_n = sum(r["n_items"] for r in items)
        if tot_n == 0:
            continue
        micro_acc = sum(r["accuracy"] * r["n_items"] for r in items) / tot_n
        macro_acc = float(np.mean([r["accuracy"] for r in items]))
        mean_tok = sum(r["mean_tokens_per_item"] * r["n_items"] for r in items) / tot_n
        mean_calls = sum(r["mean_llm_calls"] * r["n_items"] for r in items) / tot_n
        mean_lat = sum(r["mean_latency_s"] * r["n_items"] for r in items) / tot_n
        tot_help = sum(r["helpful_revisions"] for r in items)
        tot_harm = sum(r["harmful_revisions"] for r in items)
        eff_rows.append({
            "method": meth,
            "n_datasets": len(items),
            "total_items": tot_n,
            "micro_accuracy": round(micro_acc, 2),
            "macro_accuracy": round(macro_acc, 2),
            "helpful_revisions": tot_help,
            "harmful_revisions": tot_harm,
            "helpful_rate_pct": round(100.0 * tot_help / tot_n, 2),
            "harmful_rate_pct": round(100.0 * tot_harm / tot_n, 2),
            "mean_tokens_per_item": round(mean_tok, 1),
            "mean_llm_calls": round(mean_calls, 2),
            "mean_latency_s": round(mean_lat, 3),
        })
    if eff_rows:
        with open(os.path.join(args.output_dir, "efficiency_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(eff_rows[0].keys()))
            w.writeheader()
            w.writerows(eff_rows)

    # 3. WikiQA text metrics CSV
    wiki_rows = [
        {
            "run_id": s["run_id"],
            "method": s["method"],
            "n_items": s["n_items"],
            "accuracy": s["accuracy"],
            "rouge1": s.get("wikiqa_rouge1", 0.0),
            "rouge2": s.get("wikiqa_rouge2", 0.0),
            "rougeL": s.get("wikiqa_rougeL", 0.0),
            "mean_tokens_per_item": s["mean_tokens_per_item"],
        }
        for s in summaries
        if s["dataset"] == "wikiqa" and s["ablation"] == "A0"
    ]
    if wiki_rows:
        with open(os.path.join(args.output_dir, "wikiqa_rouge_metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(wiki_rows[0].keys()))
            w.writeheader()
            w.writerows(wiki_rows)

    # 4. CAMERA metrics CSV
    cam_rows = [
        {
            "run_id": s["run_id"],
            "method": s["method"],
            "n_items": s["n_items"],
            "pass_rate_pct": s["accuracy"],
            "bleu4": s.get("camera_bleu4", 0.0),
            "rouge1": s.get("camera_rouge1", 0.0),
            "rougeL": s.get("camera_rougeL", 0.0),
            "ccv_pct": s.get("camera_ccv_pct", 0.0),
            "kw_pct": s.get("camera_kw_pct", 0.0),
            "mean_tokens_per_item": s["mean_tokens_per_item"],
        }
        for s in summaries
        if s["dataset"] == "camera" and s["ablation"] == "A0"
    ]
    if cam_rows:
        with open(os.path.join(args.output_dir, "camera_metrics.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cam_rows[0].keys()))
            w.writeheader()
            w.writerows(cam_rows)

    # 5. Correlation Fit CSV (from best multi-evaluator Formal Logic Proposed run)
    fl_runs = [s for s in summaries if "formal_logic_proposed_A0" in s["run_id"] and len(s.get("evaluator_names", [])) >= 3]
    rep_corr = fl_runs[0] if fl_runs else max(summaries, key=lambda x: len(x.get("evaluator_names", [])))
    if len(rep_corr.get("evaluator_names", [])) >= 2:
        names = rep_corr["evaluator_names"]
        sig = rep_corr["sigma"]
        with open(os.path.join(args.output_dir, "correlation_fit.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["Evaluator"] + names)
            for i, name in enumerate(names):
                w.writerow([name] + [f"{sig[i][j]:.4f}" for j in range(len(names))])

    # 6. Correlation by domain (test-split measured rho vs N_eff)
    dom_corr_rows = []
    for s in summaries:
        if s["method"] == "proposed" and s["ablation"] == "A0" and len(s.get("evaluator_names", [])) >= 2:
            sig = np.asarray(s["sigma"], dtype=float)
            off = sig[~np.eye(sig.shape[0], dtype=bool)]
            dom_corr_rows.append({
                "domain": s["domain"],
                "k_evaluators": sig.shape[0],
                "mean_rho": round(float(np.mean(off)) if len(off) else 0.0, 4),
                "n_eff": s["effective_voters_neff"],
            })
    if dom_corr_rows:
        with open(os.path.join(args.output_dir, "correlation_by_domain.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dom_corr_rows[0].keys()))
            w.writeheader()
            w.writerows(dom_corr_rows)

    # 7. RL Action Distribution by Epistemic Uncertainty (from unseen test proposed_A0 traces)
    all_unc_acts = []
    for s in summaries:
        if s["method"] == "proposed" and s["ablation"] == "A0":
            all_unc_acts.extend(s.get("unc_action_rows", []))
    if all_unc_acts:
        bins = [("Low (u < 0.30)", 0.0, 0.30), ("Medium (0.30 <= u < 0.55)", 0.30, 0.55), ("High (u >= 0.55)", 0.55, 1.01)]
        dist_rows = []
        for label, lo, hi in bins:
            sub = [a for u, a in all_unc_acts if lo <= u < hi]
            n_sub = max(1, len(sub))
            dist_rows.append({
                "uncertainty_bin": label,
                "count": len(sub),
                "ACCEPT_pct": round(100.0 * sum(1 for a in sub if a == "ACCEPT") / n_sub, 2),
                "REVISE_pct": round(100.0 * sum(1 for a in sub if a == "REVISE") / n_sub, 2),
                "VERIFY_MORE_pct": round(100.0 * sum(1 for a in sub if a == "VERIFY_MORE") / n_sub, 2),
                "SUPPRESS_pct": round(100.0 * sum(1 for a in sub if a == "SUPPRESS") / n_sub, 2),
            })
        with open(os.path.join(args.output_dir, "rl_action_distribution.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dist_rows[0].keys()))
            w.writeheader()
            w.writerows(dist_rows)

    # 8. Ablation Summary CSV (all ablations across all evaluated domains)
    abl_runs = [s for s in summaries if s["ablation"] in ("A0", "A1", "A3", "A5", "A7", "A8", "A9", "A10") and s["method"] == "proposed"]
    if abl_runs:
        abl_keys = [
            "run_id", "dataset", "domain", "ablation", "n_items",
            "accuracy", "a0_accuracy", "helpful_revisions", "harmful_revisions",
            "mean_raw_ece", "mean_cal_ece", "mean_tokens_per_item", "mean_latency_s",
        ]
        with open(os.path.join(args.output_dir, "ablation_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=abl_keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(abl_runs)

    # 9. Revision Validation Audit CSV (Req 6) & Per-Dataset RL Action Distribution CSV (Req 8)
    audit_rows = [
        {
            "run_id": s["run_id"],
            "dataset": s["dataset"],
            "domain": s["domain"],
            "method": s["method"],
            "n_items": s["n_items"],
            "initial_accuracy_pct": s["a0_accuracy"],
            "final_accuracy_pct": s["accuracy"],
            "helpful_revisions": s["helpful_revisions"],
            "harmful_revisions": s["harmful_revisions"],
            "unchanged_correct": s["retained_correct"],
            "unchanged_wrong": s["retained_wrong"],
            "total_revision_actions": s["total_revision_actions"],
            "total_answer_changes": s["total_answer_changes"],
            "total_revisor_calls": s["total_revisor_calls"],
        }
        for s in summaries
        if s["ablation"] == "A0"
    ]
    if audit_rows:
        with open(os.path.join(args.output_dir, "revision_validation_audit.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            w.writeheader()
            w.writerows(audit_rows)

    ds_rl_rows = []
    for s in summaries:
        if s["method"] == "proposed" and s["ablation"] == "A0":
            cnts = s.get("action_counts_raw", {})
            tot_a = max(1, sum(cnts.values()))
            ds_rl_rows.append({
                "domain": s["domain"],
                "n_items": s["n_items"],
                "total_decisions": sum(cnts.values()),
                "ACCEPT": cnts.get("ACCEPT", 0),
                "VERIFY_MORE": cnts.get("VERIFY_MORE", 0),
                "SUPPRESS": cnts.get("SUPPRESS", 0),
                "REVISE": cnts.get("REVISE", 0),
                "ACCEPT_pct": round(100.0 * cnts.get("ACCEPT", 0) / tot_a, 2),
                "VERIFY_MORE_pct": round(100.0 * cnts.get("VERIFY_MORE", 0) / tot_a, 2),
                "SUPPRESS_pct": round(100.0 * cnts.get("SUPPRESS", 0) / tot_a, 2),
                "REVISE_pct": round(100.0 * cnts.get("REVISE", 0) / tot_a, 2),
            })
    if ds_rl_rows:
        with open(os.path.join(args.output_dir, "rl_action_distribution_by_dataset.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ds_rl_rows[0].keys()))
            w.writeheader()
            w.writerows(ds_rl_rows)

    capture_gpu_hardware_spec(args.output_dir)


if __name__ == "__main__":
    main()
