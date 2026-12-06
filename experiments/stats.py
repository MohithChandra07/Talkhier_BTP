"""
Statistical Significance Engine: Paired Bootstrap 95% CIs & McNemar's Tests.
TalkHier BTP — Section 14 (Statistical Discipline)

Computes exact paired item-by-item comparisons between Proposed Framework and
every matched baseline (TalkHier, Single, Self-Refine, Majority, ReAct, AgentVerse)
across all datasets and ablations -> results/metrics/statistical_tests.csv.
"""

import os
import sys
import csv
import glob
import json
import math
import argparse
from typing import Dict, Any, List, Tuple
import numpy as np
from scipy.stats import binomtest

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from multiagent.task_scoring import evaluate_trace_round


def load_item_correctness(run_dir: str) -> Dict[str, int]:
    """Maps item_id -> binary correctness {0, 1} using unified strict evaluator."""
    res: Dict[str, int] = {}
    for p in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(p, "r") as f:
            tr = json.load(f)
        iid = str(tr.get("item_id", os.path.basename(p)))
        ds = str(tr.get("dataset", "")).lower().strip()
        crs = tr.get("candidate_rounds", [])
        rf_raw = str(crs[-1].get("raw_text", "")) if crs else ""
        r0_raw = str(crs[0].get("raw_text", "")) if crs else ""
        if ds in ("gsm8k", "math", "math500") and len(crs) > 1:
            if any(
                ph in rf_raw.lower()
                for ph in ["no changes are necessary", "original answer remains", "remains accurate", "original answer was correct"]
            ) and "\\boxed{" not in rf_raw:
                rf_raw = r0_raw
        ev = evaluate_trace_round(
            ds,
            tr.get("final_answer"),
            rf_raw,
            tr.get("ground_truth"),
            references=tr.get("references"),
            keyword=tr.get("keyword", ""),
        )
        res[iid] = 1 if ev.get("is_correct") else 0
    return res


def paired_bootstrap_ci(y_prop: np.ndarray, y_base: np.ndarray, n_resamples: int = 10000, seed: int = 42) -> Tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_prop)
    if n == 0:
        return 0.0, 0.0, 0.0
    diff_pp = (np.mean(y_prop) - np.mean(y_base)) * 100.0
    deltas = np.empty(n_resamples, dtype=float)
    per_item_diff = (y_prop - y_base) * 100.0
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        deltas[b] = np.mean(per_item_diff[idx])
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    return round(float(diff_pp), 2), round(lo, 2), round(hi, 2)


def mcnemar_test(y_prop: np.ndarray, y_base: np.ndarray) -> Tuple[int, int, float, float]:
    """Exact binomial McNemar's test + continuity-corrected chi-square statistic."""
    b = int(np.sum((y_prop == 1) & (y_base == 0)))  # Proposed right, Baseline wrong
    c = int(np.sum((y_prop == 0) & (y_base == 1)))  # Proposed wrong, Baseline right
    disc = b + c
    if disc == 0:
        return b, c, 0.0, 1.0
    chi2 = ((abs(b - c) - 1.0) ** 2) / disc if abs(b - c) >= 1 else 0.0
    p_val = float(binomtest(b, n=disc, p=0.5, alternative="two-sided").pvalue)
    return b, c, round(chi2, 4), round(p_val, 6)


def main():
    parser = argparse.ArgumentParser(description="Paired Bootstrap & McNemar Statistical Analysis")
    parser.add_argument("--runs_dir", type=str, default="results/raw")
    parser.add_argument("--output_dir", type=str, default="results/metrics")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if not os.path.exists(args.runs_dir):
        print(f"Missing {args.runs_dir}")
        return

    all_dirs = {
        d: os.path.join(args.runs_dir, d)
        for d in sorted(os.listdir(args.runs_dir))
        if os.path.isdir(os.path.join(args.runs_dir, d))
    }

    # Find every proposed A0 run and compare against all matching baselines for that dataset/domain
    prop_runs = [k for k in sorted(all_dirs.keys()) if "_proposed_A0_" in k]
    rows = []

    for prop_id in prop_runs:
        prefix, suffix = prop_id.split("_proposed_A0_", 1)
        prop_map = load_item_correctness(all_dirs[prop_id])
        if not prop_map:
            continue

        # Candidate peer baselines for same dataset_domain
        candidates = [
            (other_id, all_dirs[other_id])
            for other_id in sorted(all_dirs.keys())
            if other_id != prop_id and other_id.startswith(prefix + "_") and other_id.endswith("_" + suffix)
        ]

        for other_id, other_dir in candidates:
            base_map = load_item_correctness(other_dir)
            common_ids = sorted(set(prop_map.keys()) & set(base_map.keys()))
            if len(common_ids) < 10:
                continue
            yp = np.array([prop_map[i] for i in common_ids], dtype=float)
            yb = np.array([base_map[i] for i in common_ids], dtype=float)
            delta, lo, hi = paired_bootstrap_ci(yp, yb)
            b, c, chi2, p_val = mcnemar_test(yp, yb)
            comp_tag = other_id[len(prefix) + 1 : len(other_id) - len(suffix) - 1]
            rows.append({
                "dataset_domain": prefix,
                "proposed_run": prop_id,
                "baseline_run": other_id,
                "comparison_tag": comp_tag,
                "n_paired": len(common_ids),
                "proposed_acc_pct": round(100.0 * float(np.mean(yp)), 2),
                "baseline_acc_pct": round(100.0 * float(np.mean(yb)), 2),
                "delta_pp": delta,
                "ci95_low": lo,
                "ci95_high": hi,
                "discordant_b_prop_wins": b,
                "discordant_c_base_wins": c,
                "mcnemar_chi2": chi2,
                "mcnemar_p_value": p_val,
                "significant_0_05": p_val < 0.05,
            })

    # Also compute overall micro-pooled paired comparisons across all shared items per method
    pooled_methods = ("talkhier_A0", "single_A0", "self_refine_A0", "majority_A0", "react_A0", "agentverse_A0")
    for pm in pooled_methods:
        yp_list, yb_list = [], []
        for prop_id in prop_runs:
            prefix, suffix = prop_id.split("_proposed_A0_", 1)
            other_id = f"{prefix}_{pm}_{suffix}"
            if other_id in all_dirs:
                pmap = load_item_correctness(all_dirs[prop_id])
                bmap = load_item_correctness(all_dirs[other_id])
                common_ids = sorted(set(pmap.keys()) & set(bmap.keys()))
                yp_list.extend(pmap[i] for i in common_ids)
                yb_list.extend(bmap[i] for i in common_ids)
        if len(yp_list) >= 20:
            yp = np.array(yp_list, dtype=float)
            yb = np.array(yb_list, dtype=float)
            delta, lo, hi = paired_bootstrap_ci(yp, yb)
            b, c, chi2, p_val = mcnemar_test(yp, yb)
            rows.append({
                "dataset_domain": "OVERALL_POOLED",
                "proposed_run": "proposed_A0_pooled",
                "baseline_run": f"{pm}_pooled",
                "comparison_tag": pm,
                "n_paired": len(yp_list),
                "proposed_acc_pct": round(100.0 * float(np.mean(yp)), 2),
                "baseline_acc_pct": round(100.0 * float(np.mean(yb)), 2),
                "delta_pp": delta,
                "ci95_low": lo,
                "ci95_high": hi,
                "discordant_b_prop_wins": b,
                "discordant_c_base_wins": c,
                "mcnemar_chi2": chi2,
                "mcnemar_p_value": p_val,
                "significant_0_05": p_val < 0.05,
            })

    out_csv = os.path.join(args.output_dir, "statistical_tests.csv")
    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved {len(rows)} statistical paired comparisons to {out_csv}")
        for r in rows:
            if r["dataset_domain"] == "OVERALL_POOLED":
                print(
                    f"  [POOLED vs {r['comparison_tag']:<15}] N={r['n_paired']} | "
                    f"Prop={r['proposed_acc_pct']}% vs Base={r['baseline_acc_pct']}% | "
                    f"Delta={r['delta_pp']:+.2f}pp [{r['ci95_low']:+.2f}, {r['ci95_high']:+.2f}] | "
                    f"b={r['discordant_b_prop_wins']}, c={r['discordant_c_base_wins']} | p={r['mcnemar_p_value']}"
                )


if __name__ == "__main__":
    main()
