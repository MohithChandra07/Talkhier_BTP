"""
Statistical Significance Engine: Wilson 95% CIs, Paired Bootstrap 95% CIs,
McNemar's Tests, Effect Sizes (Cohen's h, g, Odds Ratio), and Multiple-Comparison Corrections (Holm & BH FDR).
TalkHier BTP — Reviewer Requirement 9
"""

import argparse
import csv
import glob
import json
import math
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.stats import binomtest
from statsmodels.stats.multitest import multipletests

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


def wilson_ci(p: float, n: int, z: float = 1.95996) -> Tuple[float, float]:
    if n <= 0:
        return 0.0, 0.0
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt(max(0.0, (p * (1.0 - p) + (z * z) / (4.0 * n)) / n))) / denom
    return round(100.0 * max(0.0, center - half), 2), round(100.0 * min(1.0, center + half), 2)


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


def mcnemar_and_effects(yp: np.ndarray, yb: np.ndarray) -> Dict[str, Any]:
    b = int(np.sum((yp == 1) & (yb == 0)))
    c = int(np.sum((yp == 0) & (yb == 1)))
    disc = b + c
    chi2 = ((abs(b - c) - 1.0) ** 2) / disc if (disc > 0 and abs(b - c) >= 1) else 0.0
    p_val = float(binomtest(b, n=disc, p=0.5, alternative="two-sided").pvalue) if disc > 0 else 1.0

    p1 = float(np.mean(yp))
    p2 = float(np.mean(yb))
    cohens_h = 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, p1)))) - 2.0 * math.asin(math.sqrt(min(1.0, max(0.0, p2))))
    cohens_g = (b / disc - 0.5) if disc > 0 else 0.0
    odds_ratio = (b + 0.5) / (c + 0.5)  # Haldane-Anscombe corrected discordant odds ratio
    return {
        "b": b,
        "c": c,
        "chi2": round(chi2, 4),
        "p_val": round(p_val, 8),
        "cohens_h": round(cohens_h, 4),
        "cohens_g": round(cohens_g, 4),
        "discordant_or": round(odds_ratio, 3),
    }


def apply_multiple_testing(rows: List[Dict[str, Any]], group_key: str) -> None:
    """Applies Holm-Bonferroni & Benjamini-Hochberg FDR within each family group."""
    families: Dict[str, List[int]] = {}
    for idx, r in enumerate(rows):
        families.setdefault(str(r[group_key]), []).append(idx)
    for _, idxs in families.items():
        pvals = [float(rows[i]["mcnemar_p_value"]) for i in idxs]
        if len(pvals) == 1:
            p_holm = pvals
            p_bh = pvals
        else:
            _, p_holm, _, _ = multipletests(pvals, alpha=0.05, method="holm")
            _, p_bh, _, _ = multipletests(pvals, alpha=0.05, method="fdr_bh")
        for loc_i, row_i in enumerate(idxs):
            rows[row_i]["p_holm"] = round(float(p_holm[loc_i]), 8)
            rows[row_i]["q_bh_fdr"] = round(float(p_bh[loc_i]), 8)
            rows[row_i]["significant_holm_0_05"] = float(p_holm[loc_i]) < 0.05
            rows[row_i]["significant_fdr_0_05"] = float(p_bh[loc_i]) < 0.05


def build_pair_row(
    dataset_domain: str,
    family_group: str,
    prop_id: str,
    other_id: str,
    comp_tag: str,
    yp: np.ndarray,
    yb: np.ndarray,
) -> Dict[str, Any]:
    n = len(yp)
    p1 = float(np.mean(yp))
    p2 = float(np.mean(yb))
    p_lo, p_hi = wilson_ci(p1, n)
    b_lo, b_hi = wilson_ci(p2, n)
    delta, lo, hi = paired_bootstrap_ci(yp, yb)
    eff = mcnemar_and_effects(yp, yb)
    return {
        "dataset_domain": dataset_domain,
        "family_group": family_group,
        "proposed_run": prop_id,
        "baseline_run": other_id,
        "comparison_tag": comp_tag,
        "n_paired": n,
        "proposed_acc_pct": round(100.0 * p1, 2),
        "prop_ci95_lo": p_lo,
        "prop_ci95_hi": p_hi,
        "baseline_acc_pct": round(100.0 * p2, 2),
        "base_ci95_lo": b_lo,
        "base_ci95_hi": b_hi,
        "delta_pp": delta,
        "ci95_low": lo,
        "ci95_high": hi,
        "cohens_h": eff["cohens_h"],
        "cohens_g": eff["cohens_g"],
        "discordant_or": eff["discordant_or"],
        "discordant_b_prop_wins": eff["b"],
        "discordant_c_base_wins": eff["c"],
        "mcnemar_chi2": eff["chi2"],
        "mcnemar_p_value": eff["p_val"],
        "significant_0_05": eff["p_val"] < 0.05,
        "p_holm": eff["p_val"],
        "q_bh_fdr": eff["p_val"],
        "significant_holm_0_05": eff["p_val"] < 0.05,
        "significant_fdr_0_05": eff["p_val"] < 0.05,
    }


def main():
    parser = argparse.ArgumentParser(description="Paired Bootstrap, Wilson CIs, Effect Sizes & Holm/BH Stats")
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

    prop_runs = [k for k in sorted(all_dirs.keys()) if "_proposed_A0_" in k]
    main_rows: List[Dict[str, Any]] = []
    ablation_rows: List[Dict[str, Any]] = []

    for prop_id in prop_runs:
        prefix, suffix = prop_id.split("_proposed_A0_", 1)
        prop_map = load_item_correctness(all_dirs[prop_id])
        if not prop_map:
            continue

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
            comp_tag = other_id[len(prefix) + 1 : len(other_id) - len(suffix) - 1]
            is_abl = comp_tag.startswith("proposed_A")
            row = build_pair_row(prefix, prefix if not is_abl else f"ablation_{prefix}", prop_id, other_id, comp_tag, yp, yb)
            main_rows.append(row)
            if is_abl:
                ablation_rows.append(dict(row))

    # Pooled comparisons across ALL 9 splits AND WITHOUT CAMERA (Req 1 & 9)
    pooled_methods = ("talkhier_A0", "single_A0", "self_refine_A0", "majority_A0", "react_A0", "agentverse_A0")
    for fam_tag, exclude_camera in [("OVERALL_POOLED", False), ("POOLED_WITHOUT_CAMERA", True)]:
        for pm in pooled_methods:
            yp_list, yb_list = [], []
            for prop_id in prop_runs:
                prefix, suffix = prop_id.split("_proposed_A0_", 1)
                if exclude_camera and prefix == "camera":
                    continue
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
                main_rows.append(
                    build_pair_row(
                        fam_tag, fam_tag,
                        f"proposed_A0_{fam_tag.lower()}", f"{pm}_{fam_tag.lower()}", pm, yp, yb
                    )
                )

    apply_multiple_testing(main_rows, "family_group")
    apply_multiple_testing(ablation_rows, "family_group")

    out_csv = os.path.join(args.output_dir, "statistical_tests.csv")
    if main_rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(main_rows[0].keys()))
            w.writeheader()
            w.writerows(main_rows)
        print(f"Saved {len(main_rows)} statistical comparisons (with Wilson CI, Cohen's h/g, OR, Holm, BH-FDR) -> {out_csv}")

    abl_csv = os.path.join(args.output_dir, "statistical_tests_ablations.csv")
    if ablation_rows:
        with open(abl_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
            w.writeheader()
            w.writerows(ablation_rows)
        print(f"Saved {len(ablation_rows)} ablation tests -> {abl_csv}")


if __name__ == "__main__":
    main()
