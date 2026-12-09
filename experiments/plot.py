"""
Publication-Grade Plotting Script for TalkHier BTP Technical Report.

Generates all 18 figures (PDF + PNG at 300 DPI) strictly from real experimental
CSVs in results/metrics/. Under strict_real_data (default), any missing CSV raises
an explicit error instead of falling back to synthetic/hardcoded arrays.
"""

import argparse
import csv
import os
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "serif"],
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.5,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

COLORS = {
    "blue": "#1f77b4",
    "orange": "#ff7f0e",
    "green": "#2ca02c",
    "red": "#d62728",
    "purple": "#9467bd",
    "brown": "#8c564b",
    "teal": "#17becf",
    "navy": "#1a3c6d",
    "gray": "#7f7f7f",
    "gold": "#d4a017",
    "pink": "#e377c2",
}

METHOD_ORDER = ["single", "self_refine", "majority", "react", "agentverse", "talkhier", "proposed"]
METHOD_LABELS = {
    "single": "Zero-Shot CoT",
    "self_refine": "Self-Refine",
    "majority": "Self-Consistency",
    "react": "ReAct + Tools",
    "agentverse": "AgentVerse",
    "talkhier": "TalkHier (Repro.)",
    "proposed": "Proposed (Ours)",
}
METHOD_COLORS = {
    "single": COLORS["gray"],
    "self_refine": COLORS["purple"],
    "majority": COLORS["teal"],
    "react": COLORS["brown"],
    "agentverse": COLORS["gold"],
    "talkhier": COLORS["orange"],
    "proposed": COLORS["navy"],
}

DOMAIN_LABELS = {
    "formal_logic": "Formal Logic",
    "college_physics": "College Physics",
    "machine_learning": "Machine Learning",
    "moral_scenarios": "Moral Scenarios",
    "us_foreign_policy": "US Foreign Policy",
    "wikiqa": "WikiQA",
    "camera": "CAMERA",
    "gsm8k": "GSM8K",
    "math": "MATH-500",
}

ABLATION_LABELS = {
    "A0": "A0: Full Proposed",
    "A1": "A1: No Calibration",
    "A3": "A3: No Correlation (Sigma=I)",
    "A5": "A5: Non-Order-Robust",
    "A7": "A7: Fixed Threshold",
    "A8": "A8: Heuristic Policy",
    "A9": "A9: DQN Controller",
    "A10": "A10: No Verifier (VERIFY_MORE off)",
}


def parse_args():
    parser = argparse.ArgumentParser(description="TalkHier BTP Data-Driven Plotter")
    parser.add_argument("--metrics_dir", type=str, default="results/metrics", help="Path to scored CSV metrics")
    parser.add_argument("--figures_dir", type=str, default="results/figures", help="Destination path for figures")
    parser.add_argument("--strict_real_data", action="store_true", default=True, help="Enforce strict CSV data gate")
    parser.add_argument("--no_strict", action="store_false", dest="strict_real_data", help="Warn instead of failing on missing CSVs")
    return parser.parse_args()


def _safe_float(val: Any, default: Optional[float] = 0.0) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _load_csv_rows(metrics_dir: str, filename: str, required: bool = True) -> List[Dict[str, str]]:
    path = os.path.join(metrics_dir, filename)
    if not os.path.exists(path):
        if required:
            raise FileNotFoundError(f"Required metrics CSV missing: {path}")
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows and required:
        raise ValueError(f"Required metrics CSV is empty: {path}")
    return rows


def _domain_key(row: Dict[str, str]) -> str:
    ds = row.get("dataset", "")
    dom = row.get("domain", "")
    return dom if ds == "mmlu" and dom else ds


def _short_domain(key: str) -> str:
    return DOMAIN_LABELS.get(key, key.replace("_", " ").title())


def save_fig(fig, base_name: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    pdf_path = os.path.join(out_dir, f"{base_name}.pdf")
    png_path = os.path.join(out_dir, f"{base_name}.png")
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Generated {base_name}.pdf / .png from real data.")


# ---------------------------------------------------------------------------
# Figures 01 - 18 (100% CSV-driven)
# ---------------------------------------------------------------------------

def plot_f01_domain_accuracy(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "summary_table.csv")
    a0_rows = [r for r in rows if r.get("ablation") == "A0"]
    if not a0_rows:
        raise ValueError("No ablation=='A0' rows in summary_table.csv")

    methods = [m for m in METHOD_ORDER if any(r["method"] == m for r in a0_rows)]
    if not methods:
        methods = sorted(set(r["method"] for r in a0_rows))

    lookup: Dict[Tuple[str, str], float] = {}
    for r in a0_rows:
        dk = _domain_key(r)
        lookup[(dk, r["method"])] = _safe_float(r["accuracy"], 0.0) or 0.0

    mmlu_order = ["formal_logic", "college_physics", "machine_learning", "moral_scenarios", "us_foreign_policy"]
    other_order = ["gsm8k", "math", "wikiqa", "camera"]
    present_mmlu = [d for d in mmlu_order if any((d, m) in lookup for m in methods)]
    present_other = [d for d in other_order if any((d, m) in lookup for m in methods)]
    extra = sorted({dk for dk, _ in lookup.keys()} - set(mmlu_order) - set(other_order))
    present_other.extend(extra)

    panels = []
    if present_mmlu:
        panels.append(("(a) MMLU Reasoning Domains (Full Test Splits)", present_mmlu))
    if present_other:
        panels.append(("(b) Math, Open-QA & Ad-Copy Benchmarks", present_other))
    if not panels:
        raise ValueError("No domain accuracies found in summary_table.csv")

    fig, axes = plt.subplots(1, len(panels), figsize=(7.2 * len(panels), 5.2), sharey=True)
    if len(panels) == 1:
        axes = [axes]

    w = 0.80 / max(1, len(methods))
    for ax, (title, doms) in zip(axes, panels):
        x = np.arange(len(doms))
        for idx, meth in enumerate(methods):
            vals = [lookup.get((d, meth), 0.0) for d in doms]
            offset = (idx - (len(methods) - 1) / 2.0) * w
            bars = ax.bar(
                x + offset, vals, width=w * 0.94,
                label=METHOD_LABELS.get(meth, meth),
                color=METHOD_COLORS.get(meth, COLORS["blue"]),
                edgecolor="white", linewidth=0.5,
            )
            if meth == "proposed":
                for bar, val in zip(bars, vals):
                    if val > 0:
                        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}",
                                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=COLORS["navy"])
        ax.set_xticks(x)
        ax.set_xticklabels([_short_domain(d) for d in doms], rotation=15, ha="right")
        ax.set_title(title)
        ax.set_ylim(0, 106)

    axes[0].set_ylabel("Accuracy / Pass Rate (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.06),
               ncol=min(7, len(methods)), frameon=False)
    save_fig(fig, "fig01_mmlu_domain_accuracy", out_dir)


def plot_f02_paired_forest(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "statistical_tests.csv")
    pooled = [r for r in rows if r.get("dataset_domain") == "OVERALL_POOLED"]
    per_dom_th = [
        r for r in rows
        if r.get("dataset_domain") != "OVERALL_POOLED" and "talkhier" in r.get("comparison_tag", "")
    ]
    if not pooled and not per_dom_th:
        raise ValueError("statistical_tests.csv has neither OVERALL_POOLED nor talkhier comparisons")

    n_panels = (1 if pooled else 0) + (1 if per_dom_th else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 4.8))
    if n_panels == 1:
        axes = [axes]

    ax_idx = 0
    if pooled:
        ax = axes[ax_idx]
        ax_idx += 1
        pooled_sorted = sorted(pooled, key=lambda r: _safe_float(r["delta_pp"], 0.0) or 0.0)
        y = np.arange(len(pooled_sorted))
        deltas = [_safe_float(r["delta_pp"], 0.0) for r in pooled_sorted]
        lo_err = [d - (_safe_float(r["ci95_low"], d) or d) for d, r in zip(deltas, pooled_sorted)]
        hi_err = [(_safe_float(r["ci95_high"], d) or d) - d for d, r in zip(deltas, pooled_sorted)]
        lbls = [
            f"vs {METHOD_LABELS.get(r['comparison_tag'].replace('_A0', ''), r['comparison_tag'])}\n(N={r['n_paired']})"
            for r in pooled_sorted
        ]
        cols = [COLORS["navy"] if str(r.get("significant_0_05")).lower() == "true" else COLORS["gray"] for r in pooled_sorted]
        ax.axvline(0.0, color=COLORS["red"], linestyle="--", linewidth=1.2)
        for yi, d, le, he, col, row in zip(y, deltas, lo_err, hi_err, cols, pooled_sorted):
            ax.errorbar(d, yi, xerr=[[max(0.0, le)], [max(0.0, he)]], fmt="o", color=col, capsize=4, markersize=6, lw=1.8)
            pval = _safe_float(row["mcnemar_p_value"], 1.0)
            sig = "*" if pval < 0.05 else ""
            ax.text(d + max(0.2, he) + 0.25, yi, f"{d:+.2f}pp (p={pval:.3g}{sig})", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls)
        ax.set_xlabel("Paired Accuracy Delta: Proposed - Baseline (pp)")
        ax.set_title("(a) Overall Pooled Paired Significance (95% Bootstrap CI)")
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin, xmax + (xmax - xmin) * 0.35)

    if per_dom_th:
        ax = axes[ax_idx]
        dom_sorted = sorted(per_dom_th, key=lambda r: _safe_float(r["delta_pp"], 0.0) or 0.0)
        y = np.arange(len(dom_sorted))
        deltas = [_safe_float(r["delta_pp"], 0.0) for r in dom_sorted]
        lo_err = [d - (_safe_float(r["ci95_low"], d) or d) for d, r in zip(deltas, dom_sorted)]
        hi_err = [(_safe_float(r["ci95_high"], d) or d) - d for d, r in zip(deltas, dom_sorted)]
        lbls = []
        for r in dom_sorted:
            ds = r["dataset_domain"]
            short = ds.replace("mmlu_", "")
            lbls.append(f"{_short_domain(short)} (N={r['n_paired']})")
        cols = [COLORS["teal"] if str(r.get("significant_0_05")).lower() == "true" else COLORS["orange"] for r in dom_sorted]
        ax.axvline(0.0, color=COLORS["red"], linestyle="--", linewidth=1.2)
        for yi, d, le, he, col, row in zip(y, deltas, lo_err, hi_err, cols, dom_sorted):
            ax.errorbar(d, yi, xerr=[[max(0.0, le)], [max(0.0, he)]], fmt="s", color=col, capsize=4, markersize=6, lw=1.8)
            pval = _safe_float(row["mcnemar_p_value"], 1.0)
            sig = "*" if pval < 0.05 else ""
            ax.text(d + max(0.2, he) + 0.25, yi, f"{d:+.2f}pp (p={pval:.3g}{sig})", va="center", fontsize=8)
        ax.set_yticks(y)
        ax.set_yticklabels(lbls)
        ax.set_xlabel("Paired Accuracy Delta: Proposed - TalkHier (pp)")
        ax.set_title("(b) Per-Benchmark vs Reproduced TalkHier (McNemar p)")
        xmin, xmax = ax.get_xlim()
        ax.set_xlim(xmin, xmax + (xmax - xmin) * 0.35)

    save_fig(fig, "fig02_paired_accuracy_forest", out_dir)


def plot_f03_wikiqa_camera(metrics_dir: str, out_dir: str):
    wiki_rows = _load_csv_rows(metrics_dir, "wikiqa_rouge_metrics.csv", required=True)
    cam_rows = _load_csv_rows(metrics_dir, "camera_metrics.csv", required=False)

    order_map = {m: i for i, m in enumerate(METHOD_ORDER)}
    wiki_sorted = sorted(wiki_rows, key=lambda r: order_map.get(r["method"], 99))

    n_panels = 2 if cam_rows else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6.8 * n_panels, 4.8))
    if n_panels == 1:
        axes = [axes]

    ax = axes[0]
    w_meths = [METHOD_LABELS.get(r["method"], r["method"]) for r in wiki_sorted]
    x = np.arange(len(w_meths))
    acc_w = [_safe_float(r["accuracy"], 0.0) for r in wiki_sorted]
    r1_w = [(_safe_float(r["rouge1"], 0.0) or 0.0) * 100.0 for r in wiki_sorted]
    rl_w = [(_safe_float(r["rougeL"], 0.0) or 0.0) * 100.0 for r in wiki_sorted]
    bs_w = [(_safe_float(r.get("bertscore_f1"), 0.0) or 0.0) * 100.0 for r in wiki_sorted]
    has_bs = any(v > 0 for v in bs_w)
    bw = 0.20 if has_bs else 0.26
    ax.bar(x - (1.5 * bw if has_bs else bw), acc_w, width=bw, label="Answer Accuracy (%)", color=COLORS["navy"])
    ax.bar(x - (0.5 * bw if has_bs else 0), r1_w, width=bw, label="ROUGE-1 (x100)", color=COLORS["blue"])
    ax.bar(x + (0.5 * bw if has_bs else bw), rl_w, width=bw, label="ROUGE-L (x100)", color=COLORS["teal"])
    if has_bs:
        ax.bar(x + 1.5 * bw, bs_w, width=bw, label="BERTScore F1 (x100)", color=COLORS["purple"])
    for xi, a in zip(x, acc_w):
        ax.text(xi - (1.5 * bw if has_bs else bw), a + 1.0, f"{a:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(x)
    ax.set_xticklabels(w_meths, rotation=18, ha="right")
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, max([100] + acc_w + r1_w) + 12)
    ax.set_title(f"(a) WikiQA Positive Test Split (N={wiki_sorted[0]['n_items']})")
    ax.legend(frameon=False, loc="upper left")

    if cam_rows:
        ax2 = axes[1]
        cam_sorted = sorted(cam_rows, key=lambda r: order_map.get(r["method"], 99))
        c_meths = [METHOD_LABELS.get(r["method"], r["method"]) for r in cam_sorted]
        xc = np.arange(len(c_meths))
        pass_c = [_safe_float(r["pass_rate_pct"], 0.0) for r in cam_sorted]
        ccv_c = [_safe_float(r["ccv_pct"], 0.0) for r in cam_sorted]
        rl_c = [(_safe_float(r["rougeL"], 0.0) or 0.0) * 100.0 for r in cam_sorted]
        b4_c = [(_safe_float(r["bleu4"], 0.0) or 0.0) * 100.0 for r in cam_sorted]
        bwc = 0.20
        ax2.bar(xc - 1.5 * bwc, pass_c, width=bwc, label="Ad Constraint Pass (%)", color=COLORS["green"])
        ax2.bar(xc - 0.5 * bwc, ccv_c, width=bwc, label="Char-Count Violation (%)", color=COLORS["red"])
        ax2.bar(xc + 0.5 * bwc, rl_c, width=bwc, label="Char ROUGE-L (x100)", color=COLORS["blue"])
        ax2.bar(xc + 1.5 * bwc, b4_c, width=bwc, label="Char BLEU-4 (x100)", color=COLORS["orange"])
        for xi, pv, cv in zip(xc, pass_c, ccv_c):
            ax2.text(xi - 1.5 * bwc, pv + 1.0, f"{pv:.1f}", ha="center", va="bottom", fontsize=7.2)
            ax2.text(xi - 0.5 * bwc, cv + 1.0, f"{cv:.1f}", ha="center", va="bottom", fontsize=7.2)
        ax2.set_xticks(xc)
        ax2.set_xticklabels(c_meths, rotation=18, ha="right")
        ax2.set_ylabel("Percentage / Score (x100)")
        ax2.set_ylim(0, 108)
        ax2.set_title(f"(b) CAMERA Ad-Copy Full Test Split (N={cam_sorted[0]['n_items']})")
        ax2.legend(frameon=False, loc="upper right")

    save_fig(fig, "fig03_wikiqa_metric_panels", out_dir)


def plot_f04_accuracy_pareto(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "efficiency_summary.csv")
    fig, ax = plt.subplots(figsize=(7.6, 5.0))

    pts = []
    for r in rows:
        meth = r["method"]
        tok = _safe_float(r["mean_tokens_per_item"], 0.0) or 0.0
        acc = _safe_float(r["micro_accuracy"], 0.0) or 0.0
        calls = _safe_float(r["mean_llm_calls"], 0.0) or 0.0
        lat = _safe_float(r["mean_latency_s"], 0.0) or 0.0
        pts.append((meth, tok, acc, calls, lat))
        col = METHOD_COLORS.get(meth, COLORS["blue"])
        marker = "*" if meth == "proposed" else "o"
        sz = 240 if meth == "proposed" else 110
        ax.scatter(tok, acc, s=sz, color=col, marker=marker, edgecolor="black", linewidth=0.8, zorder=4)
        ax.annotate(
            f"{METHOD_LABELS.get(meth, meth)}\n({acc:.1f}%, {calls:.1f} calls, {lat:.1f}s)",
            xy=(tok, acc), xytext=(8, 4), textcoords="offset points",
            fontsize=8, fontweight="bold" if meth == "proposed" else "normal",
        )

    # Empirical Pareto frontier (lowest tokens per achieved accuracy level)
    pts_sorted = sorted(pts, key=lambda x: x[1])
    pareto = []
    best_acc = -1.0
    for item in pts_sorted:
        if item[2] >= best_acc:
            pareto.append((item[1], item[2]))
            best_acc = item[2]
    if len(pareto) >= 2:
        px, py = zip(*pareto)
        ax.plot(px, py, linestyle="--", color=COLORS["navy"], alpha=0.65, linewidth=1.4, label="Pareto Frontier")
        ax.legend(frameon=False, loc="lower right")

    ax.set_xlabel("Mean Tokens per Item (Prompt + Completion)")
    ax.set_ylabel("Pooled Micro Accuracy (%)")
    ax.set_title("Accuracy-Cost Pareto Trade-Off Across Matched Qwen2.5-7B Methods")
    save_fig(fig, "fig04_accuracy_token_pareto", out_dir)


def plot_f05_revision_transition(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "summary_table.csv")
    a0_rows = [r for r in rows if r.get("ablation") == "A0"]
    agg: Dict[str, Dict[str, int]] = {}
    for r in a0_rows:
        m = r["method"]
        d = agg.setdefault(m, {"rc": 0, "harm": 0, "help": 0, "rw": 0, "n": 0})
        d["rc"] += int(round(_safe_float(r["retained_correct"], 0.0) or 0.0))
        d["harm"] += int(round(_safe_float(r["harmful_revisions"], 0.0) or 0.0))
        d["help"] += int(round(_safe_float(r["helpful_revisions"], 0.0) or 0.0))
        d["rw"] += int(round(_safe_float(r["retained_wrong"], 0.0) or 0.0))
        d["n"] += int(round(_safe_float(r["n_items"], 0.0) or 0.0))

    target_methods = [m for m in ["self_refine", "talkhier", "proposed"] if m in agg]
    if not target_methods:
        target_methods = sorted(agg.keys())

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    x = np.arange(len(target_methods))
    categories = [
        ("rc", "Retained Correct (C -> C)", COLORS["blue"]),
        ("help", "Helpful Revision (W -> C)", COLORS["green"]),
        ("harm", "Harmful Revision (C -> W)", COLORS["red"]),
        ("rw", "Retained Wrong (W -> W)", COLORS["gray"]),
    ]
    bottoms = np.zeros(len(target_methods))
    for key, label, col in categories:
        pcts = np.array([100.0 * agg[m][key] / max(1, agg[m]["n"]) for m in target_methods])
        bars = ax.bar(x, pcts, bottom=bottoms, width=0.52, label=label, color=col, edgecolor="white")
        for xi, b, p in zip(x, bottoms, pcts):
            if p >= 2.2:
                ax.text(xi, b + p / 2, f"{p:.1f}%", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        bottoms += pcts

    ax.set_xticks(x)
    ax.set_xticklabels([f"{METHOD_LABELS.get(m, m)}\n(N={agg[m]['n']})" for m in target_methods])
    ax.set_ylabel("Share of Evaluated Test Items (%)")
    ax.set_ylim(0, 108)
    ax.set_title("Round-to-Final Revision Transition Breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    save_fig(fig, "fig05_revision_transition", out_dir)


def plot_f06_harm_help(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "efficiency_summary.csv")
    order_map = {m: i for i, m in enumerate(METHOD_ORDER)}
    rows_sorted = sorted(rows, key=lambda r: order_map.get(r["method"], 99))

    meths = [METHOD_LABELS.get(r["method"], r["method"]) for r in rows_sorted]
    help_rates = [_safe_float(r["helpful_rate_pct"], 0.0) or 0.0 for r in rows_sorted]
    harm_rates = [_safe_float(r["harmful_rate_pct"], 0.0) or 0.0 for r in rows_sorted]

    x = np.arange(len(meths))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.0, 4.6))
    b1 = ax.bar(x - w / 2, help_rates, width=w, label="Helpful Revision Rate (%)", color=COLORS["green"])
    b2 = ax.bar(x + w / 2, harm_rates, width=w, label="Harmful Revision Rate (%)", color=COLORS["red"])
    for bar, v in zip(b1, help_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)
    for bar, v in zip(b2, harm_rates):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(meths, rotation=18, ha="right")
    ax.set_ylabel("Percentage of Test Items (%)")
    ax.set_ylim(0, max([1.0] + help_rates + harm_rates) * 1.28)
    ax.set_title("Helpful vs Harmful Revision Rates Across Methods")
    ax.legend(frameon=False, loc="upper left")
    save_fig(fig, "fig06_revision_harm_help", out_dir)


def plot_f07_calibration_reliability(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "calibration_bins.csv")
    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    ax.plot([0, 1], [0, 1], "k--", linewidth=1.2, label="Perfect Calibration")

    raw_ece = _safe_float(rows[0].get("raw_ece"), None)
    platt_ece = _safe_float(rows[0].get("platt_ece"), None)
    iso_ece = _safe_float(rows[0].get("iso_ece"), None)

    for col_x, col_y, label, color, marker, ece_v in [
        ("raw_conf", "raw_acc", "Raw Evaluator Score", COLORS["red"], "o", raw_ece),
        ("platt_conf", "platt_acc", "Platt Scaling", COLORS["navy"], "s", platt_ece),
        ("iso_conf", "iso_acc", "Isotonic Calibration", COLORS["teal"], "^", iso_ece),
    ]:
        xs, ys = [], []
        for r in rows:
            xv = _safe_float(r.get(col_x), None)
            yv = _safe_float(r.get(col_y), None)
            if xv is not None and yv is not None:
                xs.append(xv)
                ys.append(yv)
        if xs:
            lbl = f"{label} (ECE={ece_v:.4f})" if ece_v is not None else label
            ax.plot(xs, ys, marker=marker, color=color, linewidth=1.8, markersize=6, label=lbl)

    ax.set_xlabel("Mean Predicted Confidence")
    ax.set_ylabel("Empirical Accuracy")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Out-of-Fold Evaluator Reliability Diagram")
    ax.legend(frameon=False, loc="upper left")
    save_fig(fig, "fig07_calibration_reliability", out_dir)


def plot_f08_calibration_by_domain(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "summary_table.csv")
    prop_rows = [r for r in rows if r.get("method") == "proposed" and r.get("ablation") == "A0"]
    if not prop_rows:
        raise ValueError("No proposed A0 rows found in summary_table.csv")

    doms = [_short_domain(_domain_key(r)) for r in prop_rows]
    raw_ece = [_safe_float(r["mean_raw_ece"], 0.0) or 0.0 for r in prop_rows]
    cal_ece = [_safe_float(r["mean_cal_ece"], 0.0) or 0.0 for r in prop_rows]

    x = np.arange(len(doms))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w / 2, raw_ece, width=w, label="Raw Evaluator Score ECE", color=COLORS["red"])
    b2 = ax.bar(x + w / 2, cal_ece, width=w, label="Calibrated Reliability ECE", color=COLORS["green"])
    for bar, v in zip(b1, raw_ece):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
    for bar, v in zip(b2, cal_ece):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.005, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(doms, rotation=18, ha="right")
    ax.set_ylabel("Expected Calibration Error (ECE)")
    ax.set_ylim(0, max([0.05] + raw_ece + cal_ece) * 1.25)
    ax.set_title("Test-Time Evaluator Calibration Error (ECE) Across Benchmarks")
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, "fig08_calibration_by_domain", out_dir)


def plot_f09_risk_coverage(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "risk_coverage.csv")
    cov = [_safe_float(r["coverage_pct"], 0.0) or 0.0 for r in rows]
    cal_acc = [_safe_float(r["cal_accuracy_pct"], 0.0) or 0.0 for r in rows]
    raw_acc = [_safe_float(r["raw_accuracy_pct"], 0.0) or 0.0 for r in rows]

    fig, ax = plt.subplots(figsize=(6.6, 4.6))
    ax.plot(cov, cal_acc, marker="s", color=COLORS["navy"], linewidth=2.0, label="Calibrated Confidence (Platt)")
    ax.plot(cov, raw_acc, marker="o", linestyle="--", color=COLORS["orange"], linewidth=1.8, label="Raw Evaluator Score")
    ax.set_xlabel("Coverage (% of Most Confident Items Retained)")
    ax.set_ylabel("Selective Prediction Accuracy (%)")
    ax.set_title("Risk-Coverage Trade-Off Under Confidence Filtering")
    ax.legend(frameon=False, loc="lower left")
    save_fig(fig, "fig09_risk_coverage", out_dir)


def plot_f10_correlation_heatmap(metrics_dir: str, out_dir: str):
    path = os.path.join(metrics_dir, "correlation_fit.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Required CSV missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        reader = list(csv.reader(f))
    if len(reader) < 2:
        raise ValueError(f"correlation_fit.csv has insufficient rows: {path}")

    names = [n.replace("Evaluator", "").replace("_", " ").strip() for n in reader[0][1:]]
    mat = np.array([[float(x) for x in r[1:]] for r in reader[1:]], dtype=float)

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    im = ax.imshow(mat, vmin=-0.1, vmax=1.0, cmap="YlOrRd")
    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=22, ha="right")
    ax.set_yticklabels(names)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            col = "white" if mat[i, j] > 0.65 else "black"
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color=col, fontsize=8.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Error Correlation (rho)")
    ax.set_title("Estimated Evaluator Error-Correlation Matrix (Sigma)")
    save_fig(fig, "fig10_error_correlation_heatmap", out_dir)


def plot_f11_effective_votes(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "correlation_by_domain.csv")
    doms = [_short_domain(r["domain"]) for r in rows]
    k_vals = [_safe_float(r["k_evaluators"], 0.0) or 0.0 for r in rows]
    neff_vals = [_safe_float(r["n_eff"], 0.0) or 0.0 for r in rows]
    rhos = [_safe_float(r["mean_rho"], 0.0) or 0.0 for r in rows]

    x = np.arange(len(doms))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.bar(x - w / 2, k_vals, width=w, label="Nominal Evaluators (K)", color=COLORS["gray"], alpha=0.75)
    b2 = ax.bar(x + w / 2, neff_vals, width=w, label="Effective Independent Voters (N_eff)", color=COLORS["blue"])
    for bar, neff, rho in zip(b2, neff_vals, rhos):
        ax.text(bar.get_x() + bar.get_width() / 2, neff + 0.08, f"{neff:.2f}\n(rho={rho:.2f})",
                ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(doms, rotation=18, ha="right")
    ax.set_ylabel("Number of Votes")
    ax.set_ylim(0, max([5.0] + k_vals + neff_vals) * 1.25)
    ax.set_title("Nominal vs Correlation-Adjusted Effective Vote Count Across Domains")
    ax.legend(frameon=False, loc="upper right")
    save_fig(fig, "fig11_effective_vote_count", out_dir)


def plot_f12_correlated_faults(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "robustness_correlated_faults.csv")
    rates = [_safe_float(r["fault_rate_pct"], 0.0) or 0.0 for r in rows]
    prop_acc = [_safe_float(r["proposed_acc_pct"], 0.0) or 0.0 for r in rows]
    naive_acc = [_safe_float(r["naive_acc_pct"], 0.0) or 0.0 for r in rows]

    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.plot(rates, prop_acc, marker="s", color=COLORS["navy"], linewidth=2.0, label="Proposed (Calibrated + Sigma-Discounted)")
    ax.plot(rates, naive_acc, marker="o", linestyle="--", color=COLORS["red"], linewidth=1.8, label="Naive Majority Vote")
    for x, yp, yn in zip(rates, prop_acc, naive_acc):
        ax.text(x, yp + 1.2, f"{yp:.1f}%", ha="center", fontsize=8, color=COLORS["navy"])
        ax.text(x, yn - 3.2, f"{yn:.1f}%", ha="center", fontsize=8, color=COLORS["red"])

    ax.set_xlabel("Synthetic Correlated Fault Injection Rate (%)")
    ax.set_ylabel("Decision Accuracy (%)")
    ax.set_ylim(max(0, min(naive_acc) - 10), 104)
    ax.set_title("Synthetic Fault-Injection Benchmark (vs. Real LLM Audit in Table 7)")
    ax.legend(frameon=False, loc="lower left")
    save_fig(fig, "fig12_correlated_fault_robustness", out_dir)


def plot_f13_minority_recovery(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "robustness_minority_recovery.csv")
    setups = [r["setup"] for r in rows]
    rates = [_safe_float(r["recovery_rate_pct"], 0.0) or 0.0 for r in rows]
    cols = [COLORS["gray"], COLORS["orange"], COLORS["blue"], COLORS["purple"], COLORS["green"]]

    x = np.arange(len(setups))
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    bars = ax.bar(x, rates, width=0.55, color=[cols[i % len(cols)] for i in range(len(setups))])
    for bar, r, row in zip(bars, rates, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, r + 1.5,
                f"{r:.1f}%\n({row['recovered']}/{row['total']})", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x)
    ax.set_xticklabels(setups, rotation=15, ha="right")
    ax.set_ylabel("Correct-Minority Recovery Rate (%)")
    ax.set_ylim(0, 112)
    ax.set_title("Synthetic Parametric Stress Test: 3 Correlated Noisy vs. 1 Calibrated Voter")
    save_fig(fig, "fig13_correct_minority_recovery", out_dir)


def plot_f14_permutation_flip(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "robustness_permutation.csv")
    methods = [r["method"] for r in rows]
    flips = [_safe_float(r["flip_rate_pct"], 0.0) or 0.0 for r in rows]

    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    cols = [COLORS["red"], COLORS["orange"], COLORS["green"]]
    bars = ax.bar(np.arange(len(methods)), flips, width=0.50, color=[cols[i % len(cols)] for i in range(len(methods))])
    for bar, fval, row in zip(bars, flips, rows):
        ax.text(bar.get_x() + bar.get_width() / 2, fval + 0.8,
                f"{fval:.2f}% ({row['flips']}/{row['trials']})", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=12, ha="right")
    ax.set_ylabel("Decision Flip Rate (%)")
    ax.set_ylim(0, max([10.0] + flips) * 1.25)
    ax.set_title("Sensitivity to Critique Ordering Permutations (Lower = Better)")
    save_fig(fig, "fig14_permutation_flip_rate", out_dir)


def plot_f15_position_verbosity(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "robustness_bias.csv")
    pos = [r for r in rows if r.get("experiment") == "position"]
    verb = [r for r in rows if r.get("experiment") == "verbosity"]
    if not pos and not verb:
        raise ValueError("robustness_bias.csv has neither position nor verbosity rows")

    n_panels = (1 if pos else 0) + (1 if verb else 0)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.4), sharey=True)
    if n_panels == 1:
        axes = [axes]

    idx = 0
    for title, sub, xlabel in [
        ("(a) Position Bias (Adversarial Critique Placement)", pos, "Adversarial Critique Position"),
        ("(b) Verbosity Bias (Critique Length Multiplier)", verb, "Critique Verbosity Multiplier"),
    ]:
        if not sub:
            continue
        ax = axes[idx]
        idx += 1
        conds = [r["condition"] for r in sub]
        ser = [_safe_float(r["serialized_sway_pct"], 0.0) or 0.0 for r in sub]
        prop = [_safe_float(r["proposed_sway_pct"], 0.0) or 0.0 for r in sub]
        x = np.arange(len(conds))
        w = 0.35
        ax.bar(x - w / 2, ser, width=w, label="Serialized LLM Supervisor", color=COLORS["red"])
        ax.bar(x + w / 2, prop, width=w, label="Proposed Order-Robust Set Agg.", color=COLORS["green"])
        for xi, s_v, p_v in zip(x, ser, prop):
            ax.text(xi - w / 2, s_v + 0.8, f"{s_v:.1f}%", ha="center", va="bottom", fontsize=8)
            ax.text(xi + w / 2, p_v + 0.8, f"{p_v:.1f}%", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(conds)
        ax.set_xlabel(xlabel)
        ax.set_title(title)

    axes[0].set_ylabel("Adversarial Sway Rate (%)")
    axes[0].set_ylim(0, max([15.0] + [_safe_float(r["serialized_sway_pct"], 0.0) or 0.0 for r in rows]) * 1.25)
    axes[0].legend(frameon=False, loc="upper left")
    save_fig(fig, "fig15_position_verbosity_bias", out_dir)


def plot_f16_policy_learning_curve(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "rl_training_curve.csv")
    ep = [_safe_float(r["episode"], i + 1) for i, r in enumerate(rows)]
    lin_cm = [_safe_float(r["linucb_cum_mean"], 0.0) or 0.0 for r in rows]
    dqn_cm = [_safe_float(r["dqn_cum_mean"], 0.0) or 0.0 for r in rows]
    fix_cm = [_safe_float(r["fixed_cum_mean"], 0.0) or 0.0 for r in rows]
    orc_cm = [_safe_float(r["oracle_cum_mean"], 0.0) or 0.0 for r in rows]
    regret = [_safe_float(r["linucb_regret"], 0.0) or 0.0 for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6))
    ax1.plot(ep, orc_cm, linestyle=":", color=COLORS["gray"], linewidth=1.6, label=f"Oracle Ceiling ({orc_cm[-1]:.3f})")
    ax1.plot(ep, lin_cm, color=COLORS["navy"], linewidth=2.1, label=f"LinUCB Contextual Bandit ({lin_cm[-1]:.3f})")
    ax1.plot(ep, dqn_cm, color=COLORS["teal"], linewidth=1.8, label=f"Lightweight DQN ({dqn_cm[-1]:.3f})")
    ax1.plot(ep, fix_cm, linestyle="--", color=COLORS["red"], linewidth=1.6, label=f"Fixed Threshold ({fix_cm[-1]:.3f})")
    ax1.set_xlabel("Calibration Episode (Disjoint Validation/Train Items)")
    ax1.set_ylabel("Cumulative Mean Episode Reward")
    ax1.set_title("(a) RL Controller Training Convergence")
    ax1.legend(frameon=False, loc="lower right")

    ax2.plot(ep, regret, color=COLORS["orange"], linewidth=2.0, label=f"LinUCB Cumulative Regret (Final={regret[-1]:.2f})")
    ax2.set_xlabel("Calibration Episode")
    ax2.set_ylabel("Cumulative Regret vs Oracle")
    ax2.set_title("(b) Contextual Bandit Sublinear Regret Growth")
    ax2.legend(frameon=False, loc="upper left")

    save_fig(fig, "fig16_policy_learning_curve", out_dir)


def plot_f17_policy_actions(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "rl_action_distribution.csv")
    bins = [f"{r['uncertainty_bin']}\n(n={r['count']})" for r in rows]
    x = np.arange(len(bins))
    acts = [
        ("ACCEPT_pct", "ACCEPT", COLORS["green"]),
        ("REVISE_pct", "REVISE", COLORS["blue"]),
        ("VERIFY_MORE_pct", "VERIFY_MORE", COLORS["orange"]),
        ("SUPPRESS_pct", "SUPPRESS", COLORS["purple"]),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bottoms = np.zeros(len(bins))
    for col_key, label, color in acts:
        vals = np.array([_safe_float(r.get(col_key), 0.0) or 0.0 for r in rows])
        ax.bar(x, vals, bottom=bottoms, width=0.52, label=label, color=color, edgecolor="white")
        for xi, b, v in zip(x, bottoms, vals):
            if v >= 4.0:
                ax.text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center",
                        fontsize=8.5, color="white", fontweight="bold")
        bottoms += vals

    ax.set_xticks(x)
    ax.set_xticklabels(bins)
    ax.set_ylabel("Test-Time Controller Action Share (%)")
    ax.set_ylim(0, 108)
    ax.set_title("LinUCB Action Distribution Stratified by Epistemic Uncertainty")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=4, frameon=False)
    save_fig(fig, "fig17_policy_action_by_uncertainty", out_dir)


def plot_f18_component_ablation(metrics_dir: str, out_dir: str):
    rows = _load_csv_rows(metrics_dir, "ablation_summary.csv")
    abl_order = ["A0", "A1", "A3", "A5", "A7", "A8", "A9", "A10"]
    present_abls = [a for a in abl_order if any(r["ablation"] == a for r in rows)]
    if not present_abls:
        raise ValueError("No valid ablation rows in ablation_summary.csv")

    domains = sorted({_domain_key(r) for r in rows})
    by_pair = {(_domain_key(r), r["ablation"]): r for r in rows}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))
    dom_palette = [COLORS["navy"], COLORS["teal"], COLORS["orange"], COLORS["purple"], COLORS["brown"]]
    x = np.arange(len(present_abls))
    w = 0.78 / max(1, len(domains))

    for d_idx, dom in enumerate(domains):
        accs = [_safe_float(by_pair.get((dom, a), {}).get("accuracy"), 0.0) or 0.0 for a in present_abls]
        offset = (d_idx - (len(domains) - 1) / 2.0) * w
        ax1.bar(
            x + offset, accs, width=w * 0.92,
            label=_short_domain(dom),
            color=dom_palette[d_idx % len(dom_palette)],
        )
    ax1.set_xticks(x)
    ax1.set_xticklabels(present_abls)
    ax1.set_ylabel("Accuracy / Pass Rate (%)")
    ax1.set_title("(a) Multi-Domain Component-Wise Ablation Accuracy")
    ax1.legend(frameon=False, loc="lower left")

    # Right panel: Macro Delta vs A0 across all ablated domains + mean tokens
    deltas, tok_means = [], []
    for a in present_abls:
        d_vals, t_vals = [], []
        for dom in domains:
            if (dom, a) in by_pair and (dom, "A0") in by_pair:
                acc_a = _safe_float(by_pair[(dom, a)]["accuracy"], 0.0) or 0.0
                acc_0 = _safe_float(by_pair[(dom, "A0")]["accuracy"], 0.0) or 0.0
                d_vals.append(acc_a - acc_0)
                t_vals.append(_safe_float(by_pair[(dom, a)]["mean_tokens_per_item"], 0.0) or 0.0)
        deltas.append(float(np.mean(d_vals)) if d_vals else 0.0)
        tok_means.append(float(np.mean(t_vals)) if t_vals else 0.0)

    bar_cols = [COLORS["navy"] if a == "A0" else (COLORS["green"] if d >= 0 else COLORS["red"]) for a, d in zip(present_abls, deltas)]
    bars = ax2.barh(np.arange(len(present_abls)), deltas, color=bar_cols, height=0.55)
    ax2.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    for yi, (bar, d, tk) in enumerate(zip(bars, deltas, tok_means)):
        ha = "left" if d >= 0 else "right"
        pad = 0.08 if d >= 0 else -0.08
        ax2.text(d + pad, yi, f"{d:+.2f}pp ({tk:.0f} tok)", va="center", ha=ha, fontsize=8)
    ax2.set_yticks(np.arange(len(present_abls)))
    ax2.set_yticklabels([ABLATION_LABELS.get(a, a) for a in present_abls])
    ax2.set_xlabel("Macro Accuracy Delta Relative to A0 Full Proposed (pp)")
    ax2.set_title("(b) Component Contribution Summary Across Domains")
    xmin, xmax = ax2.get_xlim()
    span = max(2.0, xmax - xmin)
    ax2.set_xlim(xmin - 0.25 * span, xmax + 0.30 * span)

    save_fig(fig, "fig18_component_ablation", out_dir)


PLOTTERS: List[Tuple[str, Callable[[str, str], None]]] = [
    ("fig01", plot_f01_domain_accuracy),
    ("fig02", plot_f02_paired_forest),
    ("fig03", plot_f03_wikiqa_camera),
    ("fig04", plot_f04_accuracy_pareto),
    ("fig05", plot_f05_revision_transition),
    ("fig06", plot_f06_harm_help),
    ("fig07", plot_f07_calibration_reliability),
    ("fig08", plot_f08_calibration_by_domain),
    ("fig09", plot_f09_risk_coverage),
    ("fig10", plot_f10_correlation_heatmap),
    ("fig11", plot_f11_effective_votes),
    ("fig12", plot_f12_correlated_faults),
    ("fig13", plot_f13_minority_recovery),
    ("fig14", plot_f14_permutation_flip),
    ("fig15", plot_f15_position_verbosity),
    ("fig16", plot_f16_policy_learning_curve),
    ("fig17", plot_f17_policy_actions),
    ("fig18", plot_f18_component_ablation),
]


def main():
    args = parse_args()
    os.makedirs(args.figures_dir, exist_ok=True)
    failures = []
    for name, fn in PLOTTERS:
        try:
            fn(args.metrics_dir, args.figures_dir)
        except Exception as exc:
            failures.append((name, repr(exc)))
            if args.strict_real_data:
                print(f"[ERROR] {name}: {exc}", file=sys.stderr)
            else:
                print(f"[WARN] Skipped {name}: {exc}")

    if failures and args.strict_real_data:
        raise RuntimeError(
            f"Strict real-data plotting failed on {len(failures)}/18 figures: "
            + "; ".join(f"{n}: {e}" for n, e in failures)
        )
    print(f"Completed {len(PLOTTERS) - len(failures)}/{len(PLOTTERS)} real-data figures in {args.figures_dir}.")


if __name__ == "__main__":
    main()
