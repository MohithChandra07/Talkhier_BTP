"""
Interactive AI Product Management Cost-Quality & Guardrail Dashboard (Replit-Ready).

Run locally or on Replit (CPU-only, zero GPU dependencies):
    PYTHONPATH=src uvicorn app.pm_dashboard:app --host 0.0.0.0 --port 8000
    # or: python main.py
"""

import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from app.ui_template import render_portfolio_html  # noqa: E402
from multiagent.logic_verifier import verify_argument_validity  # noqa: E402
from multiagent.verifiers import (  # noqa: E402
    count_weighted_chars,
    safe_eval_math_expression,
    verify_camera_constraints,
)

METRICS_DIR = os.path.join(ROOT_DIR, "results", "metrics")
FIGURES_DIR = os.path.join(ROOT_DIR, "results", "figures")


def _read_csv(filename: str) -> List[Dict[str, Any]]:
    path = os.path.join(METRICS_DIR, filename)
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(val: Any, default: float = 0.0) -> float:
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def load_dashboard_payload() -> Dict[str, Any]:
    """Loads all real experimental CSVs & hardware/config metadata from disk."""
    efficiency = _read_csv("efficiency_summary.csv")
    summary = _read_csv("summary_table.csv")
    stats = _read_csv("statistical_tests.csv")
    ablations = _read_csv("ablation_summary.csv")
    camera = _read_csv("camera_metrics.csv")
    wikiqa = _read_csv("wikiqa_rouge_metrics.csv")
    rl_dist = _read_csv("rl_action_distribution.csv")
    cal_bins = _read_csv("calibration_bins.csv")
    risk_cov = _read_csv("risk_coverage.csv")
    corr_dom = _read_csv("correlation_by_domain.csv")
    perm = _read_csv("robustness_permutation.csv")
    bias = _read_csv("robustness_bias.csv")
    faults = _read_csv("robustness_correlated_faults.csv")
    minority = _read_csv("robustness_minority_recovery.csv")
    gpu_spec = _read_csv("gpu_hardware_spec.csv")
    sota_2025 = _read_csv("sota_2025_matched_summary.csv")
    gain_attribution = _read_csv("gain_attribution_decomposition.csv")
    react_fair = _read_csv("react_fair_comparison.csv")
    linucb_cv = _read_csv("linucb_cv_and_policies.csv")
    natural_minority = _read_csv("natural_llm_minority_audit.csv")
    live_adv_peers = _read_csv("robustness_live_adversarial_peers.csv")
    revision_audit = _read_csv("revision_validation_audit.csv")
    llama31_eff_path = os.path.join(ROOT_DIR, "results", "metrics_llama31", "efficiency_summary.csv")
    llama31_eff: List[Dict[str, Any]] = []
    if os.path.exists(llama31_eff_path):
        with open(llama31_eff_path, "r", newline="", encoding="utf-8") as lf:
            llama31_eff = list(csv.DictReader(lf))

    figures = []
    if os.path.isdir(FIGURES_DIR):
        figures = sorted(f for f in os.listdir(FIGURES_DIR) if f.endswith(".png"))

    return {
        "efficiency": efficiency,
        "summary_a0": [r for r in summary if r.get("ablation") == "A0"],
        "pooled_stats": [r for r in stats if r.get("dataset_domain") == "OVERALL_POOLED"],
        "pooled_no_camera_stats": [r for r in stats if r.get("dataset_domain") == "POOLED_WITHOUT_CAMERA"],
        "stats_all": stats,
        "ablations": ablations,
        "camera": camera,
        "wikiqa": wikiqa,
        "rl_action_distribution": rl_dist,
        "calibration_bins": cal_bins,
        "risk_coverage": risk_cov,
        "correlation_by_domain": corr_dom,
        "robustness": {
            "permutation": perm,
            "bias": bias,
            "faults": faults,
            "minority": minority,
            "live_adv_peers": live_adv_peers,
            "natural_minority": natural_minority,
        },
        "sota_2025": sota_2025,
        "gain_attribution": gain_attribution,
        "react_fair": react_fair,
        "linucb_cv": linucb_cv,
        "revision_audit": revision_audit,
        "llama31_efficiency": llama31_eff,
        "gpu_spec": gpu_spec,
        "figures": figures,
    }


def compute_roi_projection(
    monthly_queries: int,
    cost_per_million_tokens: float,
    baseline_method: str,
    efficiency_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Calculates unit-economics & guardrail ROI using real efficiency_summary.csv."""
    rows = efficiency_rows if efficiency_rows is not None else _read_csv("efficiency_summary.csv")
    by_method = {r["method"]: r for r in rows}
    if "proposed" not in by_method or baseline_method not in by_method:
        raise ValueError(f"Missing efficiency rows for proposed or baseline '{baseline_method}'.")

    prop = by_method["proposed"]
    base = by_method[baseline_method]

    p_tok = _num(prop["mean_tokens_per_item"])
    b_tok = _num(base["mean_tokens_per_item"])
    p_acc = _num(prop["micro_accuracy"])
    b_acc = _num(base["micro_accuracy"])
    p_harm_pct = _num(prop["harmful_rate_pct"])
    b_harm_pct = _num(base["harmful_rate_pct"])
    p_lat = _num(prop["mean_latency_s"])
    b_lat = _num(base["mean_latency_s"])

    p_cost = (monthly_queries * p_tok / 1_000_000.0) * cost_per_million_tokens
    b_cost = (monthly_queries * b_tok / 1_000_000.0) * cost_per_million_tokens

    p_regressions = monthly_queries * (p_harm_pct / 100.0)
    b_regressions = monthly_queries * (b_harm_pct / 100.0)
    latency_saved_hrs = (monthly_queries * (b_lat - p_lat)) / 3600.0

    return {
        "baseline_method": baseline_method,
        "monthly_queries": monthly_queries,
        "cost_per_million_tokens": cost_per_million_tokens,
        "proposed_accuracy_pct": p_acc,
        "baseline_accuracy_pct": b_acc,
        "accuracy_delta_pp": round(p_acc - b_acc, 2),
        "proposed_monthly_cost_usd": round(p_cost, 2),
        "baseline_monthly_cost_usd": round(b_cost, 2),
        "monthly_savings_usd": round(b_cost - p_cost, 2),
        "token_reduction_pct": round(100.0 * (b_tok - p_tok) / b_tok, 2) if b_tok > 0 else 0.0,
        "proposed_harmful_regressions": round(p_regressions, 1),
        "baseline_harmful_regressions": round(b_regressions, 1),
        "regressions_prevented": round(b_regressions - p_regressions, 1),
        "latency_saved_hours_per_month": round(latency_saved_hrs, 1),
    }


class ROICalcRequest(BaseModel):
    monthly_queries: int = Field(default=1000000, ge=1000, le=100000000)
    cost_per_million_tokens: float = Field(default=0.80, ge=0.01, le=100.0)
    baseline_method: str = Field(default="talkhier")


class AdVerifyRequest(BaseModel):
    headline: str = Field(..., min_length=1, max_length=500)
    description: str = Field(..., min_length=1, max_length=1000)
    keyword: str = Field(default="")
    headline_limit: int = Field(default=30, ge=5, le=200)
    desc_limit: int = Field(default=90, ge=10, le=500)


class MathVerifyRequest(BaseModel):
    expression: str = Field(..., min_length=1, max_length=300)


class LogicVerifyRequest(BaseModel):
    premises: str = Field(..., min_length=1, max_length=1000)
    conclusion: str = Field(..., min_length=1, max_length=500)


app = FastAPI(
    title="TalkHier AI Product Control & Guardrail Explorer",
    description="Interactive explorer for 4,269-item multi-agent benchmarks, unit economics, and live guardrails.",
    version="2.2",
)

if os.path.isdir(FIGURES_DIR):
    app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "metrics_dir_exists": os.path.isdir(METRICS_DIR)}


@app.get("/api/metrics")
def get_metrics() -> Dict[str, Any]:
    return load_dashboard_payload()


@app.post("/api/roi")
def post_roi(req: ROICalcRequest) -> Dict[str, Any]:
    try:
        return compute_roi_projection(
            monthly_queries=req.monthly_queries,
            cost_per_million_tokens=req.cost_per_million_tokens,
            baseline_method=req.baseline_method,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/verify_ad")
def post_verify_ad(req: AdVerifyRequest) -> Dict[str, Any]:
    payload_json = json.dumps(
        {"Headline": [req.headline], "Description": [req.description]},
        ensure_ascii=False,
    )
    res = verify_camera_constraints(
        payload_json,
        headline_limit=req.headline_limit,
        desc_limit=req.desc_limit,
        keyword=req.keyword,
    )
    res["headline_weighted_chars"] = count_weighted_chars(req.headline)
    res["description_weighted_chars"] = count_weighted_chars(req.description)
    return res


@app.post("/api/verify_math")
def post_verify_math(req: MathVerifyRequest) -> Dict[str, Any]:
    expr = req.expression.strip()
    if "=" in expr and "==" not in expr and "!=" not in expr and "<=" not in expr and ">=" not in expr:
        expr = expr.replace("=", "==", 1)
    ok, result = safe_eval_math_expression(expr)
    if ok and "Equation holds: False" in result:
        ok = False
    return {"valid": ok, "evaluation": result}


@app.post("/api/verify_logic")
def post_verify_logic(req: LogicVerifyRequest) -> Dict[str, Any]:
    premise_lines = [line.strip() for line in req.premises.replace(";", "\n").splitlines() if line.strip()]
    return verify_argument_validity(premise_lines, req.conclusion.strip())


@app.get("/", response_class=HTMLResponse)
def dashboard_home() -> HTMLResponse:
    return HTMLResponse(content=render_portfolio_html(payload=load_dashboard_payload(), is_static=False))
