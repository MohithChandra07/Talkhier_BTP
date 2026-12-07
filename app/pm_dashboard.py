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
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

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

    figures = []
    if os.path.isdir(FIGURES_DIR):
        figures = sorted(f for f in os.listdir(FIGURES_DIR) if f.endswith(".png"))

    return {
        "efficiency": efficiency,
        "summary_a0": [r for r in summary if r.get("ablation") == "A0"],
        "pooled_stats": [r for r in stats if r.get("dataset_domain") == "OVERALL_POOLED"],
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
        },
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
    return HTMLResponse(content=DASHBOARD_HTML)


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TalkHier AI Product Control & Guardrail Explorer</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#090f1c; --card:#111a2e; --card2:#0d1527; --border:#233250; --text:#eaf0ff; --muted:#95a7c8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; --gold:#f59e0b; }
  * { box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 22px 32px; border-bottom: 1px solid var(--border); background: linear-gradient(125deg, #0b1327 0%, #172554 100%); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; }
  header h1 { margin: 0 0 4px 0; font-size: 1.45rem; }
  header p { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .header-links a { color: var(--accent); text-decoration:none; font-size:0.86rem; margin-left:14px; border:1px solid var(--border); padding:6px 12px; border-radius:8px; background:rgba(56,189,248,0.08); }
  nav { background: #0d1527; border-bottom: 1px solid var(--border); padding: 0 32px; display: flex; gap: 6px; overflow-x: auto; }
  .tab-btn { background: transparent; color: var(--muted); border: 0; border-bottom: 2px solid transparent; padding: 13px 18px; margin: 0; font-weight: 600; font-size: 0.9rem; cursor: pointer; border-radius: 0; }
  .tab-btn.active { color: var(--accent); border-bottom-color: var(--accent); }
  main { max-width: 1300px; margin: 0 auto; padding: 24px; }
  .tab-panel { display: none; gap: 20px; }
  .tab-panel.active { display: grid; }
  .kpis { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; }
  .kpi-title { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi-val { font-size: 1.8rem; font-weight: 700; margin: 6px 0 4px 0; color: var(--accent); }
  .kpi-sub { font-size: 0.83rem; color: var(--green); }
  .grid2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 18px; }
  h2 { font-size: 1.08rem; margin: 0 0 12px 0; border-left: 3px solid var(--accent); padding-left: 10px; }
  label { display: block; font-size: 0.84rem; color: var(--muted); margin: 8px 0 4px 0; }
  input, select, textarea { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 9px 11px; font-size: 0.9rem; }
  button.action { margin-top: 12px; background: var(--accent); color: #06101e; border: 0; border-radius: 8px; padding: 10px 16px; font-weight: 700; cursor: pointer; }
  button.action:hover { opacity: 0.92; }
  .roi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-top: 14px; }
  .roi-box { background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.86rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; }
  .pill-ok { background: rgba(34,197,94,0.16); color: #4ade80; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  .pill-bad { background: rgba(239,68,68,0.16); color: #f87171; padding: 2px 8px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }
  .fig-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }
  .fig-grid img { width: 100%; border-radius: 8px; border: 1px solid var(--border); background: #fff; }
  .small { font-size: 0.82rem; color: var(--muted); }
  .prd-box { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px; }
</style>
</head>
<body>
<header>
  <div>
    <h1>TalkHier AI Product Control &amp; Guardrail Explorer</h1>
    <p>Matched Open-Weight Evaluation (<code>Qwen/Qwen2.5-7B-Instruct</code>) · 4,269 Full Test Items · Zero Test Leakage</p>
  </div>
  <div class="header-links">
    <a href="https://github.com/MohithChandra07/Talkhier_BTP" target="_blank" rel="noopener">GitHub Repo</a>
    <a href="/api/metrics" target="_blank" rel="noopener">Raw JSON API</a>
  </div>
</header>

<nav>
  <button class="tab-btn active" onclick="switchTab('overview', this)">Executive Overview &amp; ROI</button>
  <button class="tab-btn" onclick="switchTab('ablations', this)">Ablations, RL &amp; Robustness</button>
  <button class="tab-btn" onclick="switchTab('sandbox', this)">Live Guardrail Sandbox</button>
  <button class="tab-btn" onclick="switchTab('prd', this)">Case Study, PRD &amp; Figures</button>
</nav>

<main>
  <!-- TAB 1: OVERVIEW & ROI -->
  <section id="tab-overview" class="tab-panel active">
    <div class="kpis" id="kpiStrip"></div>

    <div class="card">
      <h2>Product Unit Economics &amp; Regression SLA Calculator</h2>
      <p class="small">Simulate production token COGS, inference latency saved, and prevented harmful flips using measured per-query averages from <code>results/metrics/efficiency_summary.csv</code>.</p>
      <div style="display:grid; grid-template-columns:repeat(auto-fit, minmax(220px, 1fr)); gap:14px;">
        <div>
          <label for="monthlyQueries">Monthly Query Volume</label>
          <input id="monthlyQueries" type="number" value="1000000" min="1000" step="50000" />
        </div>
        <div>
          <label for="tokenPrice">Blended Inference Cost ($ / 1M tokens)</label>
          <input id="tokenPrice" type="number" value="0.80" min="0.05" step="0.05" />
        </div>
        <div>
          <label for="baselineSelect">Compare Proposed Against</label>
          <select id="baselineSelect">
            <option value="talkhier">TalkHier (Original Reproduced)</option>
            <option value="agentverse">AgentVerse</option>
            <option value="majority">Self-Consistency (5x)</option>
            <option value="react">ReAct + Tools</option>
            <option value="self_refine">Self-Refine</option>
            <option value="single">Zero-Shot CoT (Single)</option>
          </select>
        </div>
      </div>
      <button class="action" onclick="recalcROI()">Update Product ROI Projection</button>
      <div class="roi-grid" id="roiOutput"></div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Accuracy vs. Token Cost Pareto Frontier</h2>
        <canvas id="paretoChart" height="220"></canvas>
      </div>
      <div class="card">
        <h2>Per-Benchmark Accuracy Across 9 Full Splits</h2>
        <canvas id="domainChart" height="220"></canvas>
      </div>
    </div>

    <div class="card">
      <h2>7-Method Matched Efficiency &amp; Paired Significance Summary (N = 4,269)</h2>
      <div style="overflow-x:auto;"><table id="effTable"></table></div>
    </div>
  </section>

  <!-- TAB 2: ABLATIONS, RL & ROBUSTNESS -->
  <section id="tab-ablations" class="tab-panel">
    <div class="grid2">
      <div class="card">
        <h2>Calibration &amp; Selective Risk-Coverage</h2>
        <p class="small">Out-of-fold Stage-1 calibration (<code>N=267</code> disjoint): Platt ECE = <b>0.0157</b> vs. Raw 0.0454 (-65.4%).</p>
        <table id="riskTable"></table>
      </div>
      <div class="card">
        <h2>Test-Time RL Action Distribution by Uncertainty</h2>
        <p class="small">Learned <code>LinUCB</code> (&alpha;=0.0) policy routes routine queries cheaply and blocks blind flips.</p>
        <table id="rlDistTable"></table>
      </div>
    </div>

    <div class="grid2">
      <div class="card">
        <h2>Robustness: Permutation &amp; Bias Sway</h2>
        <table id="robustPermBiasTable"></table>
      </div>
      <div class="card">
        <h2>Robustness: Minority Recovery &amp; 80% Correlated Faults</h2>
        <table id="robustMinTable"></table>
      </div>
    </div>

    <div class="card">
      <h2>Multi-Domain Component Ablations (4 Reasoning Domains)</h2>
      <div style="overflow-x:auto;"><table id="ablationTable"></table></div>
    </div>
  </section>

  <!-- TAB 3: LIVE GUARDRAILS SANDBOX -->
  <section id="tab-sandbox" class="tab-panel">
    <div class="grid2">
      <div class="card">
        <h2>Ad-Copy Policy Guardrail (English &amp; CAMERA Japanese)</h2>
        <p class="small">Live execution of <code>verify_camera_constraints()</code> checking East Asian (width=2) + ASCII (width=1) weighted character limits and keyword grounding. <i>(Benchmark origin: TalkHier includes Sony/CyberAgent's Japanese CAMERA ad dataset, so both English and Japanese ads are supported.)</i></p>
        <div style="display:flex; flex-wrap:wrap; gap:8px; margin-bottom:6px;">
          <button type="button" class="action" style="margin-top:0; padding:6px 10px; font-size:0.78rem; background:#1e293b; color:#e2e8f0;" onclick="setAdPreset('en')">Preset: English Ad</button>
          <button type="button" class="action" style="margin-top:0; padding:6px 10px; font-size:0.78rem; background:#1e293b; color:#e2e8f0;" onclick="setAdPreset('jp')">Preset: CAMERA Japanese</button>
          <button type="button" class="action" style="margin-top:0; padding:6px 10px; font-size:0.78rem; background:#1e293b; color:#e2e8f0;" onclick="setAdPreset('fail')">Preset: Over-Limit Violation</button>
        </div>
        <label for="adHeadline">Ad Headline (Limit &le; 30 weighted chars)</label>
        <input id="adHeadline" value="Flash Sale: AI Cloud GPUs" />
        <label for="adDesc">Ad Description (Limit &le; 90 weighted chars)</label>
        <textarea id="adDesc" rows="2">Spin up dedicated A100 instances in seconds with zero setup fee and reliable uptime.</textarea>
        <label for="adKeyword">Required Keyword (optional)</label>
        <input id="adKeyword" value="A100" />
        <button class="action" onclick="runAdVerify()">Check Ad Policy Compliance</button>
        <div id="adResult" style="margin-top:12px;"></div>
      </div>

      <div class="card">
        <h2>SymPy Math &amp; Propositional SAT Logic Verifiers</h2>
        <label for="mathExpr">Arithmetic / Equation Check (SymPy)</label>
        <input id="mathExpr" value="(16 - 3 - 4) * 2 = 18" />
        <button class="action" onclick="runMathVerify()">Verify Math Expression</button>
        <div id="mathResult" style="margin-top:10px;"></div>
        <hr style="border-color:var(--border); margin:16px 0;" />
        <label for="logicPremises">Propositional Logic Premises (one per line, supports -&gt;, &amp;, |, ~, unicode symbols)</label>
        <textarea id="logicPremises" rows="2">P -> Q
~Q</textarea>
        <label for="logicConclusion">Candidate Conclusion</label>
        <input id="logicConclusion" value="~P" />
        <button class="action" onclick="runLogicVerify()">Verify Deductive Validity (SAT Countermodel)</button>
        <div id="logicResult" style="margin-top:10px;"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4: CASE STUDY, PRD & FIGURES -->
  <section id="tab-prd" class="tab-panel">
    <div class="grid2">
      <div class="card">
        <h2>Executive Case Study &amp; Condensed PRD</h2>
        <div class="prd-box">
          <p><b>Problem:</b> Multi-agent refinement teams frequently flip correct initial drafts into errors (TalkHier <code>174</code> regressions, AgentVerse <code>261</code>) and waste tokens on redundant correlated peers (<i>N</i><sub>eff</sub> = 1.08&ndash;1.43).</p>
          <p><b>Solution:</b> Disjoint Platt calibration (-65.4% ECE), Ledoit-Wolf redundancy discounting, canonical order-robust set aggregation (0% flips), and conservative <code>LinUCB</code> gating separating deterministic constraint failures from probabilistic LLM checks.</p>
          <p><b>Product Trade-Off Decision:</b> Iterative tool loops (<code>ReAct</code>) win on CAMERA formatting (<code>80.6%</code> vs <code>67.3%</code>) yet drop 11 long prompts and trigger <code>155</code> harmful flips. Combining our <code>0</code>-regression consensus gate with iterative character trimming in <code>VERIFY_MORE</code> is prioritized as <b>P0 for v3</b>.</p>
          <p class="small">Full case study &amp; PRD: <code>docs/PRODUCT_CASE_STUDY_AND_PRD.md</code> · Final experimental report: <code>Progress reports/09_Final_Experimental_Report_Full_Splits.md</code>.</p>
        </div>
      </div>
      <div class="card">
        <h2>Hardware &amp; Reproducibility Telemetry</h2>
        <table id="gpuTable"></table>
      </div>
    </div>

    <div class="card">
      <h2>Research Figure Gallery (Generated Strictly from Real CSVs)</h2>
      <div style="display:flex; gap:12px; align-items:center; margin-bottom:12px;">
        <select id="figSelect" onchange="updateFigPreview()" style="max-width:460px;"></select>
      </div>
      <div class="fig-grid" id="figPreview"></div>
    </div>
  </section>
</main>

<script>
let DATA = null;
let paretoChartInst = null;
let domainChartInst = null;

function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

async function init() {
  const res = await fetch('/api/metrics');
  DATA = await res.json();
  renderKPIs();
  renderEffTable();
  renderCharts();
  renderAblationAndRobustness();
  initGallery();
  await recalcROI();
  await runAdVerify();
  await runMathVerify();
  await runLogicVerify();
}

function renderKPIs() {
  const prop = DATA.efficiency.find(r => r.method === 'proposed') || {};
  const th = DATA.efficiency.find(r => r.method === 'talkhier') || {};
  const camP = DATA.camera.find(r => r.method === 'proposed') || {};
  const camT = DATA.camera.find(r => r.method === 'talkhier') || {};
  const delta = (parseFloat(prop.micro_accuracy || 0) - parseFloat(th.micro_accuracy || 0)).toFixed(2);
  const kpis = [
    { t: 'Pooled Micro Accuracy', v: (prop.micro_accuracy || '--') + '%', s: '+' + delta + ' pp vs TalkHier (p < 1e-6)' },
    { t: 'Harmful Regressions (C -> W)', v: (prop.harmful_revisions || '0') + ' / ' + (prop.total_items || '4269'), s: 'Down from ' + (th.harmful_revisions || '174') + ' in TalkHier' },
    { t: 'Token Savings vs TalkHier', v: '-21.6%', s: (prop.mean_tokens_per_item || '--') + ' vs ' + (th.mean_tokens_per_item || '--') + ' tok/item' },
    { t: 'CAMERA Ad Compliance Pass', v: (camP.pass_rate_pct || '--') + '%', s: 'Up from ' + (camT.pass_rate_pct || '--') + '% (+12.50 pp)' },
    { t: 'Stage-1 Platt Calibration ECE', v: '0.0157', s: '-65.4% error vs raw (0.0454)' },
  ];
  document.getElementById('kpiStrip').innerHTML = kpis.map(k =>
    `<div class="card"><div class="kpi-title">${k.t}</div><div class="kpi-val">${k.v}</div><div class="kpi-sub">${k.s}</div></div>`
  ).join('');
}

async function recalcROI() {
  const payload = {
    monthly_queries: parseInt(document.getElementById('monthlyQueries').value || '1000000', 10),
    cost_per_million_tokens: parseFloat(document.getElementById('tokenPrice').value || '0.80'),
    baseline_method: document.getElementById('baselineSelect').value,
  };
  const r = await (await fetch('/api/roi', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) })).json();
  document.getElementById('roiOutput').innerHTML = [
    ['Accuracy Delta', `${r.accuracy_delta_pp >= 0 ? '+' : ''}${r.accuracy_delta_pp} pp`, `${r.proposed_accuracy_pct}% vs ${r.baseline_accuracy_pct}%`],
    ['Monthly Spend Savings', `$${r.monthly_savings_usd.toLocaleString()}`, `${r.token_reduction_pct}% token delta`],
    ['Regressions Prevented / Mo', `${r.regressions_prevented.toLocaleString()}`, `${r.proposed_harmful_regressions} vs ${r.baseline_harmful_regressions}`],
    ['Latency Saved / Mo', `${r.latency_saved_hours_per_month.toLocaleString()} hrs`, 'Across monthly volume'],
  ].map(([t,v,s]) => `<div class="roi-box"><div class="kpi-title">${t}</div><div style="font-size:1.3rem;font-weight:700;margin:4px 0;">${v}</div><div class="small">${s}</div></div>`).join('');
}

function renderEffTable() {
  const pooled = {};
  (DATA.pooled_stats || []).forEach(r => { pooled[r.comparison_tag.replace('_A0', '')] = r; });
  const rows = [...DATA.efficiency].sort((a, b) => parseFloat(b.macro_accuracy) - parseFloat(a.macro_accuracy));
  let html = `<thead><tr><th>Method</th><th>Items</th><th>Micro Acc</th><th>Macro Acc</th><th>Helpful (W->C)</th><th>Harmful (C->W)</th><th>Tokens/Item</th><th>Calls</th><th>Latency</th><th>Pooled Delta (Proposed - Method)</th></tr></thead><tbody>`;
  for (const r of rows) {
    const p = pooled[r.method];
    const pTxt = r.method === 'proposed' ? '<span class="pill-ok">Reference System</span>' : (p ? `${parseFloat(p.delta_pp) >= 0 ? '+' : ''}${p.delta_pp} pp [${p.ci95_low}, ${p.ci95_high}] (p=${p.mcnemar_p_value})` : '--');
    const hBadge = parseInt(r.harmful_revisions, 10) === 0 ? `<span class="pill-ok">0 (0.00%)</span>` : `<span class="pill-bad">${r.harmful_revisions} (${r.harmful_rate_pct}%)</span>`;
    html += `<tr><td><strong>${r.method}</strong></td><td>${r.total_items}</td><td>${r.micro_accuracy}%</td><td>${r.macro_accuracy}%</td><td>${r.helpful_revisions}</td><td>${hBadge}</td><td>${r.mean_tokens_per_item}</td><td>${r.mean_llm_calls}</td><td>${r.mean_latency_s}s</td><td>${pTxt}</td></tr>`;
  }
  document.getElementById('effTable').innerHTML = html + '</tbody>';
}

function renderCharts() {
  if (typeof Chart === 'undefined') return;
  const pts = DATA.efficiency.map(r => ({ label: r.method, x: parseFloat(r.mean_tokens_per_item), y: parseFloat(r.micro_accuracy) }));
  if (paretoChartInst) paretoChartInst.destroy();
  paretoChartInst = new Chart(document.getElementById('paretoChart'), {
    type: 'scatter',
    data: {
      datasets: pts.map(p => ({
        label: p.label,
        data: [{ x: p.x, y: p.y }],
        pointRadius: p.label === 'proposed' ? 10 : 7,
        backgroundColor: p.label === 'proposed' ? '#38bdf8' : (p.label === 'talkhier' ? '#f59e0b' : '#94a3b8'),
      })),
    },
    options: {
      plugins: { legend: { labels: { color: '#eaf0ff' } } },
      scales: {
        x: { title: { display: true, text: 'Mean Tokens / Item', color: '#95a7c8' }, ticks: { color: '#95a7c8' }, grid: { color: '#1e293b' } },
        y: { title: { display: true, text: 'Pooled Micro Accuracy (%)', color: '#95a7c8' }, ticks: { color: '#95a7c8' }, grid: { color: '#1e293b' } },
      },
    },
  });

  const domOrder = ['formal_logic','college_physics','machine_learning','us_foreign_policy','moral_scenarios','wikiqa','camera','gsm8k','math'];
  const getAcc = (dom, meth) => {
    const f = DATA.summary_a0.find(r => (r.dataset === 'mmlu' ? r.domain : r.dataset) === dom && r.method === meth);
    return f ? parseFloat(f.accuracy) : 0;
  };
  if (domainChartInst) domainChartInst.destroy();
  domainChartInst = new Chart(document.getElementById('domainChart'), {
    type: 'bar',
    data: {
      labels: domOrder,
      datasets: [
        { label: 'Proposed', data: domOrder.map(d => getAcc(d, 'proposed')), backgroundColor: '#38bdf8' },
        { label: 'TalkHier (Repro.)', data: domOrder.map(d => getAcc(d, 'talkhier')), backgroundColor: '#f59e0b' },
        { label: 'Single CoT', data: domOrder.map(d => getAcc(d, 'single')), backgroundColor: '#64748b' },
      ],
    },
    options: {
      plugins: { legend: { labels: { color: '#eaf0ff' } } },
      scales: {
        x: { ticks: { color: '#95a7c8' }, grid: { color: '#1e293b' } },
        y: { max: 100, ticks: { color: '#95a7c8' }, grid: { color: '#1e293b' } },
      },
    },
  });
}

function renderAblationAndRobustness() {
  document.getElementById('riskTable').innerHTML =
    '<thead><tr><th>Coverage</th><th>Platt Selective Acc</th><th>Raw Score Acc</th></tr></thead><tbody>' +
    (DATA.risk_coverage || []).map(r => `<tr><td>${r.coverage_pct}%</td><td><b>${r.cal_accuracy_pct}%</b></td><td>${r.raw_accuracy_pct}%</td></tr>`).join('') + '</tbody>';

  document.getElementById('rlDistTable').innerHTML =
    '<thead><tr><th>Uncertainty Bin</th><th>Count</th><th>ACCEPT</th><th>VERIFY_MORE</th><th>SUPPRESS</th><th>REVISE</th></tr></thead><tbody>' +
    (DATA.rl_action_distribution || []).map(r => `<tr><td>${r.uncertainty_bin}</td><td>${r.count}</td><td>${r.ACCEPT_pct}%</td><td>${r.VERIFY_MORE_pct}%</td><td>${r.SUPPRESS_pct}%</td><td>${r.REVISE_pct}%</td></tr>`).join('') + '</tbody>';

  const permRows = (DATA.robustness.permutation || []).map(r => `<tr><td>Perm: ${r.method}</td><td><b>${r.flip_rate_pct}%</b> (${r.flips}/${r.trials})</td></tr>`).join('');
  const biasRows = (DATA.robustness.bias || []).map(r => `<tr><td>Bias (${r.experiment}: ${r.condition})</td><td>Serialized <b>${r.serialized_sway_pct}%</b> vs Proposed <b>${r.proposed_sway_pct}%</b></td></tr>`).join('');
  document.getElementById('robustPermBiasTable').innerHTML = '<thead><tr><th>Stress Condition</th><th>Result</th></tr></thead><tbody>' + permRows + biasRows + '</tbody>';

  const minRows = (DATA.robustness.minority || []).map(r => `<tr><td>Minority (${r.setup})</td><td><b>${r.recovery_rate_pct}%</b> (${r.recovered}/${r.total})</td></tr>`).join('');
  const cfRows = (DATA.robustness.faults || []).filter(r => ['0.0','40.0','80.0'].includes(String(r.fault_rate_pct))).map(r => `<tr><td>Fault Rate ${r.fault_rate_pct}%</td><td>Proposed <b>${r.proposed_acc_pct}%</b> vs Naive <b>${r.naive_acc_pct}%</b></td></tr>`).join('');
  document.getElementById('robustMinTable').innerHTML = '<thead><tr><th>Adversarial Scenario</th><th>Accuracy / Recovery</th></tr></thead><tbody>' + minRows + cfRows + '</tbody>';

  const ablRows = (DATA.ablations || []).filter(r => ['mmlu','wikiqa','gsm8k'].includes(r.dataset) && ['formal_logic','college_physics','wikiqa','gsm8k'].includes(r.domain));
  document.getElementById('ablationTable').innerHTML =
    '<thead><tr><th>Domain</th><th>Ablation</th><th>N</th><th>Acc</th><th>Help</th><th>Harm</th><th>Tokens</th><th>Cal ECE</th></tr></thead><tbody>' +
    ablRows.map(r => `<tr><td>${r.domain}</td><td><b>${r.ablation}</b></td><td>${r.n_items}</td><td>${r.accuracy}%</td><td>${r.helpful_revisions}</td><td>${parseInt(r.harmful_revisions,10) === 0 ? '<span class="pill-ok">0</span>' : '<span class="pill-bad">'+r.harmful_revisions+'</span>'}</td><td>${r.mean_tokens_per_item}</td><td>${r.mean_cal_ece}</td></tr>`).join('') + '</tbody>';

  document.getElementById('gpuTable').innerHTML =
    '<thead><tr><th>GPU</th><th>Device</th><th>VRAM Total</th><th>Used</th><th>Driver</th></tr></thead><tbody>' +
    (DATA.gpu_spec || []).map(r => `<tr><td>GPU ${r.gpu_index}</td><td>${r.gpu_name}</td><td>${r.memory_total_mib} MiB</td><td>${r.memory_used_mib} MiB</td><td>${r.driver_version}</td></tr>`).join('') + '</tbody>';
}

async function setAdPreset(kind) {
  const presets = {
    en: { h: 'Flash Sale: AI Cloud GPUs', d: 'Spin up dedicated A100 instances in seconds with zero setup fee and reliable uptime.', k: 'A100' },
    jp: { h: '\u516c\u5f0f\u30aa\u30f3\u30e9\u30a4\u30f3\u9650\u5b9a\u30ad\u30e3\u30f3\u30da\u30fc\u30f3', d: '\u4eba\u6c17\u30a2\u30a4\u30c6\u30e0\u304c\u4eca\u3060\u3051\u7279\u5225\u4fa1\u683c\u3002\u9001\u6599\u7121\u6599\u3067\u304a\u5c4a\u3051\u3057\u307e\u3059\u3002', k: '\u9001\u6599\u7121\u6599' },
    fail: { h: 'Enterprise Cloud AI Platform With Extra Long Promotional Headline Exceeding Limit', d: 'Too long headline fails deterministic CCV character guardrail cleanly before release.', k: 'MissingToken' },
  };
  const p = presets[kind] || presets.en;
  document.getElementById('adHeadline').value = p.h;
  document.getElementById('adDesc').value = p.d;
  document.getElementById('adKeyword').value = p.k;
  await runAdVerify();
}

async function runAdVerify() {
  const payload = {
    headline: document.getElementById('adHeadline').value,
    description: document.getElementById('adDesc').value,
    keyword: document.getElementById('adKeyword').value,
  };
  const r = await (await fetch('/api/verify_ad', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(payload) })).json();
  const badge = r.is_valid ? '<span class="pill-ok">PASS (CCV=0)</span>' : '<span class="pill-bad">REVISE REQUIRED</span>';
  document.getElementById('adResult').innerHTML = `${badge} &nbsp; Headline: <b>${r.headline_weighted_chars}/30</b> chars | Desc: <b>${r.description_weighted_chars}/90</b> chars | Keyword Match: <b>${(r.kw_overlap*100).toFixed(0)}%</b><div class="small" style="margin-top:6px;">${r.report}</div>`;
}

async function runMathVerify() {
  const expr = document.getElementById('mathExpr').value;
  const r = await (await fetch('/api/verify_math', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ expression: expr }) })).json();
  const badge = r.valid ? '<span class="pill-ok">VERIFIED</span>' : '<span class="pill-bad">ERROR / DISCREPANCY</span>';
  document.getElementById('mathResult').innerHTML = `${badge} <span class="small">${r.evaluation}</span>`;
}

async function runLogicVerify() {
  const premises = document.getElementById('logicPremises').value;
  const conclusion = document.getElementById('logicConclusion').value;
  const r = await (await fetch('/api/verify_logic', { method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({ premises, conclusion }) })).json();
  const badge = r.is_valid === true ? '<span class="pill-ok">DEDUCTIVELY VALID</span>' : '<span class="pill-bad">' + (r.status || 'INVALID') + '</span>';
  const ce = r.counterexample ? ' | Counterexample: <code>' + JSON.stringify(r.counterexample) + '</code>' : '';
  document.getElementById('logicResult').innerHTML = `${badge} <span class="small">${r.reason || ''}${ce}</span>`;
}

function initGallery() {
  const sel = document.getElementById('figSelect');
  sel.innerHTML = DATA.figures.map(f => `<option value="${f}">${f}</option>`).join('');
  updateFigPreview();
}

function updateFigPreview() {
  const chosen = document.getElementById('figSelect').value;
  const highlights = [chosen, 'fig01_mmlu_domain_accuracy.png', 'fig04_accuracy_token_pareto.png', 'fig18_component_ablation.png'].filter((v, i, a) => v && a.indexOf(v) === i).slice(0, 3);
  document.getElementById('figPreview').innerHTML = highlights.map(f => `<div><div class="small" style="margin-bottom:4px;">${f}</div><img src="/figures/${f}" alt="${f}" /></div>`).join('');
}

init();
</script>
</body>
</html>
"""
