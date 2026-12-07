"""
Static GitHub Pages Builder for TalkHier AI Product Control & Guardrail Explorer.

Generates:
  - docs/index.html        (100% self-contained interactive website with real CSV telemetry embedded)
  - docs/figures/*.png     (18 real-data PNG figures copied from results/figures/)

Usage:
    PYTHONPATH=src python experiments/build_static_site.py
"""

import json
import os
import shutil
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
SRC_DIR = os.path.join(ROOT_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from app.pm_dashboard import FIGURES_DIR, load_dashboard_payload  # noqa: E402

DOCS_DIR = os.path.join(ROOT_DIR, "docs")
DOCS_FIGURES_DIR = os.path.join(DOCS_DIR, "figures")


STATIC_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TalkHier AI Product Control &amp; Guardrail Explorer</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root { --bg:#090f1c; --card:#111a2e; --card2:#0d1527; --border:#233250; --text:#eaf0ff; --muted:#95a7c8; --accent:#38bdf8; --green:#22c55e; --red:#ef4444; --gold:#f59e0b; }
  * { box-sizing: border-box; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); line-height: 1.5; }
  header { padding: 22px 32px; border-bottom: 1px solid var(--border); background: linear-gradient(125deg, #0b1327 0%, #172554 100%); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:16px; }
  header h1 { margin: 0 0 4px 0; font-size: 1.45rem; }
  header p { margin: 0; color: var(--muted); font-size: 0.9rem; }
  .header-links { display:flex; flex-wrap:wrap; gap:10px; }
  .header-links a { color: var(--accent); text-decoration:none; font-size:0.86rem; border:1px solid var(--border); padding:6px 12px; border-radius:8px; background:rgba(56,189,248,0.08); }
  nav { background: #0d1527; border-bottom: 1px solid var(--border); padding: 0 32px; display: flex; gap: 6px; overflow-x: auto; }
  .tab-btn { background: transparent; color: var(--muted); border: 0; border-bottom: 2px solid transparent; padding: 13px 18px; margin: 0; font-weight: 600; font-size: 0.9rem; cursor: pointer; border-radius: 0; white-space: nowrap; }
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
  footer { max-width: 1300px; margin: 0 auto 32px auto; padding: 0 24px; color: var(--muted); font-size: 0.82rem; text-align: center; }
</style>
</head>
<body>
<header>
  <div>
    <h1>TalkHier AI Product Control &amp; Guardrail Explorer</h1>
    <p>Matched Open-Weight Evaluation (<code>Qwen/Qwen2.5-7B-Instruct</code>) &middot; 4,269 Full Test Items &middot; Zero Test Leakage</p>
  </div>
  <div class="header-links">
    <a href="https://github.com/MohithChandra07/Talkhier_BTP" target="_blank" rel="noopener">GitHub Repository</a>
    <a href="https://github.com/MohithChandra07/Talkhier_BTP/blob/main/docs/PRODUCT_CASE_STUDY_AND_PRD.md" target="_blank" rel="noopener">Full Case Study &amp; PRD</a>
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
          <select id="baselineSelect" onchange="recalcROI()">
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
        <p class="small">Client-side execution of <code>verify_camera_constraints()</code> checking East Asian (width=2) + ASCII (width=1) weighted character limits and keyword grounding. <i>(TalkHier evaluates on Sony/CyberAgent's Japanese CAMERA dataset, so both English and Japanese copy work live.)</i></p>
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
        <h2>Client-Side Arithmetic &amp; SAT Logic Verifiers</h2>
        <label for="mathExpr">Arithmetic / Equation Check</label>
        <input id="mathExpr" value="(16 - 3 - 4) * 2 = 18" />
        <button class="action" onclick="runMathVerify()">Verify Math Expression</button>
        <div id="mathResult" style="margin-top:10px;"></div>
        <hr style="border-color:var(--border); margin:16px 0;" />
        <label for="logicPremises">Propositional Logic Premises (one per line, supports -&gt;, &lt;-&gt;, &amp;, |, ~, unicode)</label>
        <textarea id="logicPremises" rows="2">P -> Q
~Q</textarea>
        <label for="logicConclusion">Candidate Conclusion</label>
        <input id="logicConclusion" value="~P" />
        <button class="action" onclick="runLogicVerify()">Verify Deductive Validity (Truth-Table SAT)</button>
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
          <p class="small">Full case study &amp; PRD: <a href="https://github.com/MohithChandra07/Talkhier_BTP/blob/main/docs/PRODUCT_CASE_STUDY_AND_PRD.md" target="_blank" rel="noopener" style="color:var(--accent);">docs/PRODUCT_CASE_STUDY_AND_PRD.md</a></p>
        </div>
      </div>
      <div class="card">
        <h2>Hardware &amp; Reproducibility Telemetry</h2>
        <table id="gpuTable"></table>
      </div>
    </div>

    <div class="card">
      <h2>Research Figure Gallery (18 Real-Data Figures)</h2>
      <div style="display:flex; gap:12px; align-items:center; margin-bottom:12px;">
        <select id="figSelect" onchange="updateFigPreview()" style="max-width:460px;"></select>
      </div>
      <div class="fig-grid" id="figPreview"></div>
    </div>
  </section>
</main>

<footer>
  TalkHier BTP Portfolio Site &middot; Powered strictly by measured CSV outputs from 4,269 unseen test queries &middot; Static GitHub Pages Edition
</footer>

<script>
const DATA = __PAYLOAD_JSON__;
let paretoChartInst = null;
let domainChartInst = null;

function switchTab(id, btn) {
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  if (btn) btn.classList.add('active');
}

function init() {
  renderKPIs();
  renderEffTable();
  renderCharts();
  renderAblationAndRobustness();
  initGallery();
  recalcROI();
  runAdVerify();
  runMathVerify();
  runLogicVerify();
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

function recalcROI() {
  const monthlyQueries = Math.max(1000, parseInt(document.getElementById('monthlyQueries').value || '1000000', 10));
  const pricePerM = Math.max(0.01, parseFloat(document.getElementById('tokenPrice').value || '0.80'));
  const baseMeth = document.getElementById('baselineSelect').value;

  const prop = DATA.efficiency.find(r => r.method === 'proposed');
  const base = DATA.efficiency.find(r => r.method === baseMeth);
  if (!prop || !base) return;

  const pTok = parseFloat(prop.mean_tokens_per_item), bTok = parseFloat(base.mean_tokens_per_item);
  const pAcc = parseFloat(prop.micro_accuracy), bAcc = parseFloat(base.micro_accuracy);
  const pHarm = parseFloat(prop.harmful_rate_pct), bHarm = parseFloat(base.harmful_rate_pct);
  const pLat = parseFloat(prop.mean_latency_s), bLat = parseFloat(base.mean_latency_s);

  const pCost = (monthlyQueries * pTok / 1e6) * pricePerM;
  const bCost = (monthlyQueries * bTok / 1e6) * pricePerM;
  const savings = bCost - pCost;
  const tokRedPct = bTok > 0 ? (100 * (bTok - pTok) / bTok) : 0;
  const pReg = monthlyQueries * (pHarm / 100);
  const bReg = monthlyQueries * (bHarm / 100);
  const latHrs = (monthlyQueries * (bLat - pLat)) / 3600;

  document.getElementById('roiOutput').innerHTML = [
    ['Accuracy Delta', `${(pAcc - bAcc) >= 0 ? '+' : ''}${(pAcc - bAcc).toFixed(2)} pp`, `${pAcc}% vs ${bAcc}%`],
    ['Monthly Spend Savings', `$${savings.toLocaleString(undefined, {maximumFractionDigits:2})}`, `${tokRedPct.toFixed(1)}% token delta`],
    ['Regressions Prevented / Mo', `${Math.round(bReg - pReg).toLocaleString()}`, `${pReg.toFixed(0)} vs ${bReg.toFixed(0)}`],
    ['Latency Saved / Mo', `${latHrs.toLocaleString(undefined, {maximumFractionDigits:1})} hrs`, 'Across monthly volume'],
  ].map(([t,v,s]) => `<div class="roi-box"><div class="kpi-title">${t}</div><div style="font-size:1.3rem;font-weight:700;margin:4px 0;">${v}</div><div class="small">${s}</div></div>`).join('');
}

function renderEffTable() {
  const pooled = {};
  (DATA.pooled_stats || []).forEach(r => { pooled[r.comparison_tag.replace('_A0', '')] = r; });
  const rows = [...DATA.efficiency].sort((a, b) => parseFloat(b.macro_accuracy) - parseFloat(a.macro_accuracy));
  let html = `<thead><tr><th>Method</th><th>Items</th><th>Micro Acc</th><th>Macro Acc</th><th>Helpful (W-&gt;C)</th><th>Harmful (C-&gt;W)</th><th>Tokens/Item</th><th>Calls</th><th>Latency</th><th>Pooled Delta (Proposed - Method)</th></tr></thead><tbody>`;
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

function countWeightedChars(str) {
  let cnt = 0;
  for (const ch of String(str)) {
    const cp = ch.codePointAt(0);
    const isWide = (cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0x9FFF) ||
      (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0xF900 && cp <= 0xFAFF) ||
      (cp >= 0xFE10 && cp <= 0xFE6F) || (cp >= 0xFF01 && cp <= 0xFF60) ||
      (cp >= 0xFFE0 && cp <= 0xFFE6) || cp === 0x3000;
    cnt += isWide ? 2 : 1;
  }
  return cnt;
}

function setAdPreset(kind) {
  const presets = {
    en: { h: 'Flash Sale: AI Cloud GPUs', d: 'Spin up dedicated A100 instances in seconds with zero setup fee and reliable uptime.', k: 'A100' },
    jp: { h: '\u516c\u5f0f\u30aa\u30f3\u30e9\u30a4\u30f3\u9650\u5b9a\u30ad\u30e3\u30f3\u30da\u30fc\u30f3', d: '\u4eba\u6c17\u30a2\u30a4\u30c6\u30e0\u304c\u4eca\u3060\u3051\u7279\u5225\u4fa1\u683c\u3002\u9001\u6599\u7121\u6599\u3067\u304a\u5c4a\u3051\u3057\u307e\u3059\u3002', k: '\u9001\u6599\u7121\u6599' },
    fail: { h: 'Enterprise Cloud AI Platform With Extra Long Promotional Headline Exceeding Limit', d: 'Too long headline fails deterministic CCV character guardrail cleanly before release.', k: 'MissingToken' },
  };
  const p = presets[kind] || presets.en;
  document.getElementById('adHeadline').value = p.h;
  document.getElementById('adDesc').value = p.d;
  document.getElementById('adKeyword').value = p.k;
  runAdVerify();
}

function runAdVerify() {
  const h = document.getElementById('adHeadline').value;
  const d = document.getElementById('adDesc').value;
  const kw = document.getElementById('adKeyword').value.trim();
  const hW = countWeightedChars(h), dW = countWeightedChars(d);
  const violations = [];
  if (hW === 0 || hW > 30) violations.push(`Headline has ${hW} weighted chars (limit <= 30).`);
  if (dW === 0 || dW > 90) violations.push(`Description has ${dW} weighted chars (limit <= 90).`);
  const kwTokens = kw ? kw.split(/\\s+/).filter(w => w.length >= 2) : [];
  const combined = `${h} ${d}`;
  const kwMatched = kwTokens.filter(w => combined.includes(w)).length;
  const kwOverlap = kwTokens.length ? (kwMatched / kwTokens.length) : 1.0;
  const ok = violations.length === 0;
  const badge = ok ? '<span class="pill-ok">PASS (CCV=0)</span>' : '<span class="pill-bad">REVISE REQUIRED</span>';
  const msg = ok ? 'All character constraints satisfied (CCV=0).' : 'Constraint violations detected: ' + violations.join('; ');
  document.getElementById('adResult').innerHTML = `${badge} &nbsp; Headline: <b>${hW}/30</b> chars | Desc: <b>${dW}/90</b> chars | Keyword Match: <b>${(kwOverlap*100).toFixed(0)}%</b><div class="small" style="margin-top:6px;">${msg}</div>`;
}

function evalArithSafe(exprStr) {
  const tokens = exprStr.replace(/\\s+/g, '').match(/\\d+(?:\\.\\d+)?|[()+\\-*/^]/g);
  if (!tokens || tokens.join('') !== exprStr.replace(/\\s+/g, '')) throw new Error('Invalid math characters');
  let pos = 0;
  function parseExpr() {
    let val = parseTerm();
    while (tokens[pos] === '+' || tokens[pos] === '-') {
      const op = tokens[pos++];
      val = op === '+' ? val + parseTerm() : val - parseTerm();
    }
    return val;
  }
  function parseTerm() {
    let val = parsePow();
    while (tokens[pos] === '*' || tokens[pos] === '/') {
      const op = tokens[pos++];
      const rhs = parsePow();
      if (op === '/' && rhs === 0) throw new Error('Division by zero');
      val = op === '*' ? val * rhs : val / rhs;
    }
    return val;
  }
  function parsePow() {
    let val = parseFactor();
    while (tokens[pos] === '^') { pos++; val = Math.pow(val, parsePow()); }
    return val;
  }
  function parseFactor() {
    if (tokens[pos] === '-') { pos++; return -parseFactor(); }
    if (tokens[pos] === '(') {
      pos++;
      const v = parseExpr();
      if (tokens[pos++] !== ')') throw new Error('Missing )');
      return v;
    }
    const num = Number(tokens[pos++]);
    if (Number.isNaN(num)) throw new Error('Unexpected token');
    return num;
  }
  const res = parseExpr();
  if (pos !== tokens.length) throw new Error('Trailing tokens');
  return res;
}

function runMathVerify() {
  const raw = document.getElementById('mathExpr').value.trim();
  let ok = false, msg = '';
  try {
    if (raw.includes('==') || raw.includes('=')) {
      const parts = raw.split(/==|=/);
      if (parts.length !== 2) throw new Error('Expected LHS = RHS');
      const l = evalArithSafe(parts[0]), r = evalArithSafe(parts[1]);
      const eq = Math.abs(l - r) < 1e-9;
      ok = eq;
      msg = `Equation holds: ${eq ? 'True' : 'False'} (${l} vs ${r})`;
    } else {
      const val = evalArithSafe(raw);
      ok = true;
      msg = `Simplified=${val}`;
    }
  } catch (e) {
    ok = false;
    msg = `Eval error: ${e.message}`;
  }
  const badge = ok ? '<span class="pill-ok">VERIFIED</span>' : '<span class="pill-bad">ERROR / DISCREPANCY</span>';
  document.getElementById('mathResult').innerHTML = `${badge} <span class="small">${msg}</span>`;
}

function parseBoolAST(formula) {
  let s = formula
    .replace(/\\u2194|\\u2261|<->/g, '<->')
    .replace(/\\u2192|\\u2283|->/g, '->')
    .replace(/\\u2227|\\u2022|\\u00b7|&&/g, '&')
    .replace(/\\u2228|\\|\\|/g, '|')
    .replace(/\\u00ac|!/g, '~')
    .replace(/\\s+/g, '');
  const toks = s.match(/<->|->|[()&|~]|[A-Za-z]/g);
  if (!toks || toks.join('') !== s) throw new Error('Use single-letter vars A-Z and operators ~ & | -> <->');
  let i = 0;
  function pIff() {
    let left = pImp();
    while (toks[i] === '<->') { i++; const r = pImp(); left = { op:'IFF', left, right:r }; }
    return left;
  }
  function pImp() {
    let left = pOr();
    if (toks[i] === '->') { i++; return { op:'IMP', left, right:pImp() }; }
    return left;
  }
  function pOr() {
    let left = pAnd();
    while (toks[i] === '|') { i++; left = { op:'OR', left, right:pAnd() }; }
    return left;
  }
  function pAnd() {
    let left = pNot();
    while (toks[i] === '&') { i++; left = { op:'AND', left, right:pNot() }; }
    return left;
  }
  function pNot() {
    if (toks[i] === '~') { i++; return { op:'NOT', sub:pNot() }; }
    if (toks[i] === '(') { i++; const v = pIff(); if (toks[i++] !== ')') throw new Error('Unmatched ('); return v; }
    if (i < toks.length && /^[A-Za-z]$/.test(toks[i])) return { op:'VAR', name:toks[i++].toUpperCase() };
    throw new Error('Unexpected syntax near ' + (toks[i] || 'end'));
  }
  const ast = pIff();
  if (i !== toks.length) throw new Error('Unexpected trailing syntax');
  return ast;
}

function evalBoolAST(ast, env) {
  if (ast.op === 'VAR') return Boolean(env[ast.name]);
  if (ast.op === 'NOT') return !evalBoolAST(ast.sub, env);
  if (ast.op === 'AND') return evalBoolAST(ast.left, env) && evalBoolAST(ast.right, env);
  if (ast.op === 'OR') return evalBoolAST(ast.left, env) || evalBoolAST(ast.right, env);
  if (ast.op === 'IMP') return (!evalBoolAST(ast.left, env)) || evalBoolAST(ast.right, env);
  if (ast.op === 'IFF') return evalBoolAST(ast.left, env) === evalBoolAST(ast.right, env);
  return false;
}

function runLogicVerify() {
  try {
    const premLines = document.getElementById('logicPremises').value.replace(/;/g, '\\n').split(/\\r?\\n/).map(x => x.trim()).filter(Boolean);
    const concl = document.getElementById('logicConclusion').value.trim();
    if (!premLines.length || !concl) throw new Error('Enter at least 1 premise and conclusion');
    const premASTs = premLines.map(parseBoolAST);
    const conclAST = parseBoolAST(concl);
    const vars = Array.from(new Set((premLines.join(' ') + ' ' + concl).toUpperCase().match(/[A-Z]/g) || [])).sort();
    if (vars.length > 8) throw new Error('Too many distinct variables for browser table (max 8)');
    let counterexample = null;
    const total = 1 << vars.length;
    for (let mask = 0; mask < total; mask++) {
      const env = {};
      vars.forEach((v, idx) => { env[v] = Boolean((mask >> idx) & 1); });
      if (premASTs.every(a => evalBoolAST(a, env)) && !evalBoolAST(conclAST, env)) {
        counterexample = env;
        break;
      }
    }
    if (counterexample === null) {
      document.getElementById('logicResult').innerHTML = `<span class="pill-ok">DEDUCTIVELY VALID</span> <span class="small">All ${total} truth assignments satisfy entailment (Premises &amp; ~Conclusion is UNSAT).</span>`;
    } else {
      document.getElementById('logicResult').innerHTML = `<span class="pill-bad">INVALID</span> <span class="small">Counterexample falsifies conclusion: <code>${JSON.stringify(counterexample)}</code></span>`;
    }
  } catch (e) {
    document.getElementById('logicResult').innerHTML = `<span class="pill-bad">PARSE_FAILURE</span> <span class="small">${e.message}</span>`;
  }
}

function initGallery() {
  const sel = document.getElementById('figSelect');
  sel.innerHTML = DATA.figures.map(f => `<option value="${f}">${f}</option>`).join('');
  updateFigPreview();
}

function updateFigPreview() {
  const chosen = document.getElementById('figSelect').value;
  const highlights = [chosen, 'fig01_mmlu_domain_accuracy.png', 'fig04_accuracy_token_pareto.png', 'fig18_component_ablation.png'].filter((v, i, a) => v && a.indexOf(v) === i).slice(0, 3);
  document.getElementById('figPreview').innerHTML = highlights.map(f => `<div><div class="small" style="margin-bottom:4px;">${f}</div><img src="./figures/${f}" alt="${f}" /></div>`).join('');
}

init();
</script>
</body>
</html>
"""


def build_site() -> str:
    payload = load_dashboard_payload()
    if not payload.get("efficiency"):
        raise RuntimeError("Missing efficiency_summary.csv; run experiments/score.py first.")
    if len(payload.get("figures", [])) < 18:
        raise RuntimeError(f"Expected 18 PNG figures in {FIGURES_DIR}, found {len(payload.get('figures', []))}.")

    os.makedirs(DOCS_FIGURES_DIR, exist_ok=True)
    for fname in payload["figures"]:
        shutil.copy2(os.path.join(FIGURES_DIR, fname), os.path.join(DOCS_FIGURES_DIR, fname))

    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    html_out = STATIC_HTML_TEMPLATE.replace("__PAYLOAD_JSON__", safe_json)
    out_path = os.path.join(DOCS_DIR, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"Built static GitHub Pages site at {out_path} ({len(payload['figures'])} figures copied).")
    return out_path


if __name__ == "__main__":
    build_site()
