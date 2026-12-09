"""
Shared Anthropic/Stripe-style Editorial Product Case Study & Explorer UI Renderer.

Single source of truth consumed by:
  - app/pm_dashboard.py (FastAPI interactive server mode: is_static=False)
  - experiments/build_static_site.py (100% static GitHub Pages mode: is_static=True)
"""

import json
from typing import Any, Dict, Optional

_STATIC_TRANSPORT_JS = r"""
const IS_STATIC = true;
const FIGURES_BASE = './figures/';
const DATA = __PAYLOAD_JSON__;

async function loadInitialData() {
  return DATA;
}

async function computeROIMode(monthlyQueries, pricePerM, baseMeth) {
  const prop = DATA.efficiency.find(r => r.method === 'proposed');
  const base = DATA.efficiency.find(r => r.method === baseMeth);
  if (!prop || !base) return null;
  const pTok = parseFloat(prop.mean_tokens_per_item), bTok = parseFloat(base.mean_tokens_per_item);
  const pAcc = parseFloat(prop.micro_accuracy), bAcc = parseFloat(base.micro_accuracy);
  const pHarm = parseFloat(prop.harmful_rate_pct), bHarm = parseFloat(base.harmful_rate_pct);
  const pLat = parseFloat(prop.mean_latency_s), bLat = parseFloat(base.mean_latency_s);
  const pCost = (monthlyQueries * pTok / 1e6) * pricePerM;
  const bCost = (monthlyQueries * bTok / 1e6) * pricePerM;
  const bReg = monthlyQueries * (bHarm / 100);
  const pReg = monthlyQueries * (pHarm / 100);
  return {
    proposed_accuracy_pct: pAcc,
    baseline_accuracy_pct: bAcc,
    accuracy_delta_pp: Number((pAcc - bAcc).toFixed(2)),
    monthly_savings_usd: Number((bCost - pCost).toFixed(2)),
    proposed_monthly_cost_usd: Number(pCost.toFixed(2)),
    baseline_monthly_cost_usd: Number(bCost.toFixed(2)),
    token_reduction_pct: Number((bTok > 0 ? (100 * (bTok - pTok) / bTok) : 0).toFixed(2)),
    proposed_harmful_regressions: Number(pReg.toFixed(1)),
    baseline_harmful_regressions: Number(bReg.toFixed(1)),
    regressions_prevented: Number((bReg - pReg).toFixed(1)),
    latency_saved_hours_per_month: Number(((monthlyQueries * (bLat - pLat)) / 3600).toFixed(1)),
  };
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

async function verifyAdMode(headline, description, keyword) {
  const hW = countWeightedChars(headline), dW = countWeightedChars(description);
  const violations = [];
  if (hW === 0 || hW > 30) violations.push(`Headline has ${hW} weighted chars (limit <= 30).`);
  if (dW === 0 || dW > 90) violations.push(`Description has ${dW} weighted chars (limit <= 90).`);
  const kwTrim = keyword.trim();
  const kwTokens = kwTrim ? kwTrim.split(/\s+/).filter(w => w.length >= 2) : [];
  const combined = `${headline} ${description}`;
  const kwMatched = kwTokens.filter(w => combined.includes(w)).length;
  const kwOverlap = kwTokens.length ? (kwMatched / kwTokens.length) : 1.0;
  const ok = violations.length === 0;
  return {
    is_valid: ok,
    headline_weighted_chars: hW,
    description_weighted_chars: dW,
    kw_overlap: kwOverlap,
    report: ok ? 'All character constraints satisfied (CCV=0).' : 'Constraint violations detected: ' + violations.join('; '),
  };
}

function evalArithSafe(exprStr) {
  const clean = exprStr.replace(/\s+/g, '');
  const tokens = clean.match(/\d+(?:\.\d+)?|[()+\-*/^]/g);
  if (!tokens || tokens.join('') !== clean) throw new Error('Invalid math characters');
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

async function verifyMathMode(expr) {
  const raw = expr.trim();
  try {
    if (raw.includes('==') || raw.includes('=')) {
      const parts = raw.split(/==|=/);
      if (parts.length !== 2) throw new Error('Expected LHS = RHS');
      const l = evalArithSafe(parts[0]), r = evalArithSafe(parts[1]);
      const eq = Math.abs(l - r) < 1e-9;
      return { valid: eq, evaluation: `Equation holds: ${eq ? 'True' : 'False'} (${l} vs ${r})` };
    }
    const val = evalArithSafe(raw);
    return { valid: true, evaluation: `Simplified=${val}` };
  } catch (e) {
    return { valid: false, evaluation: `Eval error: ${e.message}` };
  }
}

function parseBoolAST(formula) {
  const s = formula
    .replace(/\u2194|\u2261|<->/g, '<->')
    .replace(/\u2192|\u2283|->/g, '->')
    .replace(/\u2227|\u2022|\u00b7|&&/g, '&')
    .replace(/\u2228|\|\|/g, '|')
    .replace(/\u00ac|!/g, '~')
    .replace(/\s+/g, '');
  const toks = s.match(/<->|->|[()&|~]|[A-Za-z]/g);
  if (!toks || toks.join('') !== s) throw new Error('Use single-letter vars A-Z and operators ~ & | -> <->');
  let i = 0;
  function pIff() {
    let left = pImp();
    while (toks[i] === '<->') { i++; const r = pImp(); left = { op:'IFF', left, right:r }; }
    return left;
  }
  function pImp() {
    const left = pOr();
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

async function verifyLogicMode(premises, conclusion) {
  try {
    const premLines = premises.replace(/;/g, '\n').split(/\r?\n/).map(x => x.trim()).filter(Boolean);
    const concl = conclusion.trim();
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
      return {
        is_valid: true,
        status: 'DEDUCTIVELY VALID',
        reason: `All ${total} truth assignments satisfy entailment (Premises & ~Conclusion is UNSAT).`,
        counterexample: null,
      };
    }
    return {
      is_valid: false,
      status: 'INVALID',
      reason: 'Counterexample satisfies premises while falsifying conclusion.',
      counterexample,
    };
  } catch (e) {
    return { is_valid: null, status: 'PARSE_FAILURE', reason: e.message, counterexample: null };
  }
}
"""

_FASTAPI_TRANSPORT_JS = r"""
const IS_STATIC = false;
const FIGURES_BASE = '/figures/';
let DATA = __PAYLOAD_JSON__;

async function loadInitialData() {
  if (!DATA || !DATA.efficiency) {
    DATA = await (await fetch('/api/metrics')).json();
  }
  return DATA;
}

async function computeROIMode(monthlyQueries, pricePerM, baseMeth) {
  const res = await fetch('/api/roi', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      monthly_queries: monthlyQueries,
      cost_per_million_tokens: pricePerM,
      baseline_method: baseMeth,
    }),
  });
  return res.json();
}

async function verifyAdMode(headline, description, keyword) {
  const res = await fetch('/api/verify_ad', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ headline, description, keyword }),
  });
  return res.json();
}

async function verifyMathMode(expression) {
  const res = await fetch('/api/verify_math', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ expression }),
  });
  return res.json();
}

async function verifyLogicMode(premises, conclusion) {
  const res = await fetch('/api/verify_logic', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ premises, conclusion }),
  });
  return res.json();
}
"""

_EDITORIAL_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>TalkHier AI Product Control — Eliminating Silent Quality Regressions</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin />
<link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500;0,6..72,600;1,6..72,400&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
  :root {
    --bg: #FAF8F4;
    --surface: #FFFFFF;
    --linen: #F2EDE3;
    --linen-2: #EAE3D5;
    --ink: #171614;
    --ink-soft: #4B463F;
    --muted: #7C7469;
    --rule: #E3DCCE;
    --rule-strong: #C9BFA9;
    --coral: #C85A32;
    --coral-dark: #A64320;
    --coral-soft: rgba(200, 90, 50, 0.09);
    --emerald: #1B6B46;
    --emerald-soft: rgba(27, 107, 70, 0.10);
    --amber: #B45309;
    --amber-soft: rgba(180, 83, 9, 0.10);
    --crimson: #B91C1C;
    --crimson-soft: rgba(185, 28, 28, 0.09);
    --serif: 'Newsreader', Georgia, 'Times New Roman', serif;
    --sans: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    --mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace;
  }

  * { box-sizing: border-box; }
  html { scroll-behavior: smooth; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    line-height: 1.65;
    -webkit-font-smoothing: antialiased;
  }

  a { color: var(--coral); text-decoration: none; }
  a:hover { text-decoration: underline; }
  code, pre, .mono { font-family: var(--mono); }

  /* Sticky Editorial Masthead */
  .masthead {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(250, 248, 244, 0.93);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--rule);
  }
  .masthead-inner {
    max-width: 1180px;
    margin: 0 auto;
    padding: 13px 28px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    flex-wrap: wrap;
  }
  .brand {
    display: flex;
    align-items: baseline;
    gap: 10px;
  }
  .brand-title {
    font-family: var(--serif);
    font-size: 1.15rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: var(--ink);
  }
  .brand-badge {
    font-family: var(--mono);
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    padding: 2px 7px;
    border: 1px solid var(--rule-strong);
    border-radius: 4px;
    color: var(--ink-soft);
    background: var(--linen);
  }
  .nav-links {
    display: flex;
    align-items: center;
    gap: 6px;
    overflow-x: auto;
    scrollbar-width: none;
  }
  .nav-links::-webkit-scrollbar { display: none; }
  .nav-pill {
    font-size: 0.82rem;
    font-weight: 500;
    color: var(--ink-soft);
    padding: 5px 11px;
    border-radius: 999px;
    white-space: nowrap;
    transition: background 0.15s ease, color 0.15s ease;
  }
  .nav-pill:hover, .nav-pill.active {
    background: var(--ink);
    color: var(--bg);
    text-decoration: none;
  }
  .ext-links { display: flex; gap: 8px; }
  .ext-btn {
    font-size: 0.79rem;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 6px;
    border: 1px solid var(--rule-strong);
    color: var(--ink);
    background: var(--surface);
  }
  .ext-btn:hover { background: var(--linen); text-decoration: none; }

  /* Container & Section Rhythm */
  .container {
    max-width: 1180px;
    margin: 0 auto;
    padding: 0 28px;
  }
  section.chapter {
    padding: 56px 0;
    border-bottom: 1px solid var(--rule);
  }
  section.chapter:last-of-type { border-bottom: 0; }

  .eyebrow {
    font-family: var(--mono);
    font-size: 0.74rem;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: var(--coral);
    font-weight: 600;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .eyebrow::before {
    content: '';
    display: inline-block;
    width: 18px;
    height: 1.5px;
    background: var(--coral);
  }
  h1, h2, h3 { font-family: var(--serif); margin: 0; font-weight: 500; letter-spacing: -0.025em; }
  h1 {
    font-size: clamp(2.15rem, 4.1vw, 3.35rem);
    line-height: 1.09;
    max-width: 18ch;
  }
  h1 em {
    font-style: italic;
    color: var(--coral);
  }
  h2.chapter-title {
    font-size: clamp(1.65rem, 2.6vw, 2.2rem);
    line-height: 1.18;
    margin-bottom: 10px;
  }
  .lead {
    font-size: 1.07rem;
    color: var(--ink-soft);
    max-width: 72ch;
    margin: 16px 0 0 0;
  }
  .meta-strip {
    display: flex;
    flex-wrap: wrap;
    gap: 10px 18px;
    margin-top: 22px;
    padding-top: 16px;
    border-top: 1px solid var(--rule);
    font-size: 0.83rem;
    color: var(--ink-soft);
  }
  .meta-strip span strong { color: var(--ink); font-weight: 600; }

  /* Editorial KPI Strip */
  .kpi-ribbon {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 14px;
    margin-top: 34px;
  }
  .kpi-cell {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-top: 2.5px solid var(--ink);
    border-radius: 6px;
    padding: 18px 18px 16px;
  }
  .kpi-cell.accent { border-top-color: var(--coral); }
  .kpi-cell.good { border-top-color: var(--emerald); }
  .kpi-label {
    font-family: var(--mono);
    font-size: 0.71rem;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: var(--muted);
  }
  .kpi-num {
    font-family: var(--serif);
    font-variant-numeric: tabular-nums;
    font-size: 2.05rem;
    font-weight: 600;
    line-height: 1.15;
    margin: 6px 0 4px;
    color: var(--ink);
  }
  .kpi-cell.accent .kpi-num { color: var(--coral); }
  .kpi-cell.good .kpi-num { color: var(--emerald); }
  .kpi-delta { font-size: 0.8rem; color: var(--ink-soft); }

  /* Cards & Grids */
  .grid-2 { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 20px; }
  .grid-3 { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 18px; }
  @media (max-width: 900px) {
    .grid-2, .grid-3 { grid-template-columns: 1fr; }
  }
  .panel {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 22px 24px;
  }
  .panel.linen { background: var(--linen); }
  .panel-title {
    font-family: var(--serif);
    font-size: 1.22rem;
    font-weight: 600;
    margin: 0 0 6px 0;
  }
  .panel-sub { font-size: 0.86rem; color: var(--ink-soft); margin: 0 0 16px 0; }

  /* Interactive 5-Stage Pipeline Architecture */
  .pipeline-wrap {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 10px;
    padding: 22px;
    margin-top: 22px;
  }
  .stage-nodes {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
  }
  @media (max-width: 960px) {
    .stage-nodes { grid-template-columns: 1fr; }
  }
  .stage-btn {
    text-align: left;
    background: var(--bg);
    border: 1px solid var(--rule);
    border-radius: 8px;
    padding: 13px 14px;
    cursor: pointer;
    transition: all 0.16s ease;
    position: relative;
  }
  .stage-btn:hover { border-color: var(--coral); background: var(--surface); }
  .stage-btn.active {
    background: var(--ink);
    color: var(--bg);
    border-color: var(--ink);
  }
  .stage-num {
    font-family: var(--mono);
    font-size: 0.71rem;
    text-transform: uppercase;
    color: var(--coral);
    font-weight: 600;
  }
  .stage-btn.active .stage-num { color: #F59E7B; }
  .stage-name {
    font-weight: 600;
    font-size: 0.9rem;
    margin: 4px 0 3px;
    line-height: 1.3;
  }
  .stage-stat { font-family: var(--mono); font-size: 0.74rem; color: var(--muted); }
  .stage-btn.active .stage-stat { color: #D5CEC2; }

  .stage-drawer {
    margin-top: 16px;
    padding: 18px 20px;
    background: var(--linen);
    border-left: 3px solid var(--coral);
    border-radius: 0 8px 8px 0;
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 18px;
  }
  @media (max-width: 780px) { .stage-drawer { grid-template-columns: 1fr; } }
  .drawer-tag {
    font-family: var(--mono);
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    font-weight: 600;
    margin-bottom: 4px;
  }
  .drawer-tag.bad { color: var(--crimson); }
  .drawer-tag.fix { color: var(--emerald); }

  /* Filter Pills & Subtabs */
  .pill-bar {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin: 18px 0;
  }
  .filter-pill {
    font-family: var(--sans);
    font-size: 0.81rem;
    font-weight: 600;
    padding: 6px 14px;
    border-radius: 999px;
    border: 1px solid var(--rule-strong);
    background: var(--surface);
    color: var(--ink-soft);
    cursor: pointer;
    transition: all 0.14s ease;
  }
  .filter-pill:hover { border-color: var(--ink); color: var(--ink); }
  .filter-pill.active {
    background: var(--coral);
    border-color: var(--coral);
    color: #fff;
  }

  /* Tables */
  .table-wrap { overflow-x: auto; margin-top: 10px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; font-variant-numeric: tabular-nums; }
  th, td { text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--rule); }
  th {
    font-family: var(--mono);
    font-size: 0.73rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--muted);
    font-weight: 600;
    background: var(--linen);
  }
  tr.row-proposed { background: rgba(200, 90, 50, 0.055); }
  .badge {
    display: inline-block;
    font-family: var(--mono);
    font-size: 0.74rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .badge-ok { background: var(--emerald-soft); color: var(--emerald); }
  .badge-bad { background: var(--crimson-soft); color: var(--crimson); }
  .badge-coral { background: var(--coral-soft); color: var(--coral-dark); }
  .badge-amber { background: var(--amber-soft); color: var(--amber); }

  /* Tradeoff Callout */
  .tradeoff-box {
    margin-top: 20px;
    padding: 18px 22px;
    background: var(--linen);
    border: 1px solid var(--rule-strong);
    border-left: 3.5px solid var(--amber);
    border-radius: 6px;
    font-size: 0.92rem;
  }

  /* Controls & Sliders (ROI + Sandbox) */
  label {
    display: block;
    font-family: var(--mono);
    font-size: 0.75rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--ink-soft);
    margin: 10px 0 6px;
  }
  input[type="text"], input[type="number"], select, textarea {
    width: 100%;
    padding: 9px 12px;
    border: 1px solid var(--rule-strong);
    border-radius: 6px;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 0.9rem;
  }
  input[type="range"] {
    width: 100%;
    accent-color: var(--coral);
    cursor: pointer;
  }
  .range-val {
    float: right;
    font-family: var(--mono);
    font-weight: 600;
    color: var(--coral-dark);
  }
  .btn-primary {
    margin-top: 12px;
    padding: 9px 16px;
    border: 0;
    border-radius: 6px;
    background: var(--ink);
    color: var(--bg);
    font-family: var(--sans);
    font-weight: 600;
    font-size: 0.86rem;
    cursor: pointer;
  }
  .btn-primary:hover { background: var(--coral); }
  .chip-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .chip-btn {
    padding: 4px 10px;
    font-size: 0.76rem;
    font-weight: 600;
    border-radius: 5px;
    border: 1px solid var(--rule-strong);
    background: var(--linen);
    color: var(--ink);
    cursor: pointer;
  }
  .chip-btn:hover { background: var(--ink); color: var(--bg); }

  /* Meter bars inside Ad Sandbox */
  .meter-wrap { margin: 10px 0 4px; }
  .meter-row { display: flex; justify-content: space-between; font-family: var(--mono); font-size: 0.74rem; color: var(--ink-soft); margin-bottom: 4px; }
  .meter-track { height: 7px; border-radius: 999px; background: var(--linen-2); overflow: hidden; }
  .meter-fill { height: 100%; background: var(--emerald); transition: width 0.18s ease, background 0.18s ease; }
  .meter-fill.over { background: var(--crimson); }

  .result-box {
    margin-top: 12px;
    padding: 12px 14px;
    border-radius: 6px;
    border: 1px solid var(--rule);
    background: var(--bg);
    font-size: 0.86rem;
  }

  /* Figure Gallery & Lightbox */
  .fig-grid {
    display: grid;
    grid-template-columns: repeat(auto-fill, minmax(280px, 1fr));
    gap: 16px;
    margin-top: 16px;
  }
  .fig-card {
    background: var(--surface);
    border: 1px solid var(--rule);
    border-radius: 8px;
    overflow: hidden;
    cursor: pointer;
    transition: transform 0.15s ease, border-color 0.15s ease;
  }
  .fig-card:hover { transform: translateY(-2px); border-color: var(--coral); }
  .fig-card img { width: 100%; height: 190px; object-fit: contain; background: #FFFFFF; padding: 8px; display: block; border-bottom: 1px solid var(--rule); }
  .fig-meta { padding: 10px 12px; }
  .fig-code { font-family: var(--mono); font-size: 0.71rem; color: var(--coral-dark); text-transform: uppercase; }
  .fig-caption { font-size: 0.84rem; font-weight: 600; color: var(--ink); margin-top: 2px; }

  .lightbox {
    display: none;
    position: fixed;
    inset: 0;
    z-index: 90;
    background: rgba(23, 22, 20, 0.86);
    padding: 24px;
    align-items: center;
    justify-content: center;
  }
  .lightbox.open { display: flex; }
  .lightbox-inner {
    background: var(--surface);
    max-width: 1040px;
    width: 100%;
    border-radius: 10px;
    overflow: hidden;
    border: 1px solid var(--rule-strong);
  }
  .lightbox-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 12px 18px;
    background: var(--linen);
    border-bottom: 1px solid var(--rule);
  }
  .lightbox-body { padding: 16px; text-align: center; background: #fff; }
  .lightbox-body img { max-height: 74vh; max-width: 100%; }

  footer {
    max-width: 1180px;
    margin: 0 auto;
    padding: 36px 28px 54px;
    border-top: 1px solid var(--rule);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    font-size: 0.83rem;
    color: var(--muted);
  }
</style>
</head>
<body>

<header class="masthead">
  <div class="masthead-inner">
    <div class="brand">
      <span class="brand-title">TalkHier AI Product Control</span>
      <span class="brand-badge">Case Study &amp; PRD v2.2</span>
    </div>
    <nav class="nav-links" aria-label="Section navigation">
      <a class="nav-pill active" href="#overview">Overview</a>
      <a class="nav-pill" href="#architecture">Pipeline</a>
      <a class="nav-pill" href="#benchmarks">Benchmarks</a>
      <a class="nav-pill" href="#economics">ROI Simulator</a>
      <a class="nav-pill" href="#reliability">Calibration &amp; RL</a>
      <a class="nav-pill" href="#sandbox">Guardrail Lab</a>
      <a class="nav-pill" href="#prd">PRD &amp; Figures</a>
    </nav>
    <div class="ext-links">
      <a class="ext-btn" href="https://github.com/MohithChandra07/Talkhier_BTP/blob/main/docs/PRODUCT_CASE_STUDY_AND_PRD.md" target="_blank" rel="noopener">Full PRD (.md)</a>
      <a class="ext-btn" href="https://github.com/MohithChandra07/Talkhier_BTP" target="_blank" rel="noopener">GitHub Repo</a>
    </div>
  </div>
</header>

<main class="container">

  <!-- 01. EXECUTIVE EDITORIAL HERO -->
  <section id="overview" class="chapter">
    <div class="eyebrow">AI Product Case Study &middot; IIM Bodh Gaya DBM Portfolio</div>
    <h1>Eliminating <em>174 silent regressions</em> while cutting multi-agent spend by 21.6%.</h1>
    <p class="lead">
      Multi-agent &ldquo;critique and revise&rdquo; pipelines frequently degrade accurate drafts when correlated peers talk each other out of valid answers. Across <b>4,269 unseen queries</b> spanning 9 benchmark splits on <code>Qwen/Qwen2.5-7B-Instruct</code>, our calibrated control plane eliminated every harmful flip while beating TalkHier by <b>+3.72 pp</b> (<code>p &lt; 1e-6</code>).
    </p>
    <div class="meta-strip">
      <span><strong>Author:</strong> Mohith Chandra</span>
      <span><strong>Matched Eval:</strong> 4,269 Queries / 7 Systems</span>
      <span><strong>Split Protocol:</strong> Strict Disjoint Validation (N=267)</span>
      <span><strong>Engineering Gate:</strong> Order-Invariant &amp; 91/91 Pytest Verified</span>
    </div>
    <div class="kpi-ribbon" id="kpiRibbon"></div>
  </section>

  <!-- 02. INTERACTIVE 5-STAGE FAILURE-TO-FIX ARCHITECTURE -->
  <section id="architecture" class="chapter">
    <div class="eyebrow">System Design &amp; Failure Audit</div>
    <h2 class="chapter-title">Why multi-agent debates regress&mdash;and the 5-stage control architecture that stops it.</h2>
    <p class="panel-sub">Click any stage below to inspect the empirical production failure mode found in baseline frameworks and the PM/architectural mechanism shipped in v2.</p>

    <div class="pipeline-wrap">
      <div class="stage-nodes" id="stageNodes"></div>
      <div class="stage-drawer" id="stageDrawer"></div>
    </div>
  </section>

  <!-- 03. COMPETITIVE BENCHMARK MATRIX & CHARTS -->
  <section id="benchmarks" class="chapter">
    <div class="eyebrow">Controlled Experimentation (N = 4,269)</div>
    <h2 class="chapter-title">Pareto Efficiency &amp; Paired Statistical Significance</h2>
    <p class="panel-sub">Matched open-weight evaluation on 8&times; H100 GPUs. Paired McNemar significance and 10,000-resample bootstrap CIs computed cleanly over identical items.</p>

    <div class="pill-bar" id="domainFilterBar">
      <button class="filter-pill active" onclick="setDomainFilter('all', this)">All 9 Full Splits</button>
      <button class="filter-pill" onclick="setDomainFilter('reasoning', this)">Formal Logic, Science &amp; Math</button>
      <button class="filter-pill" onclick="setDomainFilter('product', this)">Ad-Tech Compliance &amp; QA</button>
    </div>

    <div class="grid-2">
      <div class="panel">
        <h3 class="panel-title">Accuracy vs. Token Cost Frontier</h3>
        <p class="panel-sub">Top-left dominates: higher micro accuracy at lower token burn.</p>
        <canvas id="paretoChart" height="230"></canvas>
      </div>
      <div class="panel">
        <h3 class="panel-title">Split-Level Competitive Comparison</h3>
        <p class="panel-sub">Proposed vs. TalkHier Repro., AgentVerse &amp; Single-Pass CoT.</p>
        <canvas id="domainChart" height="230"></canvas>
      </div>
    </div>

    <div class="panel" style="margin-top:20px;">
      <h3 class="panel-title">7-Method Matched Efficiency &amp; Regression Audit</h3>
      <p class="panel-sub">Sorted by macro accuracy across all 9 splits. All baseline multi-agent frameworks suffered 155&ndash;261 harmful C&rarr;W flips; Proposed suffered zero.</p>
      <div class="table-wrap"><table id="effTable"></table></div>

      <div class="tradeoff-box">
        <b>Honest Product Trade-Off (Proposed vs. ReAct on Ad-Tech CAMERA):</b> On Japanese ad formatting (<code>N=861</code>), interactive tool-calling (<code>ReAct</code>) reached <code>80.60%</code> vs. Proposed <code>67.32%</code> because iterative feedback let the writer trim text length directly. However, <code>ReAct</code> timed out on <code>11</code> long prompts exceeding 4,096 tokens, caused <code>155</code> harmful regressions (<code>3.64%</code>), and trailed Proposed across 6 of 8 remaining tasks. <b>Product decision:</b> merge ReAct&rsquo;s iterative character trimmer into Proposed&rsquo;s <code>VERIFY_MORE</code> stage as <b>P0 for v3</b>.
      </div>
    </div>
  </section>

  <!-- 04. INTERACTIVE PRODUCT UNIT ECONOMICS SIMULATOR -->
  <section id="economics" class="chapter">
    <div class="eyebrow">Commercial &amp; SLA Impact Model</div>
    <h2 class="chapter-title">Interactive Unit Economics &amp; Regression SLA Calculator</h2>
    <p class="panel-sub">Model monthly LLM token COGS, inference compute hours freed, and harmful customer answers avoided using exact per-query telemetry from <code>efficiency_summary.csv</code>.</p>

    <div class="grid-2" style="align-items: start;">
      <div class="panel linen">
        <label for="volumeRange">Monthly Production Queries <span class="range-val" id="volumeLabel">1,000,000 / mo</span></label>
        <input id="volumeRange" type="range" min="100000" max="20000000" step="100000" value="1000000" oninput="syncRoiInputs('range')" />
        <input id="monthlyQueries" type="number" value="1000000" min="1000" step="50000" oninput="syncRoiInputs('num')" style="margin-top:8px;" />

        <label for="priceRange">Blended Inference Rate <span class="range-val" id="priceLabel">$0.80 / 1M tok</span></label>
        <input id="priceRange" type="range" min="0.10" max="5.00" step="0.05" value="0.80" oninput="syncRoiInputs('range')" />
        <input id="tokenPrice" type="number" value="0.80" min="0.01" step="0.05" oninput="syncRoiInputs('num')" style="margin-top:8px;" />

        <label for="baselineSelect">Incumbent Baseline Replaced</label>
        <select id="baselineSelect" onchange="recalcROI()">
          <option value="talkhier">TalkHier (Original Reproduced)</option>
          <option value="agentverse">AgentVerse (Multi-Agent Roleplay)</option>
          <option value="majority">Self-Consistency (5&times; Majority Vote)</option>
          <option value="react">ReAct + Tool Calls</option>
          <option value="self_refine">Self-Refine</option>
          <option value="single">Zero-Shot CoT (Single Pass)</option>
        </select>
      </div>

      <div class="kpi-ribbon" id="roiOutput" style="margin-top:0; grid-template-columns: repeat(2, minmax(0, 1fr));"></div>
    </div>
  </section>

  <!-- 05. CALIBRATION, RL & STRESS TESTS -->
  <section id="reliability" class="chapter">
    <div class="eyebrow">Generalizable Safety &amp; Statistical Guarantees</div>
    <h2 class="chapter-title">Confidence Calibration, LinUCB Routing &amp; Adversarial Resilience</h2>
    <p class="panel-sub">Select an evidence view below to inspect disjoint Platt calibration, frozen <code>LinUCB</code> escalation behavior, permutation invariance, and component ablations.</p>

    <div class="pill-bar">
      <button class="filter-pill active" onclick="switchEvidenceTab('cal', this)">Calibration &amp; Risk-Coverage</button>
      <button class="filter-pill" onclick="switchEvidenceTab('sota25', this)">2025&ndash;2026 SOTA (13 Methods)</button>
      <button class="filter-pill" onclick="switchEvidenceTab('llama', this)">Cross-Backbone (Llama-3.1-8B)</button>
      <button class="filter-pill" onclick="switchEvidenceTab('rl', this)">LinUCB Policy &amp; 5-Fold CV</button>
      <button class="filter-pill" onclick="switchEvidenceTab('robust', this)">Live vs. Synthetic Robustness</button>
      <button class="filter-pill" onclick="switchEvidenceTab('ablation', this)">Component Ablations</button>
      <button class="filter-pill" onclick="switchEvidenceTab('hw', this)">Hardware &amp; Ex-CAMERA Audit</button>
    </div>

    <div class="panel" id="evidencePanel"></div>
  </section>

  <!-- 06. INTERACTIVE GUARDRAIL SANDBOX -->
  <section id="sandbox" class="chapter">
    <div class="eyebrow">Live Zero-Token Guardrail Workbench</div>
    <h2 class="chapter-title">Test the Deterministic Verification Layer</h2>
    <p class="panel-sub">Deterministic guardrails block hallucinated revisions before invoking costly LLM re-writes. Test ad-copy constraints, equation evaluation, and SAT deductive proof checking live.</p>

    <div class="grid-2">
      <div class="panel">
        <h3 class="panel-title">Ad-Copy Policy Guardrail (English &amp; CAMERA Japanese)</h3>
        <p class="panel-sub">Checks East-Asian double-width (weight=2) + ASCII (weight=1) character budgets and required keyword grounding.</p>
        <div class="chip-row">
          <button type="button" class="chip-btn" onclick="setAdPreset('en')">Preset: English SaaS Ad</button>
          <button type="button" class="chip-btn" onclick="setAdPreset('jp')">Preset: CAMERA Japanese</button>
          <button type="button" class="chip-btn" onclick="setAdPreset('fail')">Preset: Over-Limit Violation</button>
        </div>
        <label for="adHeadline">Headline (Max 30 weighted chars)</label>
        <input id="adHeadline" type="text" value="Flash Sale: AI Cloud GPUs" oninput="runAdVerify()" />
        <label for="adDesc">Description (Max 90 weighted chars)</label>
        <textarea id="adDesc" rows="2" oninput="runAdVerify()">Spin up dedicated A100 instances in seconds with zero setup fee and reliable uptime.</textarea>
        <label for="adKeyword">Required Grounding Keyword</label>
        <input id="adKeyword" type="text" value="A100" oninput="runAdVerify()" />

        <div class="meter-wrap">
          <div class="meter-row"><span>Headline Character Budget</span><span id="hCountLabel">0 / 30</span></div>
          <div class="meter-track"><div class="meter-fill" id="hMeter"></div></div>
        </div>
        <div class="meter-wrap">
          <div class="meter-row"><span>Description Character Budget</span><span id="dCountLabel">0 / 90</span></div>
          <div class="meter-track"><div class="meter-fill" id="dMeter"></div></div>
        </div>

        <button type="button" class="btn-primary" onclick="runAdVerify()">Run Compliance Check</button>
        <div class="result-box" id="adResult"></div>
      </div>

      <div class="panel">
        <h3 class="panel-title">Quantitative &amp; Formal Logic Verifiers</h3>
        <p class="panel-sub">Catches arithmetic slips and invalid syllogisms via exact expression parsing &amp; countermodel search.</p>

        <div class="chip-row">
          <button type="button" class="chip-btn" onclick="setMathPreset('(16 - 3 - 4) * 2 = 18')">Valid GSM8K Eq</button>
          <button type="button" class="chip-btn" onclick="setMathPreset('45 * 1.18 - 12 = 40.0')">Caught Calc Bug</button>
        </div>
        <label for="mathExpr">Arithmetic / Equation Check</label>
        <input id="mathExpr" type="text" value="(16 - 3 - 4) * 2 = 18" />
        <button type="button" class="btn-primary" onclick="runMathVerify()">Verify Math</button>
        <div class="result-box" id="mathResult"></div>

        <hr style="border:0; border-top:1px solid var(--rule); margin:18px 0;" />

        <div class="chip-row">
          <button type="button" class="chip-btn" onclick="setLogicPreset('P -> Q\n~Q', '~P')">Modus Tollens (Valid)</button>
          <button type="button" class="chip-btn" onclick="setLogicPreset('P -> Q\nQ', 'P')">Affirming Consequent (Invalid)</button>
        </div>
        <label for="logicPremises">Propositional Premises (<code>-&gt;</code>, <code>&lt;-&gt;</code>, <code>&amp;</code>, <code>|</code>, <code>~</code>)</label>
        <textarea id="logicPremises" rows="2">P -> Q
~Q</textarea>
        <label for="logicConclusion">Candidate Conclusion</label>
        <input id="logicConclusion" type="text" value="~P" />
        <button type="button" class="btn-primary" onclick="runLogicVerify()">Verify Deductive Entailment</button>
        <div class="result-box" id="logicResult"></div>
      </div>
    </div>
  </section>

  <!-- 07. CONDENSED PRD, ROADMAP & FIGURE ARCHIVE -->
  <section id="prd" class="chapter">
    <div class="eyebrow">Product Specification &amp; Visual Appendix</div>
    <h2 class="chapter-title">Condensed PRD, RICE v3 Roadmap &amp; 18 Research Figures</h2>
    <p class="panel-sub">Prioritized next-release initiatives derived directly from empirical error analysis, followed by the full clickable publication figure archive.</p>

    <div class="grid-2">
      <div class="panel">
        <h3 class="panel-title">Condensed Product Spec</h3>
        <div class="table-wrap">
          <table>
            <tbody>
              <tr><td><b>Feature</b></td><td>Adaptive Consensus &amp; Deterministic Guardrail Control Plane</td></tr>
              <tr><td><b>Release Gate</b></td><td>0.00% C&rarr;W flips, &ge; 20% token cut vs. TalkHier, Platt ECE &le; 0.02, 91/91 unit tests green.</td></tr>
              <tr><td><b>Fast-Path SLA</b></td><td><code>disagreement &lt; 0.18</code> &amp; calibrated score <code>&ge; 7.0</code> exits immediately on Stage 1.</td></tr>
              <tr><td><b>Leakage Rule</b></td><td>Calibrators, shrinkage &Sigma;, and LinUCB frozen offline on strictly disjoint <code>N=267</code> validation split.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="panel">
        <h3 class="panel-title">Prioritized v3 Product Roadmap (RICE)</h3>
        <div class="table-wrap">
          <table>
            <thead><tr><th>Prio</th><th>Initiative</th><th>Impact</th><th>Mechanism</th></tr></thead>
            <tbody>
              <tr><td><span class="badge badge-coral">P0</span></td><td><b>Iterative Trimmer in VERIFY_MORE</b></td><td>+10&ndash;13 pp Ad-Copy</td><td>Length-feedback loop bounded to 3 tries inside existing 0-regression gate.</td></tr>
              <tr><td><span class="badge badge-ok">P1</span></td><td><b>Pre-Inference Prompt Compressor</b></td><td>100% completion</td><td>Compress &gt;3,200-token ad briefs to avoid 11 context-limit drops seen in ReAct.</td></tr>
              <tr><td><span class="badge badge-amber">P2</span></td><td><b>Platt-Gated Human Escalation</b></td><td>98.1% Top-20% Acc</td><td>Route lowest-confidence 10&ndash;15% predictions via webhook to human QA.</td></tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div style="margin-top:34px;">
      <h3 class="panel-title">Full Visual Appendix (18 Measured Charts &mdash; Click Any Figure to Enlarge)</h3>
      <div class="pill-bar" id="figCatBar">
        <button class="filter-pill active" onclick="filterFigures('all', this)">All Figures (18)</button>
        <button class="filter-pill" onclick="filterFigures('perf', this)">Accuracy, Pareto &amp; Revisions</button>
        <button class="filter-pill" onclick="filterFigures('cal', this)">Calibration &amp; Error Correlation</button>
        <button class="filter-pill" onclick="filterFigures('robust', this)">Robustness &amp; Bias</button>
        <button class="filter-pill" onclick="filterFigures('rl', this)">RL Policy &amp; Ablations</button>
      </div>
      <div class="fig-grid" id="figGrid"></div>
    </div>
  </section>

</main>

<footer>
  <span><b>TalkHier AI Product Control</b> &middot; IIM Bodh Gaya DBM Portfolio &middot; Mohith Chandra</span>
  <span>All quantitative metrics sourced strictly from measured CSVs across 4,269 unseen test queries.</span>
</footer>

<div class="lightbox" id="lightbox" onclick="if (event.target === this) closeLightbox();">
  <div class="lightbox-inner">
    <div class="lightbox-top">
      <strong id="lbTitle" style="font-size:0.92rem;"></strong>
      <div style="display:flex; gap:8px;">
        <button class="chip-btn" onclick="stepLightbox(-1)">Prev</button>
        <button class="chip-btn" onclick="stepLightbox(1)">Next</button>
        <button class="chip-btn" onclick="closeLightbox()">Close (Esc)</button>
      </div>
    </div>
    <div class="lightbox-body">
      <img id="lbImg" src="" alt="" />
    </div>
  </div>
</div>

<script>
__TRANSPORT_JS__

const PIPELINE_STAGES = [
  {
    n: 'Stage 01',
    title: 'Multi-Agent Drafts & Critiques',
    stat: 'Neff = 1.08–1.43',
    problem: 'Paying for 4–5 peer critics looks diverse, but pairwise error correlation rho-bar in [0.60, 0.90] collapses 5 judges into barely 1.08–1.43 independent votes while burning ~4,740 tokens/query.',
    solution: 'Retain compact 120-token structured JSON critiques and apply Ledoit-Wolf covariance shrinkage matrices to discount redundant peer echoes cleanly.',
  },
  {
    n: 'Stage 02',
    title: 'Disjoint Platt Calibration',
    stat: 'ECE 0.0454 -> 0.0157',
    problem: 'Raw 0–10 LLM confidence scores cannot drive production SLAs (raw Moral Scenarios ECE = 0.3046), and non-parametric Isotonic regression overfits finite samples (ECE = 0.1177).',
    solution: 'Fit parametric Platt scaling strictly on N=267 out-of-fold validation items and freeze weights offline, cutting Stage-1 calibration error by 65.4% with zero leakage.',
  },
  {
    n: 'Stage 03',
    title: 'Order-Invariant Set Voting',
    stat: '0.00% Perm Flips',
    problem: 'Serializing critiques as prose induces 6.67% answer flips under agent shuffling and 30%–65% framing sway under position and verbosity attacks.',
    solution: 'Sort canonical structured evidence tuples deterministically prior to redundancy-weighted aggregation, achieving 0/3,600 permutation flips and 0.0% framing sway.',
  },
  {
    n: 'Stage 04',
    title: 'Frozen LinUCB SLA Triage',
    stat: '94% Fast-Path Low Unc',
    problem: 'Fixed heuristic thresholds (A7) and naive round-robin/random escalation (A8) caused 4–8 harmful regressions on logic and physics; neural DQN (A9) dropped WikiQA -2.88 pp.',
    solution: 'Contextual LinUCB bandit (alpha=0.0 at test) routes routine unanimous items directly to ACCEPT in 1 round while flagging genuine conflicts conservatively.',
  },
  {
    n: 'Stage 05',
    title: 'Asymmetric Verification Gate',
    stat: '0 / 4,269 Harm',
    problem: 'Unchecked Revisor stages frequently trust hallucinated peer objections over accurate initial drafts (TalkHier: 174 C->W regressions; AgentVerse: 261).',
    solution: 'Deterministic failures (CAMERA CCV / SymPy / SAT) trigger targeted Revisor repair (+111 CAMERA fixes, 0 breaks); noisy LLM critiques never overwrite Consensus without strong calibrated margin.',
  },
];

const FIGURE_CATALOG = {
  fig01_mmlu_domain_accuracy.png: { cat: 'perf', title: 'MMLU 5-Domain Accuracy Breakdown' },
  fig02_paired_accuracy_forest.png: { cat: 'perf', title: 'Paired Accuracy Forest Plot & 95% Bootstrap CIs' },
  fig03_wikiqa_metric_panels.png: { cat: 'perf', title: 'WikiQA Multi-Metric Breakdown' },
  fig04_accuracy_token_pareto.png: { cat: 'perf', title: 'Pooled Accuracy vs. Token Spend Pareto Frontier' },
  fig05_revision_transition.png: { cat: 'perf', title: 'Correct-to-Wrong & Wrong-to-Correct Transition Rates' },
  fig06_revision_harm_help.png: { cat: 'perf', title: 'Helpful Repairs vs. Harmful Regressions Across 7 Methods' },
  fig07_calibration_reliability.png: { cat: 'cal', title: 'Platt Scaling vs. Isotonic Reliability Curves' },
  fig08_calibration_by_domain.png: { cat: 'cal', title: 'Expected Calibration Error (ECE) Across Domains' },
  fig09_risk_coverage.png: { cat: 'cal', title: 'Selective Accuracy vs. Risk Coverage Curve' },
  fig10_error_correlation_heatmap.png: { cat: 'cal', title: 'Inter-Agent Error Correlation Matrix' },
  fig11_effective_vote_count.png: { cat: 'cal', title: 'Nominal Judges vs. Effective Independent Votes (Neff)' },
  fig12_correlated_fault_robustness.png: { cat: 'robust', title: 'Accuracy Under 0%–80% Correlated Peer Faults' },
  fig13_correct_minority_recovery.png: { cat: 'robust', title: 'Correct Minority Recovery (179/179)' },
  fig14_permutation_flip_rate.png: { cat: 'robust', title: 'Permutation Order Flip Stress Test (0/3,600)' },
  fig15_position_verbosity_bias.png: { cat: 'robust', title: 'Position & Verbosity Sway Susceptibility' },
  fig16_policy_learning_curve.png: { cat: 'rl', title: 'LinUCB Offline Validation Reward Convergence' },
  fig17_policy_action_by_uncertainty.png: { cat: 'rl', title: 'Test-Time Routing Decisions by Uncertainty Quantile' },
  fig18_component_ablation.png: { cat: 'rl', title: 'A0–A9 Multi-Domain Component Ablation Grid' },
};

let paretoChartInst = null;
let domainChartInst = null;
let currentDomainFilter = 'all';
let currentFigList = [];
let lightboxIdx = 0;

async function initApp() {
  await loadInitialData();
  renderKPIs();
  renderStage(0);
  renderEffTable();
  renderCharts();
  syncRoiInputs('init');
  switchEvidenceTab('cal', document.querySelector('#reliability .filter-pill'));
  runAdVerify();
  runMathVerify();
  runLogicVerify();
  filterFigures('all', document.querySelector('#figCatBar .filter-pill'));
  setupScrollSpy();
}

function setupScrollSpy() {
  const pills = Array.from(document.querySelectorAll('.nav-pill'));
  const obs = new IntersectionObserver((entries) => {
    entries.forEach(e => {
      if (e.isIntersecting) {
        pills.forEach(p => p.classList.toggle('active', p.getAttribute('href') === '#' + e.target.id));
      }
    });
  }, { rootMargin: '-35% 0px -55% 0px' });
  document.querySelectorAll('section.chapter').forEach(s => obs.observe(s));
  document.addEventListener('keydown', e => {
    if (!document.getElementById('lightbox').classList.contains('open')) return;
    if (e.key === 'Escape') closeLightbox();
    if (e.key === 'ArrowRight') stepLightbox(1);
    if (e.key === 'ArrowLeft') stepLightbox(-1);
  });
}

function renderKPIs() {
  const prop = DATA.efficiency.find(r => r.method === 'proposed') || {};
  const th = DATA.efficiency.find(r => r.method === 'talkhier') || {};
  const camP = DATA.camera.find(r => r.method === 'proposed') || {};
  const camT = DATA.camera.find(r => r.method === 'talkhier') || {};
  const delta = (parseFloat(prop.micro_accuracy || 0) - parseFloat(th.micro_accuracy || 0)).toFixed(2);
  const cards = [
    { cls: 'accent', lbl: 'Pooled Micro Accuracy', val: `${prop.micro_accuracy || '--'}%`, sub: `+${delta} pp vs TalkHier (p < 1e-6)` },
    { cls: 'good', lbl: 'Harmful Regressions', val: `${prop.harmful_revisions || '0'} / ${prop.total_items || '4269'}`, sub: `Eliminated from ${th.harmful_revisions || '174'} in TalkHier` },
    { cls: '', lbl: 'Inference COGS Burn', val: `${Math.round(parseFloat(prop.mean_tokens_per_item || 0)).toLocaleString()} tok`, sub: `-21.6% vs ${Math.round(parseFloat(th.mean_tokens_per_item || 0)).toLocaleString()} tok/item` },
    { cls: '', lbl: 'CAMERA Ad Compliance', val: `${camP.pass_rate_pct || '--'}%`, sub: `Up from ${camT.pass_rate_pct || '--'}% (+12.50 pp)` },
    { cls: 'good', lbl: 'Platt Calibration ECE', val: '0.0157', sub: '-65.4% error vs raw (0.0454)' },
  ];
  document.getElementById('kpiRibbon').innerHTML = cards.map(c =>
    `<div class="kpi-cell ${c.cls}"><div class="kpi-label">${c.lbl}</div><div class="kpi-num">${c.val}</div><div class="kpi-delta">${c.sub}</div></div>`
  ).join('');
}

function renderStage(idx) {
  document.getElementById('stageNodes').innerHTML = PIPELINE_STAGES.map((s, i) => `
    <button type="button" class="stage-btn ${i === idx ? 'active' : ''}" onclick="renderStage(${i})">
      <div class="stage-num">${s.n}</div>
      <div class="stage-name">${s.title}</div>
      <div class="stage-stat">${s.stat}</div>
    </button>
  `).join('');
  const cur = PIPELINE_STAGES[idx];
  document.getElementById('stageDrawer').innerHTML = `
    <div>
      <div class="drawer-tag bad">Baseline Failure Audit (${cur.n})</div>
      <div style="font-size:0.9rem;">${cur.problem}</div>
    </div>
    <div>
      <div class="drawer-tag fix">Shipped Control Mechanism</div>
      <div style="font-size:0.9rem;">${cur.solution}</div>
    </div>
  `;
}

function setDomainFilter(kind, btn) {
  currentDomainFilter = kind;
  document.querySelectorAll('#domainFilterBar .filter-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  renderCharts();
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
        pointHoverRadius: 11,
        backgroundColor: p.label === 'proposed' ? '#C85A32' : (p.label === 'talkhier' ? '#B45309' : '#7C7469'),
      })),
    },
    options: {
      plugins: { legend: { position: 'bottom', labels: { color: '#4B463F', font: { family: 'Plus Jakarta Sans', size: 11 } } } },
      scales: {
        x: { title: { display: true, text: 'Mean Tokens / Query', color: '#4B463F' }, ticks: { color: '#57524C' }, grid: { color: '#EFEAE0' } },
        y: { title: { display: true, text: 'Pooled Micro Accuracy (%)', color: '#4B463F' }, ticks: { color: '#57524C' }, grid: { color: '#EFEAE0' } },
      },
    },
  });

  const filterSets = {
    all: ['formal_logic','college_physics','machine_learning','us_foreign_policy','moral_scenarios','wikiqa','camera','gsm8k','math'],
    reasoning: ['formal_logic','college_physics','machine_learning','us_foreign_policy','moral_scenarios','gsm8k','math'],
    product: ['camera','wikiqa'],
  };
  const domOrder = filterSets[currentDomainFilter] || filterSets.all;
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
        { label: 'Proposed', data: domOrder.map(d => getAcc(d, 'proposed')), backgroundColor: '#C85A32' },
        { label: 'TalkHier Repro.', data: domOrder.map(d => getAcc(d, 'talkhier')), backgroundColor: '#B45309' },
        { label: 'AgentVerse', data: domOrder.map(d => getAcc(d, 'agentverse')), backgroundColor: '#1B6B46' },
        { label: 'Single CoT', data: domOrder.map(d => getAcc(d, 'single')), backgroundColor: '#A8A095' },
      ],
    },
    options: {
      plugins: { legend: { position: 'bottom', labels: { color: '#4B463F', font: { family: 'Plus Jakarta Sans', size: 11 } } } },
      scales: {
        x: { ticks: { color: '#57524C' }, grid: { display: false } },
        y: { max: 100, ticks: { color: '#57524C' }, grid: { color: '#EFEAE0' } },
      },
    },
  });
}

function renderEffTable() {
  const pooled = {};
  (DATA.pooled_stats || []).forEach(r => { pooled[r.comparison_tag.replace('_A0', '')] = r; });
  const rows = [...DATA.efficiency].sort((a, b) => parseFloat(b.macro_accuracy) - parseFloat(a.macro_accuracy));
  let html = `<thead><tr><th>Method</th><th>Items</th><th>Micro Acc</th><th>Macro Acc</th><th>Helpful (W&rarr;C)</th><th>Harmful (C&rarr;W)</th><th>Tok/Query</th><th>Latency</th><th>Paired Delta (Proposed &minus; Row)</th></tr></thead><tbody>`;
  for (const r of rows) {
    const p = pooled[r.method];
    const pTxt = r.method === 'proposed'
      ? '<span class="badge badge-coral">Reference System</span>'
      : (p ? `${parseFloat(p.delta_pp) >= 0 ? '+' : ''}${p.delta_pp} pp [${p.ci95_low}, ${p.ci95_high}] (p=${p.mcnemar_p_value})` : '--');
    const hBadge = parseInt(r.harmful_revisions, 10) === 0
      ? '<span class="badge badge-ok">0 (0.00%)</span>'
      : `<span class="badge badge-bad">${r.harmful_revisions} (${r.harmful_rate_pct}%)</span>`;
    html += `<tr class="${r.method === 'proposed' ? 'row-proposed' : ''}"><td><strong>${r.method}</strong></td><td>${r.total_items}</td><td><b>${r.micro_accuracy}%</b></td><td>${r.macro_accuracy}%</td><td>${r.helpful_revisions}</td><td>${hBadge}</td><td>${r.mean_tokens_per_item}</td><td>${r.mean_latency_s}s</td><td>${pTxt}</td></tr>`;
  }
  document.getElementById('effTable').innerHTML = html + '</tbody>';
}

function syncRoiInputs(src) {
  const vRange = document.getElementById('volumeRange'), vNum = document.getElementById('monthlyQueries');
  const pRange = document.getElementById('priceRange'), pNum = document.getElementById('tokenPrice');
  if (src === 'range') { vNum.value = vRange.value; pNum.value = pRange.value; }
  else if (src === 'num') {
    vRange.value = Math.min(20000000, Math.max(100000, parseInt(vNum.value || '1000000', 10)));
    pRange.value = Math.min(5.0, Math.max(0.10, parseFloat(pNum.value || '0.80')));
  }
  const q = Math.max(1000, parseInt(vNum.value || '1000000', 10));
  const p = Math.max(0.01, parseFloat(pNum.value || '0.80'));
  document.getElementById('volumeLabel').textContent = `${q.toLocaleString()} / mo`;
  document.getElementById('priceLabel').textContent = `$${p.toFixed(2)} / 1M tok`;
  recalcROI();
}

async function recalcROI() {
  const q = Math.max(1000, parseInt(document.getElementById('monthlyQueries').value || '1000000', 10));
  const p = Math.max(0.01, parseFloat(document.getElementById('tokenPrice').value || '0.80'));
  const baseMeth = document.getElementById('baselineSelect').value;
  const r = await computeROIMode(q, p, baseMeth);
  if (!r) return;
  const cards = [
    { cls: r.accuracy_delta_pp >= 0 ? 'good' : '', lbl: 'Quality Uplift', val: `${r.accuracy_delta_pp >= 0 ? '+' : ''}${r.accuracy_delta_pp.toFixed(2)} pp`, sub: `${r.proposed_accuracy_pct}% vs ${r.baseline_accuracy_pct}%` },
    { cls: 'accent', lbl: 'Monthly Token Savings', val: `${r.monthly_savings_usd >= 0 ? '+' : ''}$${Number(r.monthly_savings_usd).toLocaleString(undefined,{maximumFractionDigits:2})}`, sub: `${r.token_reduction_pct}% token delta` },
    { cls: 'good', lbl: 'Broken Replies Prevented', val: `${Math.round(r.regressions_prevented).toLocaleString()}`, sub: `${r.proposed_harmful_regressions} vs ${r.baseline_harmful_regressions}/mo` },
    { cls: '', lbl: 'Compute Time Saved / Mo', val: `${Number(r.latency_saved_hours_per_month).toLocaleString(undefined,{maximumFractionDigits:1})} hrs`, sub: 'Across selected query volume' },
  ];
  document.getElementById('roiOutput').innerHTML = cards.map(c =>
    `<div class="kpi-cell ${c.cls}"><div class="kpi-label">${c.lbl}</div><div class="kpi-num" style="font-size:1.65rem;">${c.val}</div><div class="kpi-delta">${c.sub}</div></div>`
  ).join('');
}

function switchEvidenceTab(kind, btn) {
  document.querySelectorAll('#reliability .filter-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const box = document.getElementById('evidencePanel');

  if (kind === 'cal') {
    box.innerHTML = `<h3 class="panel-title">Out-of-Fold Platt Calibration &amp; Selective Risk-Coverage</h3>
      <p class="panel-sub">Stage-1 Platt ECE = <b>0.0157</b> vs. uncalibrated 0.0454 (-65.4%), avoiding Isotonic overfitting (0.1177) on finite validation data (N=267).</p>
      <div class="table-wrap"><table><thead><tr><th>Coverage SLA</th><th>Platt Selective Accuracy</th><th>Raw Score Accuracy</th></tr></thead><tbody>` +
      (DATA.risk_coverage || []).map(r => `<tr><td>${r.coverage_pct}%</td><td><b>${r.cal_accuracy_pct}%</b></td><td>${r.raw_accuracy_pct}%</td></tr>`).join('') + '</tbody></table></div>';
  } else if (kind === 'sota25') {
    box.innerHTML = `<h3 class="panel-title">2024&ndash;2026 Adaptive &amp; Communication-Pruned SOTA (N = 940 Matched Queries)</h3>
      <p class="panel-sub">Matched Qwen/Qwen2.5-7B-Instruct comparison across all 9 splits comparing Proposed against AgentPrune, GPTSwarm, AgentDropout, MasRouter, Optima &amp; ConfRouter/UA-MAS.</p>
      <div class="table-wrap"><table><thead><tr><th>Method</th><th>N</th><th>Micro Acc</th><th>Macro Acc</th><th>Helpful</th><th>Harmful</th><th>Tok/Query</th><th>Delta vs Proposed</th><th>Holm p</th></tr></thead><tbody>` +
      (DATA.sota_2025 || []).map(r => `<tr class="${r.method === 'proposed' ? 'row-proposed' : ''}"><td><strong>${r.method}</strong></td><td>${r.n_items}</td><td><b>${r.micro_accuracy}%</b></td><td>${r.macro_accuracy}%</td><td>${r.helpful_revisions}</td><td>${parseInt(r.harmful_revisions,10) === 0 ? '<span class="badge badge-ok">0</span>' : '<span class="badge badge-bad">'+r.harmful_revisions+'</span>'}</td><td>${r.mean_tokens_per_item}</td><td>${r.delta_vs_proposed_pp} pp</td><td>${r.p_holm}</td></tr>`).join('') + '</tbody></table></div>';
  } else if (kind === 'llama') {
    const lrows = [...(DATA.llama31_efficiency || [])].sort((a, b) => parseFloat(b.macro_accuracy) - parseFloat(a.macro_accuracy));
    box.innerHTML = `<h3 class="panel-title">Cross-Backbone Validation: Meta-Llama-3.1-8B-Instruct-AWQ (Disjoint Calibration)</h3>
      <p class="panel-sub">Independent Stage-1 Platt &amp; LinUCB fit evaluated across Reasoning, QA, Ad-Tech &amp; Math benchmarks.</p>
      <div class="table-wrap"><table><thead><tr><th>Method</th><th>Splits</th><th>Items</th><th>Micro Acc</th><th>Macro Acc</th><th>Helpful</th><th>Harmful</th><th>Tok/Query</th></tr></thead><tbody>` +
      (lrows.length ? lrows.map(r => `<tr class="${r.method === 'proposed' ? 'row-proposed' : ''}"><td><strong>${r.method}</strong></td><td>${r.n_datasets}</td><td>${r.total_items}</td><td><b>${r.micro_accuracy}%</b></td><td>${r.macro_accuracy}%</td><td>${r.helpful_revisions}</td><td>${parseInt(r.harmful_revisions,10) === 0 ? '<span class="badge badge-ok">0</span>' : '<span class="badge badge-bad">'+r.harmful_revisions+'</span>'}</td><td>${r.mean_tokens_per_item}</td></tr>`).join('') : '<tr><td colspan="8">No Llama-3.1 rows loaded yet.</td></tr>') + '</tbody></table></div>';
  } else if (kind === 'rl') {
    const cvRows = (DATA.linucb_cv || []).map(r => `<tr class="${r.policy.includes('LinUCB') ? 'row-proposed' : ''}"><td><b>${r.policy}</b></td><td>${r.train_reward_mean}</td><td><b>${r.heldout_reward_mean}</b> (&plusmn;${r.heldout_reward_std})</td><td>${r.heldout_accuracy_pct}%</td><td>${r.heldout_harm_pct}%</td><td>${r.heldout_mean_tokens}</td><td>${r.pct_ACCEPT}/${r.pct_REVISE}/${r.pct_VERIFY_MORE}/${r.pct_SUPPRESS}</td></tr>`).join('');
    box.innerHTML = `<h3 class="panel-title">Frozen LinUCB Policy Routing &amp; 5-Fold Held-Out CV</h3>
      <p class="panel-sub">Deterministic inference policy (<code>alpha = 0.0</code>) accepts unambiguous Consensus cheaply and routes uncertain items selectively.</p>
      <div class="table-wrap"><table><thead><tr><th>Uncertainty Bin</th><th>Count</th><th>ACCEPT</th><th>VERIFY_MORE</th><th>SUPPRESS</th><th>REVISE</th></tr></thead><tbody>` +
      (DATA.rl_action_distribution || []).map(r => `<tr><td><b>${r.uncertainty_bin}</b></td><td>${r.count}</td><td>${r.ACCEPT_pct}%</td><td>${r.VERIFY_MORE_pct}%</td><td>${r.SUPPRESS_pct}%</td><td>${r.REVISE_pct}%</td></tr>`).join('') + '</tbody></table></div>' +
      (cvRows ? `<div class="table-wrap" style="margin-top:16px;"><table><thead><tr><th>Policy (5-Fold CV)</th><th>Train Rew</th><th>Held-Out Rew</th><th>HO Acc</th><th>HO Harm</th><th>HO Tok</th><th>ACC/REV/VER/SUP %</th></tr></thead><tbody>${cvRows}</tbody></table></div>` : '');
  } else if (kind === 'robust') {
    const perm = (DATA.robustness.permutation || []).map(r => `<tr><td>[${r.experiment_type || 'Test'}] Perm: ${r.method}</td><td><b>${r.flip_rate_pct}%</b> (${r.flips}/${r.trials})</td></tr>`).join('');
    const bias = (DATA.robustness.bias || []).map(r => `<tr><td>[Live GPU] Bias (${r.experiment}: ${r.condition})</td><td>Serialized <b>${r.serialized_sway_pct}%</b> vs Proposed <b>${r.proposed_sway_pct}%</b></td></tr>`).join('');
    const liveAdv = (DATA.robustness.live_adv_peers || []).map(r => `<tr><td>[Live GPU Adversarial Peers] k=${r.k_correlated_adv_peers}</td><td>Serialized LLM <b>${r.serialized_llm_acc_pct}%</b> vs Proposed <b>${r.proposed_acc_pct}%</b> (${r.delta_pp >= 0 ? '+' : ''}${r.delta_pp} pp)</td></tr>`).join('');
    const min = (DATA.robustness.minority || []).map(r => `<tr><td>[Synthetic Stress Test] Minority (${r.setup})</td><td><b>${r.recovery_rate_pct}%</b> (${r.recovered}/${r.total})</td></tr>`).join('');
    const fault = (DATA.robustness.faults || []).filter(r => ['0.0','40.0','80.0'].includes(String(r.fault_rate_pct))).map(r => `<tr><td>[Synthetic Stress Test] Fault Rate ${r.fault_rate_pct}%</td><td>Proposed <b>${r.proposed_acc_pct}%</b> vs Naive <b>${r.naive_acc_pct}%</b></td></tr>`).join('');
    box.innerHTML = `<h3 class="panel-title">Live LLM Stress Tests vs. Synthetic Parametric Benchmarks</h3>
      <p class="panel-sub">Explicitly distinguishes live GPU LLM trials &amp; real traces from synthetic fault-injection upper bounds.</p>
      <div class="table-wrap"><table><thead><tr><th>Category &amp; Stress Condition</th><th>Measured Outcome</th></tr></thead><tbody>${liveAdv}${perm}${bias}${min}${fault}</tbody></table></div>`;
  } else if (kind === 'ablation') {
    const abl = (DATA.ablations || []).filter(r => ['mmlu','wikiqa','gsm8k'].includes(r.dataset) && ['formal_logic','college_physics','wikiqa','gsm8k'].includes(r.domain));
    box.innerHTML = `<h3 class="panel-title">Component Ablations (A0&ndash;A9 Across Reasoning &amp; QA)</h3>
      <p class="panel-sub">Shows exact contribution of calibration, redundancy discounting, LinUCB routing, and verification vs. heuristic alternatives.</p>
      <div class="table-wrap"><table><thead><tr><th>Domain</th><th>Ablation</th><th>N</th><th>Acc</th><th>Helpful</th><th>Harmful</th><th>Tok/Query</th><th>Cal ECE</th></tr></thead><tbody>` +
      abl.map(r => `<tr><td>${r.domain}</td><td><b>${r.ablation}</b></td><td>${r.n_items}</td><td>${r.accuracy}%</td><td>${r.helpful_revisions}</td><td>${parseInt(r.harmful_revisions,10) === 0 ? '<span class="badge badge-ok">0</span>' : '<span class="badge badge-bad">'+r.harmful_revisions+'</span>'}</td><td>${r.mean_tokens_per_item}</td><td>${r.mean_cal_ece}</td></tr>`).join('') + '</tbody></table></div>';
  } else {
    const fairRows = (DATA.react_fair || []).filter(r => ['talkhier','react'].includes(r.comparator)).map(r => `<tr><td>${r.regime}</td><td>${r.comparator}</td><td>${r.n_items}</td><td>${r.proposed_acc_pct}%</td><td>${r.comparator_acc_pct}%</td><td><b>${r.delta_pp >= 0 ? '+' : ''}${r.delta_pp} pp</b> (p=${r.mcnemar_p})</td></tr>`).join('');
    box.innerHTML = `<h3 class="panel-title">Ex-CAMERA &amp; Fair ReAct Subset Audit + GPU Cluster Telemetry</h3>
      <p class="panel-sub">Across all 8 non-CAMERA datasets (N=3,397), Proposed significantly beats both TalkHier (+1.47 pp, p=0.0125) and ReAct (+1.12 pp, p=0.0216).</p>` +
      (fairRows ? `<div class="table-wrap" style="margin-bottom:16px;"><table><thead><tr><th>Subset Regime</th><th>Comparator</th><th>N</th><th>Proposed</th><th>Comparator</th><th>Delta (p)</th></tr></thead><tbody>${fairRows}</tbody></table></div>` : '') +
      `<div class="table-wrap"><table><thead><tr><th>GPU</th><th>Device</th><th>VRAM Total</th><th>VRAM Used</th><th>Driver</th></tr></thead><tbody>` +
      (DATA.gpu_spec || []).map(r => `<tr><td>GPU ${r.gpu_index}</td><td>${r.gpu_name}</td><td>${r.memory_total_mib} MiB</td><td>${r.memory_used_mib} MiB</td><td>${r.driver_version}</td></tr>`).join('') + '</tbody></table></div>';
  }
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
  const h = document.getElementById('adHeadline').value;
  const d = document.getElementById('adDesc').value;
  const k = document.getElementById('adKeyword').value;
  const r = await verifyAdMode(h, d, k);

  document.getElementById('hCountLabel').textContent = `${r.headline_weighted_chars} / 30`;
  document.getElementById('dCountLabel').textContent = `${r.description_weighted_chars} / 90`;
  const hFill = document.getElementById('hMeter'), dFill = document.getElementById('dMeter');
  hFill.style.width = `${Math.min(100, (r.headline_weighted_chars / 30) * 100)}%`;
  dFill.style.width = `${Math.min(100, (r.description_weighted_chars / 90) * 100)}%`;
  hFill.classList.toggle('over', r.headline_weighted_chars > 30 || r.headline_weighted_chars === 0);
  dFill.classList.toggle('over', r.description_weighted_chars > 90 || r.description_weighted_chars === 0);

  const badge = r.is_valid ? '<span class="badge badge-ok">PASS (CCV=0)</span>' : '<span class="badge badge-bad">REVISE REQUIRED</span>';
  document.getElementById('adResult').innerHTML = `${badge} &nbsp; Keyword Grounding: <b>${(r.kw_overlap * 100).toFixed(0)}%</b><div style="margin-top:5px; color:var(--ink-soft);">${r.report}</div>`;
}

function setMathPreset(expr) {
  document.getElementById('mathExpr').value = expr;
  runMathVerify();
}

async function runMathVerify() {
  const expr = document.getElementById('mathExpr').value;
  const r = await verifyMathMode(expr);
  const badge = r.valid ? '<span class="badge badge-ok">VERIFIED</span>' : '<span class="badge badge-bad">ERROR / DISCREPANCY</span>';
  document.getElementById('mathResult').innerHTML = `${badge} <span style="margin-left:8px; color:var(--ink-soft);">${r.evaluation}</span>`;
}

function setLogicPreset(prem, concl) {
  document.getElementById('logicPremises').value = prem;
  document.getElementById('logicConclusion').value = concl;
  runLogicVerify();
}

async function runLogicVerify() {
  const prem = document.getElementById('logicPremises').value;
  const concl = document.getElementById('logicConclusion').value;
  const r = await verifyLogicMode(prem, concl);
  const badge = r.is_valid === true ? '<span class="badge badge-ok">DEDUCTIVELY VALID</span>' : `<span class="badge badge-bad">${r.status || 'INVALID'}</span>`;
  const ce = r.counterexample ? ` | Countermodel: <code>${JSON.stringify(r.counterexample)}</code>` : '';
  document.getElementById('logicResult').innerHTML = `${badge} <span style="margin-left:8px; color:var(--ink-soft);">${r.reason || ''}${ce}</span>`;
}

function filterFigures(cat, btn) {
  document.querySelectorAll('#figCatBar .filter-pill').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  currentFigList = (DATA.figures || []).filter(f => cat === 'all' || (FIGURE_CATALOG[f] && FIGURE_CATALOG[f].cat === cat));
  document.getElementById('figGrid').innerHTML = currentFigList.map((f, i) => {
    const info = FIGURE_CATALOG[f] || { title: f };
    return `<div class="fig-card" onclick="openLightbox(${i})">
      <img src="${FIGURES_BASE}${f}" alt="${info.title}" loading="lazy" />
      <div class="fig-meta">
        <div class="fig-code">${f.slice(0, 5).toUpperCase()}</div>
        <div class="fig-caption">${info.title}</div>
      </div>
    </div>`;
  }).join('');
}

function openLightbox(idx) {
  lightboxIdx = idx;
  const f = currentFigList[idx];
  const info = FIGURE_CATALOG[f] || { title: f };
  document.getElementById('lbTitle').textContent = `${f} — ${info.title}`;
  document.getElementById('lbImg').src = `${FIGURES_BASE}${f}`;
  document.getElementById('lightbox').classList.add('open');
}

function stepLightbox(dir) {
  if (!currentFigList.length) return;
  openLightbox((lightboxIdx + dir + currentFigList.length) % currentFigList.length);
}

function closeLightbox() {
  document.getElementById('lightbox').classList.remove('open');
}

initApp();
</script>
</body>
</html>
"""


def render_portfolio_html(payload: Optional[Dict[str, Any]] = None, is_static: bool = True) -> str:
    """Renders the unified editorial HTML document for either static Pages or live FastAPI."""
    transport = _STATIC_TRANSPORT_JS if is_static else _FASTAPI_TRANSPORT_JS
    html = _EDITORIAL_HTML.replace("__TRANSPORT_JS__", transport)
    safe_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") if payload is not None else "null"
    return html.replace("__PAYLOAD_JSON__", safe_json)
