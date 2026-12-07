"""
Static GitHub Pages Builder for TalkHier AI Product Control & Guardrail Explorer.

Generates:
  - docs/index.html        (100% self-contained interactive website with real CSV telemetry embedded)
  - docs/figures/*.png     (18 real-data PNG figures copied from results/figures/)

Usage:
    PYTHONPATH=src python experiments/build_static_site.py
"""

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
from app.ui_template import render_portfolio_html  # noqa: E402

DOCS_DIR = os.path.join(ROOT_DIR, "docs")
DOCS_FIGURES_DIR = os.path.join(DOCS_DIR, "figures")


def build_site() -> str:
    payload = load_dashboard_payload()
    if not payload.get("efficiency"):
        raise RuntimeError("Missing efficiency_summary.csv; run experiments/score.py first.")
    if len(payload.get("figures", [])) < 18:
        raise RuntimeError(f"Expected 18 PNG figures in {FIGURES_DIR}, found {len(payload.get('figures', []))}.")

    os.makedirs(DOCS_FIGURES_DIR, exist_ok=True)
    for fname in payload["figures"]:
        shutil.copy2(os.path.join(FIGURES_DIR, fname), os.path.join(DOCS_FIGURES_DIR, fname))

    html_out = render_portfolio_html(payload=payload, is_static=True)
    out_path = os.path.join(DOCS_DIR, "index.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    print(f"Built static GitHub Pages site at {out_path} ({len(payload['figures'])} figures copied).")
    return out_path


if __name__ == "__main__":
    build_site()
