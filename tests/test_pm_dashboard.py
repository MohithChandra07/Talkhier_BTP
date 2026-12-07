"""Tests for the FastAPI AI Product Management Cost-Quality & Guardrail Dashboard."""

import importlib.util
import json
import os
import re
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.pm_dashboard import app, compute_roi_projection  # noqa: E402


client = TestClient(app)


def test_dashboard_health_and_home():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "TalkHier AI Product Control" in r_home.text
    assert "__TRANSPORT_JS__" not in r_home.text
    assert "__PAYLOAD_JSON__" not in r_home.text
    assert "stageNodes" in r_home.text


def test_metrics_and_static_figure_serving():
    r = client.get("/api/metrics")
    assert r.status_code == 200
    data = r.json()
    assert len(data["efficiency"]) == 7
    assert len(data["summary_a0"]) == 63
    assert len(data["figures"]) == 18

    r_fig = client.get("/figures/fig01_mmlu_domain_accuracy.png")
    assert r_fig.status_code == 200
    assert r_fig.headers["content-type"].startswith("image/png")


def test_roi_calculator_matches_efficiency_summary():
    res = client.post(
        "/api/roi",
        json={"monthly_queries": 1_000_000, "cost_per_million_tokens": 1.0, "baseline_method": "talkhier"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["accuracy_delta_pp"] == 3.73 or abs(body["accuracy_delta_pp"] - 3.73) < 0.05
    assert body["monthly_savings_usd"] > 0
    assert body["regressions_prevented"] > 40000

    bad = client.post("/api/roi", json={"baseline_method": "unknown_method"})
    assert bad.status_code == 400


def test_live_ad_and_math_guardrail_endpoints():
    ad_ok = client.post(
        "/api/verify_ad",
        json={"headline": "公式セール開催中", "description": "送料無料でお得", "keyword": "送料無料"},
    )
    assert ad_ok.status_code == 200
    assert ad_ok.json()["is_valid"] is True

    ad_bad = client.post(
        "/api/verify_ad",
        json={"headline": "非常に長すぎる三十文字超過見出しテスト文字列コピー", "description": "短文", "keyword": ""},
    )
    assert ad_bad.status_code == 200
    assert ad_bad.json()["is_valid"] is False

    m_ok = client.post("/api/verify_math", json={"expression": "(16 - 3 - 4) * 2 = 18"})
    assert m_ok.status_code == 200
    assert m_ok.json()["valid"] is True

    m_bad = client.post("/api/verify_math", json={"expression": "(16 - 3 - 4) * 2 = 19"})
    assert m_bad.status_code == 200
    assert m_bad.json()["valid"] is False

    l_ok = client.post("/api/verify_logic", json={"premises": "P -> Q\n~Q", "conclusion": "~P"})
    assert l_ok.status_code == 200
    assert l_ok.json()["is_valid"] is True

    l_bad = client.post("/api/verify_logic", json={"premises": "P -> Q\nQ", "conclusion": "P"})
    assert l_bad.status_code == 200
    assert l_bad.json()["is_valid"] is False
    assert l_bad.json()["counterexample"] is not None


def test_build_static_github_pages_site():
    root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    script_path = os.path.join(root_dir, "experiments", "build_static_site.py")
    spec = importlib.util.spec_from_file_location("build_static_site", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    out_html = mod.build_site()
    assert os.path.isfile(out_html)

    html = open(out_html, encoding="utf-8").read()
    assert "__PAYLOAD_JSON__" not in html
    assert "__TRANSPORT_JS__" not in html
    assert "/api/" not in html
    assert "./figures/" in html
    assert "stageNodes" in html
    assert "lightbox" in html

    m = re.search(r"const DATA = (\{.*?\});\n", html, flags=re.DOTALL)
    assert m is not None
    payload = json.loads(m.group(1))
    assert len(payload["efficiency"]) == 7
    assert len(payload["figures"]) == 18
    for fname in payload["figures"]:
        assert os.path.isfile(os.path.join(mod.DOCS_FIGURES_DIR, fname))
