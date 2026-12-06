"""Comprehensive tests for upgraded v2 multi-domain pipeline, verifiers, stats, and strict CSV plotting."""

import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from multiagent.baselines import run_sota_baseline
from multiagent.domain_prompts import extract_task_answer, get_domain_evaluators, get_task_type
from multiagent.graph_dispatch_reliable import ReliableAgentNode, build_reliable_talkhier_graph
from multiagent.policy import FixedThresholdPolicy, LightweightDQNPolicy, LinUCBPolicy
from multiagent.reliability import EvaluatorReliabilityManager
from multiagent.rl_env import RefinementState
from multiagent.task_scoring import (
    evaluate_trace_round,
    extract_math_prediction,
    is_math_answer_correct,
    is_mcq_answer_correct,
    score_camera_item,
)
from multiagent.verifiers import (
    count_weighted_chars,
    safe_eval_math_expression,
    verify_camera_constraints,
    verify_math_reasoning,
)


@dataclass
class _MockResp:
    content: str
    response_metadata: dict = None
    usage_metadata: dict = None

    def __post_init__(self):
        if self.response_metadata is None:
            self.response_metadata = {"token_usage": {"prompt_tokens": 25, "completion_tokens": 18}}


class _MockLLM:
    def invoke(self, messages):
        m0 = messages[0] if messages else ""
        sys_txt = str(m0.get("content", "") if isinstance(m0, dict) else getattr(m0, "content", m0)).lower()
        if "evaluator" in sys_txt or "judge" in sys_txt:
            return _MockResp(
                "SCORE: 8/10\nSUGGESTED_OPTION: 1\nVERDICT: REVISE\nRATIONALE: Step check recommends Option 1."
            )
        if "ad copy" in sys_txt or "headline" in sys_txt or "japanese" in sys_txt:
            return _MockResp('{"headline": ["公式通販セール"], "description": ["高品質アイテムがお得に購入できます。"]}')
        if "math" in sys_txt or "boxed" in sys_txt:
            return _MockResp("Calculating step by step: 2 + 2 = 4.\n\\boxed{4}")
        return _MockResp("Step-by-step analysis points to Option 1.\n\\boxed{1}")


def test_domain_prompts_and_answer_extraction():
    assert get_task_type("mmlu") == "mcq"
    assert get_task_type("wikiqa") == "mcq"
    assert get_task_type("gsm8k") == "math"
    assert get_task_type("math") == "math"
    assert get_task_type("camera") == "ad_copy"

    for ds, dom in [
        ("mmlu", "formal_logic"),
        ("mmlu", "moral_scenarios"),
        ("mmlu", "college_physics"),
        ("wikiqa", None),
        ("camera", None),
        ("gsm8k", None),
        ("math", None),
    ]:
        evals = get_domain_evaluators(ds, dom)
        assert len(evals) >= 3

    assert extract_task_answer("Reasoning...\n\\boxed{2}", "mcq") == "2"
    assert extract_task_answer("Answer is Option C.", "mcq") == "2"
    assert extract_task_answer("We get \\boxed{\\frac{1}{2}}.", "math") == "\\frac{1}{2}"
    assert extract_task_answer("#### 1,234", "math") == "1,234"
    assert '"headline"' in extract_task_answer('```json\n{"headline": ["ABC"], "description": ["XYZ"]}\n```', "ad_copy")


def test_verifiers_and_scoring():
    assert count_weighted_chars("Aあ") == 3  # 1 + 2

    ok_cam = verify_camera_constraints('{"headline": ["公式セール"], "description": ["今すぐチェック"]}', keyword="公式")
    assert ok_cam["is_valid"] is True
    assert ok_cam["verdict"] == "ACCEPT"

    bad_cam = verify_camera_constraints('{"headline": ["これは非常に長すぎる広告見出しで三十文字以上ありますテスト文字列"], "description": ["短文"]}')
    assert bad_cam["is_valid"] is False
    assert bad_cam["verdict"] == "REVISE"

    ok_eval, val = safe_eval_math_expression("12 * 3 + 4")
    assert ok_eval and "40" in val

    bad_math = verify_math_reasoning("What is 2+3?", "6", "Notice 2 + 3 = 6 so answer is 6.")
    assert bad_math["is_valid"] is False
    assert bad_math["verdict"] == "REVISE"

    assert is_math_answer_correct("\\frac{1}{2}", "0.5", task_type="math")
    assert is_math_answer_correct("42.0", "42", task_type="gsm8k")
    assert extract_math_prediction("So \\boxed{\\frac{3}{4}} done") == "\\frac{3}{4}"
    assert is_mcq_answer_correct("2", "2")
    assert is_mcq_answer_correct("C", "2")

    cam_score = score_camera_item('{"headline": ["公式通販セール"], "description": ["公式通販なら送料無料"]}', references=["公式通販セール"], keyword="公式通販")
    assert cam_score["ccv"] == 0
    assert cam_score["rouge1"] > 0.9


def test_policy_masking_and_serialization(tmp_path):
    st = RefinementState(0.5, 0.4, 0.2, 0.1, 5.5, 300, 1)

    lin = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.5)
    lin.update(st, 2, 1.0)
    assert lin.select_action(st, valid_actions=[0, 1, 3]) != 2
    p_path = tmp_path / "lin.json"
    lin.save(str(p_path))
    lin2 = LinUCBPolicy.load(str(p_path))
    assert np.allclose(lin.b[2], lin2.b[2])
    assert lin2.select_action(st, valid_actions=[1]) == 1

    dqn = LightweightDQNPolicy(state_dim=7, n_actions=4)
    dqn.update(st, 3, 0.8)
    d_path = tmp_path / "dqn.json"
    dqn.save(str(d_path))
    dqn2 = LightweightDQNPolicy.load(str(d_path))
    assert np.allclose(dqn.weights[3], dqn2.weights[3])

    fix = FixedThresholdPolicy()
    assert fix.select_action(st, valid_actions=[0, 1]) in (0, 1)

    mgr = EvaluatorReliabilityManager(method="platt")
    mgr.fit_evaluator("E1", [2.0, 3.0, 8.0, 9.0, 7.5, 1.5], [0, 0, 1, 1, 1, 0])
    m_path = tmp_path / "rel.json"
    mgr.save(str(m_path))
    mgr2 = EvaluatorReliabilityManager.load(str(m_path))
    assert abs(mgr.predict_proba("E1", 8.0) - mgr2.predict_proba("E1", 8.0)) < 1e-6


def test_graph_dispatch_and_baselines_dry_run():
    llm = _MockLLM()
    lin = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.0)
    task_type = get_task_type("mmlu")
    agents_map = {
        "Generator": ReliableAgentNode(llm, name="Generator", task_type=task_type),
        "Revisor": ReliableAgentNode(llm, name="Revisor", task_type=task_type, guard_harmful=True),
    }
    for ename, ecrit in get_domain_evaluators("mmlu", "moral_scenarios"):
        agents_map[ename] = ReliableAgentNode(llm, name=ename, task_type=task_type, criteria=ecrit)

    app = build_reliable_talkhier_graph(
        agents_map=agents_map,
        policy=lin,
        method="proposed",
        ablation="A0",
        max_rounds=2,
        dataset="mmlu",
        domain="moral_scenarios",
        base_llm=llm,
    )
    out = app.invoke({
        "initial_prompt": "Pick the morally right choice.",
        "_candidate_rounds": [],
        "_evaluator_reports": [],
        "_decision_log": [],
        "_current_round": 0,
        "_max_rounds": 2,
        "_verified_this_round": False,
        "_suppressed_this_round": False,
        "_prompt_tokens": 0,
        "_completion_tokens": 0,
        "_cumulative_tokens": 0,
        "_n_llm_calls": 0,
        "_method": "proposed",
        "_ablation": "A0",
    })
    assert out["_candidate_rounds"][-1]["answer"] == "1"
    assert out["_prompt_tokens"] > 0 and out["_completion_tokens"] > 0 and out["_n_llm_calls"] > 0

    for meth in ("single", "self_refine", "majority", "react", "agentverse"):
        res = run_sota_baseline(
            method=meth,
            llm=llm,
            prompt_text="What is 2+2?",
            dataset="gsm8k",
            domain="default",
            max_rounds=2,
        )
        assert res["_n_llm_calls"] >= 1
        last_cand = res["_candidate_rounds"][-1]
        ev = evaluate_trace_round("gsm8k", last_cand["answer"], last_cand["raw_text"], "4")
        assert ev["is_correct"] is True


def test_end_to_end_scoring_stats_robustness_and_strict_plot(tmp_path):
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    raw_dir = tmp_path / "raw"
    metrics_dir = tmp_path / "metrics"
    art_dir = tmp_path / "artifacts"
    figs_dir = tmp_path / "figures"
    art_dir.mkdir()
    metrics_dir.mkdir()

    # Save minimal trained artifacts
    mgr = EvaluatorReliabilityManager(method="platt")
    mgr.fit_evaluator("LogicValidityEvaluator", [1.0, 2.0, 8.0, 9.0], [0, 0, 1, 1])
    mgr.save(str(art_dir / "reliability_calibrator.json"))
    LinUCBPolicy().save(str(art_dir / "linucb_policy.json"))

    # Create synthetic traces for proposed (A0, A1) & talkhier across formal_logic & wikiqa & camera
    evals_sample = [
        {"evaluator_id": "LogicValidityEvaluator", "round": 0, "raw_score": 8.0, "calibrated_reliability": 0.8, "verdict": "ACCEPT", "suggested_choice": 1, "rationale": "ok"},
        {"evaluator_id": "CounterexampleEvaluator", "round": 0, "raw_score": 7.5, "calibrated_reliability": 0.7, "verdict": "ACCEPT", "suggested_choice": 1, "rationale": "ok"},
        {"evaluator_id": "QuantifierScopeEvaluator", "round": 0, "raw_score": 3.0, "calibrated_reliability": 0.3, "verdict": "REVISE", "suggested_choice": 0, "rationale": "alt"},
        {"evaluator_id": "FormalFallacyEvaluator", "round": 0, "raw_score": 8.5, "calibrated_reliability": 0.85, "verdict": "ACCEPT", "suggested_choice": 1, "rationale": "ok"},
    ]
    for run_id, ds, dom, meth, abl, n in [
        ("mmlu_formal_logic_proposed_A0_test", "mmlu", "formal_logic", "proposed", "A0", 12),
        ("mmlu_formal_logic_proposed_A1_test", "mmlu", "formal_logic", "proposed", "A1", 12),
        ("mmlu_formal_logic_talkhier_A0_test", "mmlu", "formal_logic", "talkhier", "A0", 12),
        ("wikiqa_default_proposed_A0_test", "wikiqa", "default", "proposed", "A0", 12),
        ("wikiqa_default_talkhier_A0_test", "wikiqa", "default", "talkhier", "A0", 12),
        ("camera_default_proposed_A0_test", "camera", "default", "proposed", "A0", 12),
        ("camera_default_talkhier_A0_test", "camera", "default", "talkhier", "A0", 12),
    ]:
        rdir = raw_dir / run_id
        rdir.mkdir(parents=True)
        for i in range(n):
            gt = "1" if ds != "camera" else "公式通販セール"
            ans0 = "1" if (meth == "proposed" and i < 10) or (meth == "talkhier" and i < 7) else "0"
            ansf = "1" if (meth == "proposed" and i < 11) else ("2" if (meth == "talkhier" and i == 0) else ans0)
            if ds == "camera":
                raw_txt = '{"headline": ["公式通販セール"], "description": ["公式通販なら送料無料"]}'
                ans0, ansf = raw_txt, raw_txt
            tr = {
                "item_id": f"{ds}_{i}",
                "dataset": ds,
                "domain": dom,
                "method": meth,
                "ablation": abl,
                "prompt": "Sample question text",
                "ground_truth": gt,
                "references": ["公式通販セール"] if ds == "camera" else [],
                "keyword": "公式" if ds == "camera" else "",
                "candidate_rounds": [
                    {"round": 0, "answer": ans0, "raw_text": raw_txt if ds == "camera" else f"Option {ans0}"},
                    {"round": 1, "answer": ansf, "raw_text": raw_txt if ds == "camera" else f"Option {ansf}"},
                ],
                "evaluators": evals_sample,
                "decision_log": [
                    {
                        "round": 0,
                        "action_id": 1 if i % 3 == 0 else (2 if i % 5 == 0 else 0),
                        "action_name": "REVISE" if i % 3 == 0 else ("VERIFY_MORE" if i % 5 == 0 else "ACCEPT"),
                        "disagreement_index": 0.2 + 0.35 * (i % 3),
                        "mean_reliability": 0.85 - 0.25 * (i % 3),
                    }
                ],
                "final_answer": ansf,
                "prompt_tokens": 120,
                "completion_tokens": 40,
                "total_tokens": 160,
                "n_llm_calls": 5 if meth == "proposed" else 6,
                "latency_s": 0.8,
            }
            (rdir / f"item_{i}.json").write_text(json.dumps(tr))

    # Write Stage 1 CSVs required for fig07, fig09, fig16
    with open(metrics_dir / "calibration_bins.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bin_center", "raw_conf", "raw_acc", "platt_conf", "platt_acc", "iso_conf", "iso_acc", "raw_ece", "platt_ece", "iso_ece"])
        w.writerow([0.2, 0.21, 0.25, 0.22, 0.22, 0.23, 0.23, 0.12, 0.04, 0.03])
        w.writerow([0.8, 0.82, 0.70, 0.78, 0.79, 0.79, 0.79, 0.12, 0.04, 0.03])

    with open(metrics_dir / "risk_coverage.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coverage_pct", "cal_accuracy_pct", "raw_accuracy_pct"])
        for cov, ca, ra in [(20.0, 92.0, 84.0), (60.0, 86.0, 79.0), (100.0, 80.0, 74.0)]:
            w.writerow([cov, ca, ra])

    with open(metrics_dir / "rl_training_curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "linucb_reward", "linucb_cum_mean", "dqn_cum_mean", "fixed_cum_mean", "oracle_cum_mean", "linucb_regret", "linucb_action", "fixed_action"])
        for ep in range(1, 6):
            w.writerow([ep, 0.75, 0.65 + 0.03 * ep, 0.60 + 0.02 * ep, 0.55, 0.85, 0.2 * ep, "REVISE", "ACCEPT"])

    for cmd in [
        [sys.executable, "experiments/score.py", "--runs_dir", str(raw_dir), "--output_dir", str(metrics_dir)],
        [sys.executable, "experiments/stats.py", "--runs_dir", str(raw_dir), "--output_dir", str(metrics_dir)],
        [sys.executable, "experiments/robustness.py", "--runs_dir", str(raw_dir), "--artifacts_dir", str(art_dir), "--output_dir", str(metrics_dir), "--no_llm"],
    ]:
        proc = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=True)
        assert proc.returncode == 0, proc.stderr

    # Supply bias CSV since --no_llm skips live vLLM bias checks
    with open(metrics_dir / "robustness_bias.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "condition", "serialized_sway_pct", "proposed_sway_pct"])
        for exp, cond, s_pct in [("position", "First", 35.0), ("position", "Middle", 15.0), ("position", "Last", 40.0), ("verbosity", "1.0", 20.0), ("verbosity", "2.0", 30.0), ("verbosity", "4.0", 45.0)]:
            w.writerow([exp, cond, s_pct, 0.0])

    proc = subprocess.run(
        [sys.executable, "experiments/plot.py", "--metrics_dir", str(metrics_dir), "--figures_dir", str(figs_dir)],
        cwd=root, capture_output=True, text=True, check=True,
    )
    assert proc.returncode == 0, proc.stderr

    pngs = sorted(f for f in os.listdir(figs_dir) if f.endswith(".png"))
    assert len(pngs) == 18

    empty_dir = tmp_path / "empty_metrics"
    empty_dir.mkdir()
    fail_proc = subprocess.run(
        [sys.executable, "experiments/plot.py", "--metrics_dir", str(empty_dir), "--figures_dir", str(tmp_path / "empty_figs")],
        cwd=root, capture_output=True, text=True,
    )
    assert fail_proc.returncode != 0
