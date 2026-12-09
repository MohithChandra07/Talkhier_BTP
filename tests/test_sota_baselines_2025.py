"""Unit tests for the 6 2025-2026 SOTA MAS baselines (AgentPrune, GPTSwarm, AgentDropout, MasRouter, Optima, ConfRouter)."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from multiagent.baselines import run_sota_baseline  # noqa: E402


class _MockMsg:
    def __init__(self, content: str):
        self.content = content
        self.usage_metadata = {"input_tokens": 50, "output_tokens": 25}


class _MockLLM:
    def bind(self, **kwargs):
        return self

    def invoke(self, messages):
        sys_p = str(messages[0].get("content", "")).lower()
        user_p = str(messages[-1].get("content", "")).lower()
        if "masrouter" in sys_p:
            return _MockMsg("TIER: MEDIUM")
        if "rank" in sys_p or "pick:" in user_p:
            return _MockMsg("PICK: B")
        if "score" in user_p or "critic" in sys_p or "concise" in sys_p:
            return _MockMsg("Analysis done. Correctness Score: 4/10. Suggested Choice: 1.")
        if "principles" in sys_p:
            return _MockMsg("Step-by-step alternate view. Final Answer: Option 1")
        return _MockMsg("Reasoning complete. Final Answer: Option 0")


def test_all_six_2025_sota_baselines_execute():
    llm = _MockLLM()
    methods = ["agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter"]
    prompt = "Question: Which option is logically sound?\nChoices:\n0) P\n1) Q"
    for m in methods:
        res = run_sota_baseline(
            method=m,
            llm=llm,
            prompt_text=prompt,
            dataset="mmlu",
            domain="formal_logic",
            artifacts_dir="artifacts",
        )
        assert res["_candidate_rounds"], f"{m} missing candidate_rounds"
        assert res["_cumulative_tokens"] > 0, f"{m} zero tokens"
        assert res["_n_llm_calls"] >= 1, f"{m} zero calls"
        assert res["_decision_log"], f"{m} empty decision_log"
