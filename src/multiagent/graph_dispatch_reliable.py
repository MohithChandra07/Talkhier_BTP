"""
Reliable & RL-Adaptive LangGraph Execution Engine
TalkHier BTP — Core Proposed Architecture (Dossier Sections 03, 04, 10, 11)

Wires together:
1. Generator node producing initial candidate A0 with task-aware system prompts.
2. Parallel domain-specialized Evaluator nodes producing structured critiques.
3. Platt / Isotonic Reliability Estimator mapping scores to posterior probabilities.
4. Error Correlation Matrix Sigma with Ledoit-Wolf shrinkage and redundancy discounting.
5. Order-Robust Canonical Set Aggregator (0% permutation flip rate guarantee).
6. RL Meta-Controller (Trained LinUCB / DQN / Fixed Rule / Random) with real execution semantics:
   - 0 ACCEPT: Halt and output current candidate At.
   - 1 REVISE: Pass canonical evidence + verification findings to Revisor to generate A_(t+1).
   - 2 VERIFY_MORE: Invoke domain-specific deterministic/adversarial verifier.
   - 3 SUPPRESS: Prune noisy / high-redundancy outlier evaluator and re-aggregate.
7. BudgetGuard & exact vLLM token / LLM-call accounting.
"""

import os
import sys
import json
import time
import random
import dataclasses
import re
from concurrent.futures import ThreadPoolExecutor

_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from typing import Dict, Any, List, Optional, Tuple, Sequence
from typing_extensions import TypedDict, Annotated
import operator
import numpy as np

from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langgraph.graph import StateGraph, START, END

from multiagent.agent_team import extract_evaluator_score


def _safe_parse_json_dict(text: str) -> Dict[str, Any]:
    """Quietly extracts a JSON object dict if present without noisy stdout errors."""
    if not text or "{" not in text:
        return {}
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{[\s\S]*\}", s)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return {}
from multiagent.evaluator_dispatch import EVALUATOR_NAMES_FORMAL_LOGIC
from multiagent.evidence_schema import EvaluatorEvidence, parse_evaluator_to_evidence
from multiagent.reliability import EvaluatorReliabilityManager
from multiagent.correlation import apply_redundancy_discount
from multiagent.robust_aggregator import OrderRobustAggregator
from multiagent.rl_env import RefinementState, ACTION_NAMES
from multiagent.policy import LinUCBPolicy, FixedThresholdPolicy, LightweightDQNPolicy, BasePolicy
from multiagent.budget_guard import BudgetGuard
from multiagent.domain_prompts import (
    get_task_type,
    get_domain_evaluators,
    build_generator_system_prompt,
    build_revisor_system_prompt,
    build_evaluator_system_prompt,
    extract_token_usage,
    extract_task_answer,
)
from multiagent.verifiers import (
    verify_camera_constraints,
    verify_math_reasoning,
    verify_mcq_or_logic,
)


class ReliableAgentNode:
    """
    Adapter wrapping LLM callable to provide .run() and .invoke() interface
    with domain- and task-aware system prompts and exact token tracking.
    """

    def __init__(
        self,
        llm: Any,
        name: str = "Agent",
        task_type: str = "mcq",
        criteria: str = "",
        guard_harmful: bool = True,
    ):
        self.name = name
        self.task_type = task_type
        self.criteria = criteria
        self.guard_harmful = guard_harmful
        if name not in ("Generator", "Revisor") and hasattr(llm, "bind"):
            try:
                self.llm = llm.bind(max_tokens=220)
            except Exception:
                self.llm = llm
        else:
            self.llm = llm

    def _get_system_prompt(self) -> str:
        if self.name == "Generator":
            return build_generator_system_prompt(self.task_type)
        elif self.name == "Revisor":
            return build_revisor_system_prompt(self.task_type, guard_harmful=self.guard_harmful)
        else:
            crit = self.criteria or f"Evaluate the candidate answer according to {self.name} domain rules."
            return build_evaluator_system_prompt(self.name, crit, self.task_type)

    def run_with_usage(self, message: Any) -> Tuple[AIMessage, int, int]:
        content = message.content if hasattr(message, "content") else str(message)
        system_prompt = self._get_system_prompt()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content},
        ]
        if hasattr(self.llm, "invoke"):
            resp = self.llm.invoke(messages)
            pt, ct = extract_token_usage(resp, prompt_fallback=system_prompt + " " + content)
            ai_msg = resp if hasattr(resp, "content") else AIMessage(content=str(resp))
            return ai_msg, pt, ct
        elif callable(self.llm):
            resp = self.llm(messages)
            txt = str(resp)
            pt, ct = extract_token_usage(resp, prompt_fallback=content)
            return AIMessage(content=txt), pt, ct
        txt = str(self.llm)
        return AIMessage(content=txt), len(content.split()), len(txt.split())

    def run(self, message: Any) -> AIMessage:
        msg, _, _ = self.run_with_usage(message)
        return msg

    def invoke(self, message: Any) -> AIMessage:
        return self.run(message)


def extract_score_and_choice(resp_text: str, evaluator_name: str = "") -> Tuple[float, Optional[int]]:
    parsed = _safe_parse_json_dict(resp_text)
    score = None
    choice = None
    if isinstance(parsed, dict):
        s, _, _ = extract_evaluator_score(parsed, evaluator_name)
        if s is not None:
            score = float(s)
        ans = parsed.get("answer", parsed.get("suggested_choice", {}))
        if isinstance(ans, dict) and "choice" in ans:
            try:
                choice = int(ans["choice"])
            except Exception:
                pass
        elif ans is not None and str(ans).isdigit():
            choice = int(ans)

    if score is None:
        m = re.search(
            r"(?:correctness\s*score|score|rating)\s*(?:is|:)?\s*([0-9]+(?:\.[0-9]+)?)(?:\s*/\s*10)?",
            resp_text,
            re.IGNORECASE,
        )
        if m:
            val = float(m.group(1))
            if 0.0 <= val <= 10.0:
                score = val
        else:
            lower = resp_text.lower()
            if any(w in lower for w in ["correct", "valid", "sound", "accurate", "good"]):
                score = 8.0
            elif any(w in lower for w in ["incorrect", "invalid", "unsound", "wrong", "flaw"]):
                score = 3.0
            else:
                score = 5.0

    if choice is None:
        m_c = re.search(
            r"(?:suggested\s*choice|choice|option|correct\s*option)\s*(?:is|:)?\s*\(?([0-9]|[A-D])\)?",
            resp_text,
            re.IGNORECASE,
        )
        if m_c:
            c = m_c.group(1).upper()
            choice = "ABCD".index(c) if c in "ABCD" else int(c)

    return float(score) if score is not None else 5.0, choice


def extract_final_choice(text: str) -> str:
    m_fa = re.findall(
        r"final\s+answer\s*(?:is|:)?\s*\(?(?:option\s*)?([0-9]|[A-D])\)?",
        text,
        re.IGNORECASE,
    )
    if m_fa:
        return m_fa[-1].upper()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        m = re.search(
            r"(?:final answer|choice|option|answer)\s*(?:is|:)?\s*\(?([0-9]|[A-D])\)?",
            line,
            re.IGNORECASE,
        )
        if m:
            return m.group(1).upper()
    return ""


class ReliableGraphState(TypedDict):
    history: Dict[str, Annotated[Sequence[BaseMessage], operator.add]]
    messages: BaseMessage
    background: BaseMessage
    intermediate_output: Dict[str, Any]
    next: str
    initial_prompt: Any

    # Metadata for task-aware execution & verification (never includes ground truth)
    _dataset: str
    _domain: str
    _task_type: str
    _keyword: str

    # Tracking & State Variables
    _candidate_rounds: List[Dict[str, Any]]
    _evaluator_reports: List[Dict[str, Any]]
    _canonical_evidence: List[Dict[str, Any]]
    _decision_log: List[Dict[str, Any]]
    _current_round: int
    _max_rounds: int
    _verified_this_round: bool
    _verifier_failed: bool
    _verifier_deterministic: bool
    _suppressed_this_round: bool
    _prompt_tokens: int
    _completion_tokens: int
    _cumulative_tokens: int
    _n_llm_calls: int
    _chosen_action: int
    _final_answer: str
    _final_choice: Optional[int]
    _method: str
    _ablation: str


def build_reliable_talkhier_graph(
    agents_map: Dict[str, Any],
    reliability_manager: Optional[EvaluatorReliabilityManager] = None,
    correlation_matrix: Optional[np.ndarray] = None,
    policy: Optional[BasePolicy] = None,
    aggregator: Optional[OrderRobustAggregator] = None,
    budget_guard: Optional[BudgetGuard] = None,
    method: str = "proposed",
    ablation: str = "A0",
    max_rounds: int = 3,
    dataset: str = "mmlu",
    domain: str = "formal_logic",
    base_llm: Any = None,
    parallel_evaluators: bool = True,
):
    """
    Builds the executable LangGraph state graph with live RL action transitions,
    task-aware prompts, domain-specialized evaluators, and real token accounting.
    """
    task_type = get_task_type(dataset)
    domain_eval_specs = get_domain_evaluators(dataset, domain)
    eval_names = [name for name, _ in domain_eval_specs]
    if not any(n in agents_map for n in eval_names):
        eval_names = [n for n in EVALUATOR_NAMES_FORMAL_LOGIC if n in agents_map] or list(
            k for k in agents_map.keys() if k not in ("Generator", "Revisor")
        )

    if reliability_manager is None:
        reliability_manager = EvaluatorReliabilityManager(method="platt")
    n_eval = max(1, len(eval_names))
    if correlation_matrix is None or correlation_matrix.shape[0] != n_eval:
        correlation_matrix = np.eye(n_eval)
    if aggregator is None:
        aggregator = OrderRobustAggregator()

    if policy is None:
        if ablation == "A9":
            policy = LightweightDQNPolicy(state_dim=7, n_actions=4)
        elif method == "proposed" and ablation not in ("A7", "A8"):
            policy = LinUCBPolicy(state_dim=7, n_actions=4, alpha=0.5)
        else:
            policy = FixedThresholdPolicy()

    if budget_guard is None:
        budget_guard = BudgetGuard(max_rounds=max_rounds, max_total_tokens=15000)

    def _run_node(agent_obj: Any, prompt_str: str) -> Tuple[str, int, int]:
        if hasattr(agent_obj, "run_with_usage"):
            msg, pt, ct = agent_obj.run_with_usage(HumanMessage(content=prompt_str))
            return msg.content if hasattr(msg, "content") else str(msg), pt, ct
        msg = agent_obj.run(HumanMessage(content=prompt_str))
        txt = msg.content if hasattr(msg, "content") else str(msg)
        pt, ct = extract_token_usage(msg, prompt_fallback=prompt_str)
        return txt, pt, ct

    # --- Node 1: Generator Node ---
    def generator_node(state: ReliableGraphState) -> Dict[str, Any]:
        agent = agents_map["Generator"]
        prompt = str(state.get("initial_prompt", ""))
        resp_text, pt, ct = _run_node(agent, prompt)
        parsed = _safe_parse_json_dict(resp_text)

        raw_ans = ""
        if task_type == "mcq" and isinstance(parsed, dict):
            raw_ans = parsed.get("Final Answer", parsed.get("answer", parsed.get("Choice", parsed.get("choice", ""))))
            if isinstance(raw_ans, dict):
                raw_ans = raw_ans.get("choice", raw_ans.get("answer", ""))
        if not raw_ans or not str(raw_ans).strip():
            raw_ans = extract_task_answer(resp_text, task_type)
        if not raw_ans:
            raw_ans = resp_text.strip()[:300]

        candidate_record = {
            "round": 0,
            "answer": str(raw_ans),
            "parsed": parsed,
            "raw_text": resp_text,
            "timestamp": time.time(),
        }
        return {
            "intermediate_output": parsed,
            "_candidate_rounds": [candidate_record],
            "_current_round": 0,
            "_max_rounds": max_rounds,
            "_verified_this_round": False,
            "_suppressed_this_round": False,
            "_prompt_tokens": state.get("_prompt_tokens", 0) + pt,
            "_completion_tokens": state.get("_completion_tokens", 0) + ct,
            "_cumulative_tokens": state.get("_cumulative_tokens", 0) + pt + ct,
            "_n_llm_calls": state.get("_n_llm_calls", 0) + 1,
            "_decision_log": [],
            "_method": method,
            "_ablation": ablation,
        }

    # --- Node 2: Parallel Domain Evaluator Dispatch Node ---
    def evaluators_node(state: ReliableGraphState) -> Dict[str, Any]:
        candidate_rounds = state.get("_candidate_rounds", [])
        current_candidate = candidate_rounds[-1]["answer"] if candidate_rounds else ""
        current_reasoning = candidate_rounds[-1].get("raw_text", "") if candidate_rounds else ""
        problem_prompt = str(state.get("initial_prompt", ""))
        round_idx = state.get("_current_round", 0)

        def eval_one(name: str) -> Optional[Dict[str, Any]]:
            if name not in agents_map:
                return None
            agent = agents_map[name]
            if task_type == "math":
                p = (
                    f"{problem_prompt}\n\n"
                    f"Proposed Candidate Answer: {current_candidate}\n"
                    f"Candidate Derivation:\n{current_reasoning}\n\n"
                    f"Audit this mathematical solution strictly according to {name}. "
                    "Output 'Correctness Score: X/10' and if incorrect provide 'Suggested Answer: <corrected value>'."
                )
            elif task_type == "ad_copy":
                p = (
                    f"{problem_prompt}\n\n"
                    f"Proposed Japanese Ad JSON:\n{current_candidate}\n\n"
                    f"Evaluate according to {name}. Output 'Correctness Score: X/10' and concrete revision notes."
                )
            else:
                p = (
                    f"{problem_prompt}\n\n"
                    f"Proposed Candidate Choice: Option {current_candidate}\n"
                    f"Candidate Reasoning:\n{current_reasoning}\n\n"
                    f"Evaluate whether Option {current_candidate} and this reasoning are sound according to {name}. "
                    "Output 'Correctness Score: X/10' and if incorrect suggest 'Suggested Choice: Y'."
                )
            resp_text, pt, ct = _run_node(agent, p)
            score, choice = extract_score_and_choice(resp_text, name)
            score_val = float(score) if score is not None else 5.0
            # Consistency guard: an evaluator proposing a different MCQ option is contradicting the candidate
            contradicts = (
                task_type == "mcq"
                and choice is not None
                and str(current_candidate).isdigit()
                and int(choice) != int(current_candidate)
            )
            if contradicts:
                score_val = min(score_val, 4.0)
                verdict_str = "REVISE"
            else:
                verdict_str = "ACCEPT" if score_val >= 6.5 else "REVISE"
            return {
                "report": {
                    "evaluator_id": name,
                    "round": round_idx,
                    "raw_score": score_val,
                    "verdict": verdict_str,
                    "suggested_choice": choice,
                    "raw_text": resp_text[:450],
                },
                "pt": pt,
                "ct": ct,
            }

        active_names = [n for n in eval_names if n in agents_map]
        results = []
        if parallel_evaluators and len(active_names) > 1:
            with ThreadPoolExecutor(max_workers=len(active_names)) as ex:
                results = list(ex.map(eval_one, active_names))
        else:
            results = [eval_one(n) for n in active_names]

        eval_reports = []
        pt_sum = 0
        ct_sum = 0
        calls = 0
        for item in results:
            if item is not None:
                eval_reports.append(item["report"])
                pt_sum += item["pt"]
                ct_sum += item["ct"]
                calls += 1

        return {
            "_evaluator_reports": eval_reports,
            "_verified_this_round": False,
            "_suppressed_this_round": False,
            "_prompt_tokens": state.get("_prompt_tokens", 0) + pt_sum,
            "_completion_tokens": state.get("_completion_tokens", 0) + ct_sum,
            "_cumulative_tokens": state.get("_cumulative_tokens", 0) + pt_sum + ct_sum,
            "_n_llm_calls": state.get("_n_llm_calls", 0) + calls,
        }

    # --- Node 3: Reliable & Order-Robust Aggregator + RL Controller Node ---
    def reliable_aggregator_node(state: ReliableGraphState) -> Dict[str, Any]:
        eval_reports = list(state.get("_evaluator_reports", []))
        round_idx = state.get("_current_round", 0)
        tokens = state.get("_cumulative_tokens", 0)
        candidate_rounds = state.get("_candidate_rounds", [])
        a0_str = candidate_rounds[-1]["answer"] if candidate_rounds else ""
        a0_choice = int(a0_str) if str(a0_str).isdigit() else None

        # 1. Convert to Canonical Evidence Records
        evidence_list: List[EvaluatorEvidence] = []
        for r in eval_reports:
            ev = parse_evaluator_to_evidence(
                evaluator_id=r["evaluator_id"],
                raw_score=r["raw_score"],
                verdict=r["verdict"],
                criterion="correctness",
                rationale=r.get("raw_text", ""),
                suggested_choice=r.get("suggested_choice"),
            )
            if method == "proposed" and ablation != "A1":  # A1: no calibration
                cal_r = reliability_manager.predict_proba(ev.evaluator_id, ev.raw_score)
            else:
                cal_r = float(np.clip(ev.raw_score / 10.0, 0.05, 0.95))
            ev = dataclasses.replace(ev, calibrated_reliability=cal_r)
            evidence_list.append(ev)

        # 2. Apply Error Correlation Discounting (using domain Sigma slice matching active reports)
        reliabilities = [e.calibrated_reliability for e in evidence_list]
        k_curr = len(evidence_list)
        if k_curr > 0:
            active_idx = [eval_names.index(e.evaluator_id) for e in evidence_list if e.evaluator_id in eval_names]
            if len(active_idx) == k_curr and correlation_matrix.shape[0] >= max(active_idx) + 1:
                sub_sigma = correlation_matrix[np.ix_(active_idx, active_idx)]
            else:
                # Expand with near-independent prior row for verifier report if attached
                sub_sigma = np.eye(k_curr)
                n_base = min(k_curr, correlation_matrix.shape[0])
                sub_sigma[:n_base, :n_base] = correlation_matrix[:n_base, :n_base]
        else:
            sub_sigma = np.eye(1)

        if method == "proposed" and ablation != "A3":  # A3: no correlation
            discounted_weights = apply_redundancy_discount(reliabilities, sub_sigma, gamma=0.5)
        else:
            discounted_weights = np.array(reliabilities, dtype=float)

        evidence_list = [
            dataclasses.replace(ev, discounted_weight=float(discounted_weights[i]))
            for i, ev in enumerate(evidence_list)
        ]

        # 3. Order-Robust Canonical Set Aggregation vs Unordered A5 / Baseline
        if method == "proposed" and ablation != "A5":
            agg_result = aggregator.aggregate(evidence_list, a0_choice=a0_choice)
        else:
            # A5 / TalkHier baseline: serialized order-sensitive aggregation
            ordered_ev = list(evidence_list)
            if ablation == "A5":
                random.shuffle(ordered_ev)
            mean_sc = float(np.mean([e.raw_score for e in ordered_ev])) if ordered_ev else 5.0
            agg_result = {
                "consensus_verdict": "ACCEPT" if mean_sc >= 7.0 else "REVISE",
                "aggregate_score": mean_sc,
                "mean_reliability": float(np.mean(reliabilities)) if reliabilities else 0.5,
                "variance_reliability": float(np.var(reliabilities)) if reliabilities else 0.0,
                "disagreement_index": float(np.clip(np.std([e.raw_score for e in ordered_ev]) / 5.0, 0.0, 1.0)) if ordered_ev else 0.0,
                "choice_votes": {},
                "recommended_choice": a0_choice,
                "canonical_evidence": ordered_ev,
            }

        # 4. Construct 7D MDP State Vector (combining score variance and choice/verdict conflict)
        mean_r = agg_result.get("mean_reliability", 0.5)
        var_r = agg_result.get("variance_reliability", 0.0)
        base_disag = float(agg_result.get("disagreement_index", 0.0))
        if evidence_list:
            n_rev = sum(1 for e in evidence_list if e.verdict == "REVISE")
            rev_frac = n_rev / len(evidence_list)
            # Peak uncertainty when evaluators are split ~50/50 or majority disagrees with candidate
            split_disag = 2.0 * min(rev_frac, 1.0 - rev_frac) if n_rev < len(evidence_list) else 0.85
            disag = float(np.clip(max(base_disag, 0.55 * split_disag + 0.45 * rev_frac), 0.0, 1.0))
        else:
            disag = base_disag
        sig_no_diag = sub_sigma.copy()
        np.fill_diagonal(sig_no_diag, -1.0)
        max_rho = float(np.max(sig_no_diag)) if sub_sigma.shape[0] > 1 else 0.0
        score_val = agg_result.get("aggregate_score", 5.0)

        rl_state = RefinementState(
            mean_reliability=mean_r,
            var_reliability=var_r,
            disagreement_index=disag,
            max_correlation=max_rho,
            aggregate_score=score_val,
            cumulative_tokens=tokens,
            round_index=round_idx,
        )

        # 5. RL Action Selection with Consensus Accept Gate, Safe Budget & Anti-Loop Masking
        valid_actions = [0, 1, 2, 3]
        if round_idx >= max_rounds - 1:
            valid_actions = [0]
        elif method == "proposed" and ablation not in ("A7", "A8") and task_type != "ad_copy" and disag < 0.18 and score_val >= 7.0:
            # Unanimous low-disagreement panel endorsement of A0 -> fast-path ACCEPT cleanly
            valid_actions = [0]
        else:
            if tokens > 12000 or state.get("_verified_this_round", False) or ablation == "A10":
                if 2 in valid_actions:
                    valid_actions.remove(2)
            if state.get("_suppressed_this_round", False) or len(evidence_list) <= 2:
                if 3 in valid_actions:
                    valid_actions.remove(3)
            # After probabilistic verification returns to aggregator, prevent weak single-voice flips against panel majority
            if method == "proposed" and state.get("_verified_this_round", False) and task_type == "mcq" and a0_choice is not None:
                choice_weights = agg_result.get("choice_votes", {})
                w_a0 = float(choice_weights.get(a0_choice, 0.0))
                alt_items = [(ch, w) for ch, w in choice_weights.items() if ch != a0_choice]
                best_alt_w = max((w for _, w in alt_items), default=0.0)
                if best_alt_w <= w_a0 * 1.15 and score_val >= 6.0:
                    valid_actions = [0]

        if ablation == "A7":
            chosen_action = FixedThresholdPolicy().select_action(rl_state, valid_actions=valid_actions)
        elif ablation == "A8":
            # Random cost-matched baseline
            chosen_action = int(np.random.choice([a for a in valid_actions if a in (0, 1, 2)] or [0]))
        elif method == "proposed":
            chosen_action = policy.select_action(rl_state, valid_actions=valid_actions)
        else:
            # Original TalkHier fixed cutoff rule (strictly ACCEPT vs REVISE at 7.0)
            chosen_action = 0 if (score_val >= 7.0 or round_idx >= max_rounds - 1) else 1

        if chosen_action not in valid_actions:
            chosen_action = valid_actions[0]

        decision_entry = {
            "round": round_idx,
            "action_id": chosen_action,
            "action_name": ACTION_NAMES.get(chosen_action, "UNKNOWN"),
            "aggregate_score": round(score_val, 4),
            "mean_reliability": round(mean_r, 4),
            "disagreement_index": round(disag, 4),
            "recommended_choice": agg_result.get("recommended_choice"),
            "timestamp": time.time(),
        }

        updated_log = list(state.get("_decision_log", []))
        updated_log.append(decision_entry)

        canonical_ev_list = agg_result.get("canonical_evidence", evidence_list)
        return {
            "_chosen_action": chosen_action,
            "_decision_log": updated_log,
            "_canonical_evidence": [e.to_dict() for e in canonical_ev_list],
            "_final_choice": agg_result.get("recommended_choice"),
        }

    # --- Node 4: Revisor Node (Executed on Action == 1: REVISE) ---
    def revisor_node(state: ReliableGraphState) -> Dict[str, Any]:
        agent = agents_map["Revisor"]
        candidate_rounds = state.get("_candidate_rounds", [])
        current_cand = candidate_rounds[-1]["answer"] if candidate_rounds else ""
        current_reasoning = candidate_rounds[-1].get("raw_text", "") if candidate_rounds else ""
        canonical_ev = state.get("_canonical_evidence", [])
        round_idx = state.get("_current_round", 0)

        critiques_blocks = []
        choice_weights: Dict[str, float] = {}
        for e in canonical_ev:
            sug = f" | Suggested Choice: Option {e['suggested_choice']}" if e.get("suggested_choice") is not None else ""
            rationale = (e.get("rationale") or "").strip()[:320]
            w_eff = float(e.get("discounted_weight", 0.5))
            ch_key = str(e["suggested_choice"]) if e.get("suggested_choice") is not None else (str(current_cand) if e.get("verdict") == "ACCEPT" else "OTHER")
            choice_weights[ch_key] = choice_weights.get(ch_key, 0.0) + w_eff
            critiques_blocks.append(
                f"- [{e['evaluator_id']}] Score={e['raw_score']:.1f}/10 | Reliability={e['calibrated_reliability']:.2f} | "
                f"Weight={w_eff:.2f} | Verdict={e['verdict']}{sug}\n"
                f"  Rationale: {rationale}"
            )
        critiques_summary = "\n".join(critiques_blocks)
        vote_summary = ", ".join(f"Option {k}: {v:.2f}" for k, v in sorted(choice_weights.items(), key=lambda kv: -kv[1]))

        prompt = (
            f"Problem:\n{state.get('initial_prompt', '')}\n\n"
            f"Current Candidate Answer: {current_cand}\n"
            f"Current Reasoning:\n{current_reasoning}\n\n"
            f"Calibrated Weighted Support: [{vote_summary}]\n"
            f"Evaluator Critiques & Verification Signals:\n{critiques_summary}\n\n"
            "Carefully verify whether deterministic violations or concrete logical flaws justify changing the current answer. "
            "If evidence is weak or split without clear proof of error, RETAIN the current candidate answer."
        )

        resp_text, pt, ct = _run_node(agent, prompt)
        parsed = _safe_parse_json_dict(resp_text)
        new_ans = ""
        if task_type == "mcq" and isinstance(parsed, dict):
            new_ans = parsed.get("Final Answer", parsed.get("answer", parsed.get("Choice", parsed.get("choice", ""))))
            if isinstance(new_ans, dict):
                new_ans = new_ans.get("choice", new_ans.get("answer", ""))
        if not new_ans or not str(new_ans).strip():
            new_ans = extract_task_answer(resp_text, task_type)
        if not new_ans:
            new_ans = current_cand

        # For explicit 'no change necessary' statements in prose without contradictory final answer
        lower_resp = resp_text.lower()
        if any(
            ph in lower_resp
            for ph in ["no changes are necessary", "original answer remains", "original answer was correct", "remains accurate"]
        ):
            if task_type == "math" and "\\boxed{" not in resp_text:
                new_ans = current_cand

        new_record = {
            "round": round_idx + 1,
            "answer": str(new_ans),
            "parsed": parsed,
            "raw_text": resp_text,
            "timestamp": time.time(),
        }

        updated_rounds = list(candidate_rounds)
        updated_rounds.append(new_record)

        return {
            "_candidate_rounds": updated_rounds,
            "_current_round": round_idx + 1,
            "_verified_this_round": False,
            "_suppressed_this_round": False,
            "_prompt_tokens": state.get("_prompt_tokens", 0) + pt,
            "_completion_tokens": state.get("_completion_tokens", 0) + ct,
            "_cumulative_tokens": state.get("_cumulative_tokens", 0) + pt + ct,
            "_n_llm_calls": state.get("_n_llm_calls", 0) + 1,
        }

    # --- Node 5: Domain-Specific Verification Node (Executed on Action == 2: VERIFY_MORE) ---
    def verifier_node(state: ReliableGraphState) -> Dict[str, Any]:
        candidate_rounds = state.get("_candidate_rounds", [])
        current_cand = candidate_rounds[-1]["answer"] if candidate_rounds else ""
        current_reasoning = candidate_rounds[-1].get("raw_text", "") if candidate_rounds else ""
        eval_reports = list(state.get("_evaluator_reports", []))
        comp_choice = state.get("_final_choice")
        problem_prompt = str(state.get("initial_prompt", ""))
        llm_ref = base_llm or getattr(agents_map.get("Generator"), "llm", None)

        if task_type == "ad_copy":
            vres = verify_camera_constraints(
                current_cand,
                headline_limit=30,
                desc_limit=90,
                keyword=state.get("_keyword", ""),
            )
            pt, ct, nc = 0, 0, 0
        elif task_type == "math":
            vres = verify_math_reasoning(problem_prompt, current_cand, current_reasoning, llm=llm_ref)
            pt, ct, nc = vres.get("prompt_tokens", 0), vres.get("completion_tokens", 0), vres.get("n_calls", 0)
        else:
            # Find competing suggested choice from existing evaluators
            sug_counts: Dict[int, float] = {}
            for r in eval_reports:
                sc_c = r.get("suggested_choice")
                if sc_c is not None and str(sc_c) != str(current_cand):
                    sug_counts[int(sc_c)] = sug_counts.get(int(sc_c), 0.0) + 1.0
            top_comp = max(sug_counts.items(), key=lambda kv: kv[1])[0] if sug_counts else comp_choice
            vres = verify_mcq_or_logic(domain, problem_prompt, current_cand, top_comp, llm=llm_ref)
            pt, ct, nc = vres.get("prompt_tokens", 0), vres.get("completion_tokens", 0), vres.get("n_calls", 0)

        ver_report = {
            "evaluator_id": "Specialist_Verifier_Action2",
            "round": state.get("_current_round", 0),
            "raw_score": float(vres.get("score", 6.0)),
            "verdict": vres.get("verdict", "ACCEPT"),
            "suggested_choice": vres.get("suggested_choice"),
            "raw_text": vres.get("report", ""),
        }
        eval_reports.append(ver_report)

        ver_failed = not bool(vres.get("is_valid", True))
        is_deterministic = (task_type == "ad_copy") or (task_type == "math" and nc == 0) or (domain == "formal_logic" and nc == 0)
        cal_ver = 0.94 if is_deterministic else 0.78
        canonical_ev = list(state.get("_canonical_evidence", []))
        canonical_ev.append({
            "evaluator_id": "Specialist_Verifier_Action2",
            "raw_score": float(vres.get("score", 6.0)),
            "calibrated_reliability": cal_ver,
            "discounted_weight": cal_ver,
            "verdict": vres.get("verdict", "ACCEPT"),
            "criterion": "deterministic_or_adversarial_verification",
            "suggested_choice": vres.get("suggested_choice"),
            "rationale": vres.get("report", ""),
        })

        return {
            "_evaluator_reports": eval_reports,
            "_canonical_evidence": canonical_ev,
            "_verified_this_round": True,
            "_verifier_failed": ver_failed,
            "_verifier_deterministic": is_deterministic,
            "_prompt_tokens": state.get("_prompt_tokens", 0) + pt,
            "_completion_tokens": state.get("_completion_tokens", 0) + ct,
            "_cumulative_tokens": state.get("_cumulative_tokens", 0) + pt + ct,
            "_n_llm_calls": state.get("_n_llm_calls", 0) + nc,
        }

    # --- Node 6: Suppressor Node (Executed on Action == 3: SUPPRESS) ---
    def suppressor_node(state: ReliableGraphState) -> Dict[str, Any]:
        eval_reports = list(state.get("_evaluator_reports", []))
        canonical_ev = state.get("_canonical_evidence", [])

        if canonical_ev and len(eval_reports) > 2:
            min_weight_ev = min(canonical_ev, key=lambda e: e.get("discounted_weight", 1.0))
            pruned_id = min_weight_ev.get("evaluator_id")
            filtered_reports = [r for r in eval_reports if r.get("evaluator_id") != pruned_id]
        else:
            filtered_reports = eval_reports

        return {
            "_evaluator_reports": filtered_reports,
            "_suppressed_this_round": True,
        }

    # --- Conditional Routers ---
    def route_action(state: ReliableGraphState) -> str:
        action = state.get("_chosen_action", 0)
        round_idx = state.get("_current_round", 0)
        max_r = state.get("_max_rounds", max_rounds)

        if action == 0 or round_idx >= max_r:
            return "end"
        elif action == 1:
            return "revise"
        elif action == 2:
            return "verify"
        elif action == 3:
            return "suppress"
        return "end"

    def route_after_verifier(state: ReliableGraphState) -> str:
        # Deterministic mathematical/constraint failures go directly to Revisor;
        # deterministic passes terminate cleanly; probabilistic LLM checks feed back into consensus aggregator.
        if state.get("_verifier_deterministic", False):
            return "revise" if state.get("_verifier_failed", False) else "end"
        return "agg"

    # --- Build StateGraph ---
    workflow = StateGraph(ReliableGraphState)
    workflow.add_node("generator", generator_node)
    workflow.add_node("evaluators", evaluators_node)
    workflow.add_node("reliable_aggregator", reliable_aggregator_node)
    workflow.add_node("revisor", revisor_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("suppressor", suppressor_node)

    workflow.add_edge(START, "generator")
    workflow.add_edge("generator", "evaluators")
    workflow.add_edge("evaluators", "reliable_aggregator")

    workflow.add_conditional_edges(
        "reliable_aggregator",
        route_action,
        {
            "end": END,
            "revise": "revisor",
            "verify": "verifier",
            "suppress": "suppressor",
        },
    )

    workflow.add_edge("revisor", "evaluators")
    workflow.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "revise": "revisor",
            "agg": "reliable_aggregator",
            "end": END,
        },
    )
    workflow.add_edge("suppressor", "reliable_aggregator")

    return workflow.compile()
