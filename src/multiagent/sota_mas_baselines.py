"""
2025-2026 SOTA Adaptive & Communication-Pruned Multi-Agent Reasoning Baselines
TalkHier BTP — Expanded Competitive Benchmark Suite (Matched Backbone & Prompts)

Implements 6 recent published methodologies runnable under identical vLLM/LLM adapters:
1. agentprune   (Zhang et al., ICLR 2025 / arXiv:2410.02506): Spatial-temporal redundant edge pruning.
2. gptswarm     (Zhuge et al., ICML 2024): Optimizable directed agent graph with validation edge weights.
3. agentdropout (Wang et al., ACL 2025 / arXiv:2503.18891): Dynamic node + edge agent dropout.
4. masrouter    (Yue et al., ACL 2025): Query-complexity & budget-aware topology routing.
5. optima       (Chen et al., ICLR 2025): Token-compact structured dialogue & joint effectiveness-efficiency selection.
6. confrouter   (Uncertainty-Aware Adaptive MAS, Agrawal et al. EMNLP 2025 / Player-Coach paradigm):
                Entropy/margin-triggered conditional escalation WITHOUT Platt calibration,
                Ledoit-Wolf correlation discounting, or conservative RL regression penalties.
"""

import json
import math
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from multiagent.domain_prompts import (
    build_generator_system_prompt,
    extract_task_answer,
    extract_token_usage,
    get_domain_evaluators,
    get_task_type,
)
from multiagent.graph_dispatch_reliable import extract_score_and_choice


def _call_llm(llm: Any, system_prompt: str, user_prompt: str, max_tokens: Optional[int] = None) -> Tuple[str, int, int]:
    client = llm.bind(max_tokens=max_tokens) if (max_tokens and hasattr(llm, "bind")) else llm
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    resp = client.invoke(messages)
    txt = resp.content if hasattr(resp, "content") else str(resp)
    pt, ct = extract_token_usage(resp, prompt_fallback=system_prompt + " " + user_prompt)
    return txt, pt, ct


def _cosine_jaccard_similarity(t1: str, t2: str) -> float:
    w1 = set(re.findall(r"[a-zA-Z0-9_]{3,}", t1.lower()))
    w2 = set(re.findall(r"[a-zA-Z0-9_]{3,}", t2.lower()))
    if not w1 and not w2:
        return 1.0
    if not w1 or not w2:
        return 0.0
    return len(w1 & w2) / float(len(w1 | w2))


def _load_validation_role_utilities(artifacts_dir: str, dataset: str, domain: str) -> Dict[str, float]:
    """Loads disjoint Stage-1 validation accuracy utilities for GPTSwarm / AgentDropout without test leakage."""
    path = os.path.join(artifacts_dir, "gptswarm_edge_weights.json")
    dom_key = f"{dataset}_{domain}" if dataset == "mmlu" else dataset
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                data = json.load(f)
            if dom_key in data:
                return {str(k): float(v) for k, v in data[dom_key].items()}
        except Exception:
            pass
    return {}


def _gather_parallel_peer_critiques(
    llm: Any,
    eval_specs: List[Tuple[str, str]],
    prompt_text: str,
    ans0: str,
    txt0: str,
    task_type: str,
    max_tokens: int = 200,
    compact_prompt: bool = False,
) -> Tuple[List[Dict[str, Any]], int, int, int]:
    def _eval_one(spec: Tuple[str, str]):
        rname, rcrit = spec
        if compact_prompt:
            p = (
                f"Problem: {prompt_text[:900]}\nCandidate Answer: {ans0}\nRationale: {txt0[:450]}\n"
                f"Role ({rname}): Give concise verdict ('Correctness Score: X/10'), one key bug or OK, and if wrong give 'Suggested Choice: Y'."
            )
            sys_p = f"You are a concise {rname} reviewer ({rcrit}). Respond in <= 60 words."
        else:
            p = (
                f"{prompt_text}\n\nProposed Answer: {ans0}\nCandidate Derivation:\n{txt0[:700]}\n\n"
                f"Audit strictly according to {rname} ({rcrit}). "
                "Output 'Correctness Score: X/10' and if incorrect provide 'Suggested Choice: Y'."
            )
            sys_p = f"You are a specialist {rname} peer critic."
        txt, pt, ct = _call_llm(llm, sys_p, p, max_tokens=max_tokens)
        sc, sug = extract_score_and_choice(txt, rname)
        sc_val = float(sc) if sc is not None else 5.0
        if task_type == "mcq" and sug is not None and str(ans0).isdigit() and int(sug) != int(ans0):
            sc_val = min(sc_val, 4.0)
            ver = "REVISE"
        else:
            ver = "ACCEPT" if sc_val >= 6.5 else "REVISE"
        return {
            "evaluator_id": rname,
            "round": 0,
            "raw_score": sc_val,
            "verdict": ver,
            "suggested_choice": sug,
            "raw_text": txt[:350],
            "pt": pt,
            "ct": ct,
        }

    with ThreadPoolExecutor(max_workers=max(1, len(eval_specs))) as ex:
        rows = list(ex.map(_eval_one, eval_specs))

    pt_sum = sum(r.pop("pt") for r in rows)
    ct_sum = sum(r.pop("ct") for r in rows)
    return rows, pt_sum, ct_sum, len(rows)


def _synthesize_revision(
    llm: Any,
    gen_sys: str,
    prompt_text: str,
    ans0: str,
    txt0: str,
    kept_critiques: List[Dict[str, Any]],
    task_type: str,
) -> Tuple[str, str, int, int]:
    crit_block = "\n".join(
        f"- [{c['evaluator_id']} | score={c['raw_score']:.1f}/10 | verdict={c['verdict']}"
        + (f" | sug={c['suggested_choice']}" if c.get("suggested_choice") is not None else "")
        + f"]: {c['raw_text'][:220]}"
        for c in kept_critiques
    )
    rev_prompt = (
        f"Task:\n{prompt_text}\n\n"
        f"Initial Draft ({ans0}):\n{txt0[:750]}\n\n"
        f"Retained Peer Messages ({len(kept_critiques)}):\n{crit_block}\n\n"
        "Synthesize the retained peer feedback carefully and produce the final answer."
    )
    rtxt, rpt, rct = _call_llm(llm, gen_sys, rev_prompt)
    rans = extract_task_answer(rtxt, task_type) or ans0
    return rans, rtxt, rpt, rct


def run_2025_sota_baseline(
    method: str,
    llm: Any,
    prompt_text: str,
    dataset: str = "mmlu",
    domain: str = "formal_logic",
    artifacts_dir: str = "artifacts",
) -> Dict[str, Any]:
    """Executes one of the 6 2025-2026 SOTA multi-agent communication/routing baselines."""
    m_key = method.lower().strip()
    task_type = get_task_type(dataset)
    gen_sys = build_generator_system_prompt(task_type)
    eval_specs = get_domain_evaluators(dataset, domain)
    pt_total, ct_total, n_calls = 0, 0, 0
    decision_log: List[Dict[str, Any]] = []

    # Initial Draft A0
    txt0, pt, ct = _call_llm(llm, gen_sys, prompt_text)
    pt_total += pt
    ct_total += ct
    n_calls += 1
    ans0 = extract_task_answer(txt0, task_type)
    candidate_rounds = [{"round": 0, "answer": ans0, "raw_text": txt0, "timestamp": time.time()}]
    evaluators: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. AgentPrune (ICLR 2025): Spatial-temporal redundant edge pruning
    # ------------------------------------------------------------------
    if m_key == "agentprune":
        evals, ept, ect, ec = _gather_parallel_peer_critiques(
            llm, eval_specs, prompt_text, ans0, txt0, task_type, max_tokens=180
        )
        pt_total += ept
        ct_total += ect
        n_calls += ec
        evaluators.extend(evals)

        # Prune spatial edges whose critiques have high lexical + verdict redundancy
        kept = []
        pruned_names = []
        for ev in evals:
            redundant = False
            for k_ev in kept:
                sim = _cosine_jaccard_similarity(ev["raw_text"], k_ev["raw_text"])
                if sim >= 0.48 and ev["verdict"] == k_ev["verdict"] and ev.get("suggested_choice") == k_ev.get("suggested_choice"):
                    redundant = True
                    break
            if not redundant:
                kept.append(ev)
            else:
                pruned_names.append(ev["evaluator_id"])

        need_rev = any(e["verdict"] == "REVISE" for e in kept)
        if not need_rev:
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT", "pruned_edges": len(pruned_names)})
        else:
            decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE", "pruned_edges": len(pruned_names)})
            rans, rtxt, rpt, rct = _synthesize_revision(llm, gen_sys, prompt_text, ans0, txt0, kept, task_type)
            pt_total += rpt
            ct_total += rct
            n_calls += 1
            if rans != ans0:
                candidate_rounds.append({"round": 1, "answer": rans, "raw_text": rtxt, "timestamp": time.time()})

    # ------------------------------------------------------------------
    # 2. GPTSwarm (ICML 2024): Optimized DAG with validation edge probs
    # ------------------------------------------------------------------
    elif m_key == "gptswarm":
        edge_probs = _load_validation_role_utilities(artifacts_dir, dataset, domain)
        active_specs = [sp for sp in eval_specs if edge_probs.get(sp[0], 0.6) >= 0.45]
        if not active_specs:
            active_specs = eval_specs[:2]
        evals, ept, ect, ec = _gather_parallel_peer_critiques(
            llm, active_specs, prompt_text, ans0, txt0, task_type, max_tokens=200
        )
        pt_total += ept
        ct_total += ect
        n_calls += ec
        evaluators.extend(evals)

        weighted_sum, w_tot = 0.0, 0.0
        for ev in evals:
            w = max(0.1, edge_probs.get(ev["evaluator_id"], 0.6))
            weighted_sum += w * ev["raw_score"]
            w_tot += w
        mean_w_sc = weighted_sum / max(1e-6, w_tot)
        if mean_w_sc >= 7.0:
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT"})
        else:
            decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE"})
            rans, rtxt, rpt, rct = _synthesize_revision(llm, gen_sys, prompt_text, ans0, txt0, evals, task_type)
            pt_total += rpt
            ct_total += rct
            n_calls += 1
            if rans != ans0:
                candidate_rounds.append({"round": 1, "answer": rans, "raw_text": rtxt, "timestamp": time.time()})

    # ------------------------------------------------------------------
    # 3. AgentDropout (ACL 2025): Dynamic agent elimination + soft prune
    # ------------------------------------------------------------------
    elif m_key == "agentdropout":
        role_utils = _load_validation_role_utilities(artifacts_dir, dataset, domain)
        k_stage0 = max(2, min(len(eval_specs), math.ceil(len(eval_specs) * 0.75)))
        ranked_specs = sorted(eval_specs, key=lambda sp: role_utils.get(sp[0], 0.55), reverse=True)[:k_stage0]
        evals, ept, ect, ec = _gather_parallel_peer_critiques(
            llm, ranked_specs, prompt_text, ans0, txt0, task_type, max_tokens=180
        )
        pt_total += ept
        ct_total += ect
        n_calls += ec
        evaluators.extend(evals)

        # Dynamically drop neutral / lowest-salience agents (|score - 5.5| smallest)
        k_keep = max(1, math.ceil(len(evals) * 0.5))
        kept = sorted(evals, key=lambda e: abs(e["raw_score"] - 5.5), reverse=True)[:k_keep]
        if all(e["raw_score"] >= 6.5 for e in kept):
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT", "dropped": len(evals) - len(kept)})
        else:
            decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE", "dropped": len(evals) - len(kept)})
            rans, rtxt, rpt, rct = _synthesize_revision(llm, gen_sys, prompt_text, ans0, txt0, kept, task_type)
            pt_total += rpt
            ct_total += rct
            n_calls += 1
            if rans != ans0:
                candidate_rounds.append({"round": 1, "answer": rans, "raw_text": rtxt, "timestamp": time.time()})

    # ------------------------------------------------------------------
    # 4. MasRouter (ACL 2025): Query-complexity & budget-aware routing
    # ------------------------------------------------------------------
    elif m_key == "masrouter":
        router_prompt = (
            f"Query snippet: {prompt_text[:500]}\n"
            f"Draft Answer: {ans0}\n"
            "Classify task ambiguity/difficulty cleanly on ONE line as: "
            "'TIER: LOW' (routine, direct answer valid), 'TIER: MEDIUM' (needs 2-peer check), or 'TIER: HIGH' (complex, needs full debate)."
        )
        r_txt, rpt, rct = _call_llm(llm, "You are MasRouter, a cost-aware collaboration mode router.", router_prompt, max_tokens=40)
        pt_total += rpt
        ct_total += rct
        n_calls += 1

        upper_r = r_txt.upper()
        if "LOW" in upper_r:
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT", "tier": "LOW"})
        else:
            specs = eval_specs if "HIGH" in upper_r else eval_specs[:2]
            evals, ept, ect, ec = _gather_parallel_peer_critiques(
                llm, specs, prompt_text, ans0, txt0, task_type, max_tokens=180
            )
            pt_total += ept
            ct_total += ect
            n_calls += ec
            evaluators.extend(evals)
            if sum(1 for e in evals if e["verdict"] == "REVISE") == 0:
                decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT", "tier": "HIGH" if "HIGH" in upper_r else "MED"})
            else:
                decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE", "tier": "HIGH" if "HIGH" in upper_r else "MED"})
                rans, rtxt, rpt, rct = _synthesize_revision(llm, gen_sys, prompt_text, ans0, txt0, evals, task_type)
                pt_total += rpt
                ct_total += rct
                n_calls += 1
                if rans != ans0:
                    candidate_rounds.append({"round": 1, "answer": rans, "raw_text": rtxt, "timestamp": time.time()})

    # ------------------------------------------------------------------
    # 5. Optima (ICLR 2025): Compact communication + quality/token rank
    # ------------------------------------------------------------------
    elif m_key == "optima":
        compact_specs = eval_specs[:3]
        evals, ept, ect, ec = _gather_parallel_peer_critiques(
            llm, compact_specs, prompt_text, ans0, txt0, task_type, max_tokens=110, compact_prompt=True
        )
        pt_total += ept
        ct_total += ect
        n_calls += ec
        evaluators.extend(evals)

        mean_sc = sum(e["raw_score"] for e in evals) / max(1, len(evals))
        if mean_sc >= 7.2:
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT"})
        else:
            rans, rtxt, rpt, rct = _synthesize_revision(llm, gen_sys, prompt_text, ans0, txt0, evals, task_type)
            pt_total += rpt
            ct_total += rct
            n_calls += 1
            # Joint effectiveness vs token-efficiency ranking judge
            sel_prompt = (
                f"Compare Draft A ({ans0}) vs Compact Revision B ({rans}) for efficiency & validity.\n"
                f"Revision snippet: {rtxt[:400]}\nOutput ONLY 'PICK: A' or 'PICK: B'."
            )
            stxt, spt, sct = _call_llm(llm, "Select strictly higher accuracy-per-token candidate.", sel_prompt, max_tokens=20)
            pt_total += spt
            ct_total += sct
            n_calls += 1
            if "B" in stxt.upper() and rans != ans0:
                decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE"})
                candidate_rounds.append({"round": 1, "answer": rans, "raw_text": rtxt, "timestamp": time.time()})
            else:
                decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT"})

    # ------------------------------------------------------------------
    # 6. ConfRouter / UA-MAS (EMNLP 2025 / Player-Coach uncertainty gate)
    # ------------------------------------------------------------------
    elif m_key == "confrouter":
        # Sample a diverse second pass (slightly different framing) to measure raw agreement/entropy uncertainty
        alt_txt, apt, act = _call_llm(
            llm,
            gen_sys + " Verify every assumption from first principles.",
            prompt_text,
        )
        pt_total += apt
        ct_total += act
        n_calls += 1
        alt_ans = extract_task_answer(alt_txt, task_type)
        uncertain = (alt_ans != ans0)

        evaluators.append({
            "evaluator_id": "Player_2_Agreement",
            "round": 0,
            "raw_score": 3.5 if uncertain else 9.0,
            "verdict": "REVISE" if uncertain else "ACCEPT",
            "suggested_choice": int(alt_ans) if str(alt_ans).isdigit() else None,
            "raw_text": alt_txt[:300],
        })

        if not uncertain:
            decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT", "disagreement_index": 0.0, "mean_reliability": 0.9})
        else:
            # Escalate conditionally to Player-Coach metacognitive adjudication (without Platt/Sigma/RL penalty)
            coach_prompt = (
                f"Problem:\n{prompt_text}\n\nCandidate 1: {ans0}\nRationale 1: {txt0[:550]}\n\n"
                f"Candidate 2: {alt_ans}\nRationale 2: {alt_txt[:550]}\n\n"
                "As Metacognitive Coach, adjudicate which candidate is right or provide a corrected final answer."
            )
            ctxt, cpt, cct = _call_llm(llm, gen_sys, coach_prompt)
            pt_total += cpt
            ct_total += cct
            n_calls += 1
            cans = extract_task_answer(ctxt, task_type) or ans0
            decision_log.append({"round": 0, "action_id": 1, "action_name": "REVISE", "disagreement_index": 0.8, "mean_reliability": 0.4})
            if cans != ans0:
                candidate_rounds.append({"round": 1, "answer": cans, "raw_text": ctxt, "timestamp": time.time()})
    else:
        raise ValueError(f"Unknown 2025-2026 baseline '{method}'.")

    return {
        "_candidate_rounds": candidate_rounds,
        "_evaluator_reports": evaluators,
        "_decision_log": decision_log,
        "_prompt_tokens": pt_total,
        "_completion_tokens": ct_total,
        "_cumulative_tokens": pt_total + ct_total,
        "_n_llm_calls": n_calls,
    }
