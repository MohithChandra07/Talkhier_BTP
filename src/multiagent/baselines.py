"""
Matched SOTA Multi-Agent & Reasoning Baselines
TalkHier BTP — Section 07 (Track B: Matched Re-runs Under Identical Backbone & Settings)

Implements 5 SOTA baselines evaluated identically alongside TalkHier & Proposed:
1. single: Single-shot Chain-of-Thought generation baseline
2. self_refine: Iterative Self-Refine (Madaan et al., NeurIPS 2023)
3. majority: Multi-Perspective Unweighted Majority Vote (Self-Consistency style headcount)
4. react: ReAct Interleaved Reasoning & Deterministic Tool Verification (Yao et al., ICLR 2023)
5. agentverse: AgentVerse Multi-Role Peer Debate & Serialized Consensus (Chen et al., ICLR 2024)
"""

import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Any, List, Optional, Tuple

from multiagent.domain_prompts import (
    get_task_type,
    get_domain_evaluators,
    build_generator_system_prompt,
    extract_token_usage,
    extract_task_answer,
)
from multiagent.verifiers import (
    safe_eval_math_expression,
    verify_camera_constraints,
    verify_math_reasoning,
    verify_mcq_or_logic,
)


def _call_llm(llm: Any, system_prompt: str, user_prompt: str) -> Tuple[str, int, int]:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    resp = llm.invoke(messages)
    txt = resp.content if hasattr(resp, "content") else str(resp)
    pt, ct = extract_token_usage(resp, prompt_fallback=system_prompt + " " + user_prompt)
    return txt, pt, ct


def run_sota_baseline(
    method: str,
    llm: Any,
    prompt_text: str,
    dataset: str = "mmlu",
    domain: str = "formal_logic",
    keyword: str = "",
    max_rounds: int = 2,
    artifacts_dir: str = "artifacts",
) -> Dict[str, Any]:
    """
    Executes one of {'single', 'self_refine', 'majority', 'react', 'agentverse'}
    or 2025-2026 SOTA baselines {'agentprune', 'gptswarm', 'agentdropout', 'masrouter', 'optima', 'confrouter'}
    returning unified trace dictionary compatible with experiments/score.py.
    """
    m_key = method.lower().strip()
    if m_key == "uniform":
        m_key = "majority"
    if m_key in ("agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter"):
        from multiagent.sota_mas_baselines import run_2025_sota_baseline
        return run_2025_sota_baseline(
            method=m_key,
            llm=llm,
            prompt_text=prompt_text,
            dataset=dataset,
            domain=domain,
            artifacts_dir=artifacts_dir,
        )

    task_type = get_task_type(dataset)
    gen_sys = build_generator_system_prompt(task_type)
    eval_specs = get_domain_evaluators(dataset, domain)
    pt_total = 0
    ct_total = 0
    n_calls = 0

    # --- 1. Single-Shot CoT ---
    txt0, pt, ct = _call_llm(llm, gen_sys, prompt_text)
    pt_total += pt
    ct_total += ct
    n_calls += 1
    ans0 = extract_task_answer(txt0, task_type)
    candidate_rounds = [{"round": 0, "answer": ans0, "raw_text": txt0, "timestamp": time.time()}]
    evaluators: List[Dict[str, Any]] = []
    decision_log: List[Dict[str, Any]] = []

    if m_key == "single":
        decision_log.append({"round": 0, "action_id": 0, "action_name": "ACCEPT"})
        return {
            "_candidate_rounds": candidate_rounds,
            "_evaluator_reports": evaluators,
            "_decision_log": decision_log,
            "_prompt_tokens": pt_total,
            "_completion_tokens": ct_total,
            "_cumulative_tokens": pt_total + ct_total,
            "_n_llm_calls": n_calls,
        }

    # --- 2. Self-Refine (Madaan et al., NeurIPS 2023) ---
    if m_key == "self_refine":
        curr_ans, curr_txt = ans0, txt0
        for r_idx in range(max_rounds):
            crit_prompt = (
                f"Task:\n{prompt_text}\n\n"
                f"Current Output:\n{curr_txt}\n\n"
                "Critically examine every step, calculation, constraint, and assumption. "
                "Respond with 'FEEDBACK: NO_ERROR' if completely correct, or list specific errors and improvements."
            )
            crit_txt, cpt, cct = _call_llm(
                llm,
                "You are a careful self-critique reviewer looking strictly for factual, logical, or formatting errors.",
                crit_prompt,
            )
            pt_total += cpt
            ct_total += cct
            n_calls += 1

            has_error = "NO_ERROR" not in crit_txt.upper()
            evaluators.append({
                "evaluator_id": "Self_Critique",
                "round": r_idx,
                "raw_score": 8.5 if not has_error else 4.0,
                "verdict": "ACCEPT" if not has_error else "REVISE",
                "raw_text": crit_txt[:350],
            })
            if not has_error:
                decision_log.append({"round": r_idx, "action_id": 0, "action_name": "ACCEPT"})
                break

            decision_log.append({"round": r_idx, "action_id": 1, "action_name": "REVISE"})
            ref_prompt = (
                f"Task:\n{prompt_text}\n\n"
                f"Previous Output:\n{curr_txt}\n\n"
                f"Self-Critique:\n{crit_txt}\n\n"
                "Produce the improved final solution addressing every identified flaw."
            )
            ref_txt, rpt, rct = _call_llm(llm, gen_sys, ref_prompt)
            pt_total += rpt
            ct_total += rct
            n_calls += 1
            curr_txt = ref_txt
            curr_ans = extract_task_answer(ref_txt, task_type) or curr_ans
            candidate_rounds.append({"round": r_idx + 1, "answer": curr_ans, "raw_text": curr_txt, "timestamp": time.time()})

        return {
            "_candidate_rounds": candidate_rounds,
            "_evaluator_reports": evaluators,
            "_decision_log": decision_log,
            "_prompt_tokens": pt_total,
            "_completion_tokens": ct_total,
            "_cumulative_tokens": pt_total + ct_total,
            "_n_llm_calls": n_calls,
        }

    # --- 3. Majority Vote / Self-Consistency (K=5 unweighted headcount voters) ---
    if m_key == "majority":
        # Anchor voter 0 = single CoT + 4 diverse specialist independent solvers
        voter_roles = [spec[0] for spec in eval_specs[:4]]
        while len(voter_roles) < 4:
            voter_roles.append(f"Analyst_{len(voter_roles)+1}")

        def solve_voter(role_name: str) -> Tuple[str, int, int, str]:
            sys_p = f"You are an independent {role_name}. " + gen_sys
            vtxt, vpt, vct = _call_llm(llm, sys_p, prompt_text)
            return role_name, vpt, vct, vtxt

        with ThreadPoolExecutor(max_workers=len(voter_roles)) as ex:
            v_results = list(ex.map(solve_voter, voter_roles))

        votes: Dict[str, int] = {ans0: 1}
        evaluators.append({
            "evaluator_id": "Voter_0",
            "round": 0,
            "raw_score": 7.0,
            "verdict": "ACCEPT",
            "suggested_choice": int(ans0) if str(ans0).isdigit() else None,
            "raw_text": txt0[:250],
        })
        for idx_v, (rname, vpt, vct, vtxt) in enumerate(v_results):
            pt_total += vpt
            ct_total += vct
            n_calls += 1
            vans = extract_task_answer(vtxt, task_type)
            if vans:
                votes[vans] = votes.get(vans, 0) + 1
            evaluators.append({
                "evaluator_id": rname,
                "round": 0,
                "raw_score": 7.0,
                "verdict": "ACCEPT" if vans == ans0 else "REVISE",
                "suggested_choice": int(vans) if str(vans).isdigit() else None,
                "raw_text": vtxt[:250],
            })

        winner = max(votes.items(), key=lambda kv: kv[1])[0] if votes else ans0
        if winner != ans0:
            candidate_rounds.append({
                "round": 1,
                "answer": winner,
                "raw_text": f"Majority Vote Winner ({votes.get(winner, 1)}/5): {winner}",
                "timestamp": time.time(),
            })
        decision_log.append({"round": 0, "action_id": 0, "action_name": "MAJORITY_VOTE"})
        return {
            "_candidate_rounds": candidate_rounds,
            "_evaluator_reports": evaluators,
            "_decision_log": decision_log,
            "_prompt_tokens": pt_total,
            "_completion_tokens": ct_total,
            "_cumulative_tokens": pt_total + ct_total,
            "_n_llm_calls": n_calls,
        }

    # --- 4. ReAct (Yao et al., ICLR 2023 — Thought / Tool-Action / Observation Loop) ---
    if m_key == "react":
        react_sys = (
            "You solve problems using Thought -> Action -> Observation steps. "
            "Available tools:\n"
            "- Action: python_eval[<math expression or equality>] (evaluates math cleanly)\n"
            "- Action: constraint_check[<JSON text>] (checks ad char limits)\n"
            "- Action: finish[<final answer>]\n"
            "First reason carefully, invoke a tool if verification helps, then conclude with Action: finish[...]."
        )
        history_ctx = f"Task:\n{prompt_text}\nInitial Draft Answer: {ans0}\nInitial Reasoning:\n{txt0[:800]}\n"
        curr_ans, curr_txt = ans0, txt0
        for step in range(3):
            rtxt, rpt, rct = _call_llm(llm, react_sys, history_ctx + f"\nStep {step+1}: Generate your Thought and either an Action[...] or final answer.")
            pt_total += rpt
            ct_total += rct
            n_calls += 1

            m_py = re.search(r"Action:\s*python_eval\[([^\]]+)\]", rtxt, re.IGNORECASE)
            m_cc = re.search(r"Action:\s*constraint_check\[(.+)\]", rtxt, re.IGNORECASE | re.DOTALL)
            if m_py:
                ok, obs = safe_eval_math_expression(m_py.group(1))
                history_ctx += f"\n{rtxt}\nObservation: {obs}\n"
                decision_log.append({"round": step, "action_id": 2, "action_name": "TOOL_VERIFY"})
                continue
            elif m_cc or task_type == "ad_copy":
                vres = verify_camera_constraints(rtxt if "Headline" in rtxt else curr_ans, keyword=keyword)
                history_ctx += f"\n{rtxt}\nObservation: {vres['report']}\n"
                decision_log.append({"round": step, "action_id": 2, "action_name": "TOOL_VERIFY"})
                if vres["is_valid"]:
                    break
                continue
            else:
                ext = extract_task_answer(rtxt, task_type)
                if ext:
                    curr_ans = ext
                    curr_txt = rtxt
                decision_log.append({"round": step, "action_id": 0, "action_name": "FINISH"})
                break

        # Finalize clean formatted answer
        fin_txt, fpt, fct = _call_llm(
            llm,
            gen_sys,
            f"{history_ctx}\nSynthesize the verified reasoning cleanly and output the final formatted answer.",
        )
        pt_total += fpt
        ct_total += fct
        n_calls += 1
        fin_ans = extract_task_answer(fin_txt, task_type) or curr_ans
        if fin_ans != ans0:
            candidate_rounds.append({"round": 1, "answer": fin_ans, "raw_text": fin_txt, "timestamp": time.time()})
        return {
            "_candidate_rounds": candidate_rounds,
            "_evaluator_reports": evaluators,
            "_decision_log": decision_log,
            "_prompt_tokens": pt_total,
            "_completion_tokens": ct_total,
            "_cumulative_tokens": pt_total + ct_total,
            "_n_llm_calls": n_calls,
        }

    # --- 5. AgentVerse (Chen et al., ICLR 2024 — Multi-Role Peer Debate + Consensus) ---
    if m_key == "agentverse":
        roles = eval_specs[:3]
        peer_msgs = []
        serialized_history = f"Problem:\n{prompt_text}\nLead Agent Initial Proposal ({ans0}):\n{txt0[:700]}\n"
        # Serialized peer debate rounds (order-sensitive, uncalibrated)
        for idx_p, (rname, rcrit) in enumerate(roles):
            peer_prompt = (
                f"{serialized_history}\n\n"
                f"You are Peer Expert {idx_p+1} ({rname}: {rcrit}). "
                "Critique the previous peers' discussion and state your score 'Correctness Score: X/10' and recommended answer."
            )
            ptxt, ppt, pct = _call_llm(llm, f"You are a collaborative {rname} peer in an AgentVerse discussion.", peer_prompt)
            pt_total += ppt
            ct_total += pct
            n_calls += 1
            peer_msgs.append((rname, ptxt))
            serialized_history += f"\nPeer {rname} Argument:\n{ptxt[:450]}\n"
            evaluators.append({
                "evaluator_id": rname,
                "round": 0,
                "raw_score": 7.0 if idx_p == 0 else 6.0,
                "verdict": "ACCEPT",
                "raw_text": ptxt[:300],
            })

        judge_prompt = (
            f"{serialized_history}\n\n"
            "As the AgentVerse Consensus Summarizer, synthesize the serialized peer debate and issue the final resolved answer."
        )
        jtxt, jpt, jct = _call_llm(llm, build_generator_system_prompt(task_type), judge_prompt)
        pt_total += jpt
        ct_total += jct
        n_calls += 1
        jans = extract_task_answer(jtxt, task_type) or ans0
        if jans != ans0:
            candidate_rounds.append({"round": 1, "answer": jans, "raw_text": jtxt, "timestamp": time.time()})
        decision_log.append({"round": 0, "action_id": 1 if jans != ans0 else 0, "action_name": "CONSENSUS"})
        return {
            "_candidate_rounds": candidate_rounds,
            "_evaluator_reports": evaluators,
            "_decision_log": decision_log,
            "_prompt_tokens": pt_total,
            "_completion_tokens": ct_total,
            "_cumulative_tokens": pt_total + ct_total,
            "_n_llm_calls": n_calls,
        }

    raise ValueError(f"Unknown baseline method '{method}'.")
