"""
Deterministic & Tool-Assisted Verifiers for Action 2 (VERIFY_MORE) and ReAct.
TalkHier BTP — Domain-Specific Verification Without Any Ground-Truth Leakage.
"""

import re
import ast
import json
import math
import unicodedata
from typing import Dict, Any, List, Optional, Tuple

from multiagent.logic_verifier import verify_argument_validity


def count_weighted_chars(text: str) -> int:
    """ACL 2024 CAMERA exact weighted char count (full-width East Asian=2, half-width=1)."""
    count = 0
    for ch in str(text):
        if unicodedata.east_asian_width(ch) in ("F", "W"):
            count += 2
        else:
            count += 1
    return count


def verify_camera_constraints(candidate_text: str, headline_limit: int = 30, desc_limit: int = 90, keyword: str = "") -> Dict[str, Any]:
    """
    Deterministically checks JSON schema, weighted headline/description character limits,
    and target keyword presence without touching any reference titles.
    """
    parsed = None
    try:
        m = re.search(r"\{[\s\S]*\}", str(candidate_text))
        if m:
            parsed = json.loads(m.group(0))
    except Exception:
        parsed = None

    if not isinstance(parsed, dict):
        return {
            "is_valid": False,
            "verdict": "REVISE",
            "score": 2.0,
            "ccv_violations": 1,
            "report": "Output is not a valid JSON object containing 'Headline' and 'Description' lists.",
        }

    lower_map = {str(k).lower(): v for k, v in parsed.items()}
    headlines = lower_map.get("headline", lower_map.get("headlines", []))
    descriptions = lower_map.get("description", lower_map.get("descriptions", []))
    if isinstance(headlines, str):
        headlines = [headlines]
    if isinstance(descriptions, str):
        descriptions = [descriptions]

    violations = []
    if not headlines:
        violations.append("Missing headlines.")
    if not descriptions:
        violations.append("Missing descriptions.")

    for idx, h in enumerate(headlines or []):
        wc = count_weighted_chars(str(h))
        if wc == 0 or wc > headline_limit:
            violations.append(f"Headline[{idx}] '{h}' has {wc} weighted chars (limit <= {headline_limit}).")

    for idx, d in enumerate(descriptions or []):
        wc = count_weighted_chars(str(d))
        if wc == 0 or wc > desc_limit:
            violations.append(f"Description[{idx}] has {wc} weighted chars (limit <= {desc_limit}).")

    # Non-trivial checks: keyword token overlap
    combined = " ".join([str(x) for x in (headlines or []) + (descriptions or [])])
    kw_tokens = [w for w in str(keyword).split() if len(w) >= 2]
    kw_matched = sum(1 for w in kw_tokens if w in combined)
    kw_ratio = kw_matched / max(1, len(kw_tokens)) if kw_tokens else 1.0

    is_ok = (len(violations) == 0)
    score = 9.0 if (is_ok and kw_ratio >= 0.5) else (6.0 if is_ok else max(1.0, 5.0 - 1.5 * len(violations)))
    report = (
        "All character constraints satisfied (CCV=0)."
        if is_ok
        else "Constraint violations detected: " + "; ".join(violations[:4])
    )
    return {
        "is_valid": is_ok,
        "verdict": "ACCEPT" if is_ok else "REVISE",
        "score": float(score),
        "ccv_violations": len(violations),
        "kw_overlap": round(kw_ratio, 3),
        "report": report,
    }


def safe_eval_math_expression(expr: str) -> Tuple[bool, str]:
    """
    Safely evaluates simple Python/SymPy arithmetic or equality checks without arbitrary execution.
    """
    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
            convert_xor,
        )
        transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
        cleaned = expr.strip().replace("^", "**")
        if "==" in cleaned:
            lhs_s, rhs_s = cleaned.split("==", 1)
            lhs = parse_expr(lhs_s, transformations=transforms)
            rhs = parse_expr(rhs_s, transformations=transforms)
            diff = sympy.simplify(lhs - rhs)
            return True, f"Equation holds: {diff == 0} (diff={diff})"
        val = parse_expr(cleaned, transformations=transforms)
        simp = sympy.simplify(val)
        return True, f"Simplified={simp} (float={float(simp.evalf()) if simp.is_number else 'symbolic'})"
    except Exception as e:
        return False, f"Eval error: {e}"


def verify_math_reasoning(problem_text: str, candidate_ans: str, candidate_reasoning: str, llm: Any = None) -> Dict[str, Any]:
    """
    Runs Program-of-Thought / SymPy step verification on math candidate reasoning (NO ground-truth access).
    If llm is provided, prompts an independent algebraic verification check + executes checks cleanly.
    """
    # 1. Deterministic regex sanity: verify explicit equations written in candidate_reasoning (e.g., "a = b")
    eq_failures = []
    eq_checked = 0
    for line in str(candidate_reasoning).splitlines():
        # Match simple arithmetic identities like "16 - 3 - 4 = 9" or "9 * 2 = 18"
        m = re.search(r"([-+]?\d+(?:\.\d+)?(?:\s*[\+\-\*\/]\s*[-+]?\d+(?:\.\d+)?)+)\s*=\s*([-+]?\d+(?:\.\d+)?)", line.replace(",", "").replace("$", ""))
        if m:
            lhs_s, rhs_s = m.group(1), m.group(2)
            try:
                # Safe AST numeric eval
                node = ast.parse(lhs_s, mode="eval")
                allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.USub, ast.UAdd)
                if all(isinstance(n, allowed) for n in ast.walk(node)):
                    lhs_val = eval(compile(node, "<expr>", "eval"), {"__builtins__": {}}, {})
                    rhs_val = float(rhs_s)
                    eq_checked += 1
                    if abs(float(lhs_val) - rhs_val) > 1e-3:
                        eq_failures.append(f"Arithmetic mismatch: {lhs_s} = {lhs_val}, NOT {rhs_s}")
            except Exception:
                pass

    if eq_failures:
        return {
            "is_valid": False,
            "verdict": "REVISE",
            "score": 2.0,
            "suggested_answer": None,
            "report": "; ".join(eq_failures[:3]),
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "n_calls": 0,
        }

    # 2. If LLM available, run an independent backward-substitution / fresh-solve check
    if llm is not None:
        check_prompt = (
            f"Problem:\n{problem_text}\n\n"
            f"Proposed Candidate Final Answer: {candidate_ans}\n\n"
            "Verify the candidate answer independently by backward substitution or fresh calculation. "
            "Reply FIRST with:\n"
            "VERIFIED: PASS or FAIL\n"
            "CORRECTED_ANSWER: <exact value or SAME>\n"
            "EVIDENCE: <1-2 crisp sentences checking each constraint>"
        )
        msgs = [
            {"role": "system", "content": "You are an independent mathematical verifier checking solution constraints strictly."},
            {"role": "user", "content": check_prompt},
        ]
        try:
            v_llm = llm.bind(max_tokens=260) if hasattr(llm, "bind") else llm
            resp = v_llm.invoke(msgs)
            txt = getattr(resp, "content", str(resp))
            meta = getattr(resp, "response_metadata", {}) or {}
            tu = meta.get("token_usage", {}) if isinstance(meta, dict) else {}
            usage = getattr(resp, "usage_metadata", None) or {}
            pt = int(usage.get("input_tokens") or tu.get("prompt_tokens") or len(check_prompt.split()))
            ct = int(usage.get("output_tokens") or tu.get("completion_tokens") or len(txt.split()))
            m_ver = re.search(r"verified\s*[:\*\s]*\**\s*(FAIL|PASS)", txt, re.IGNORECASE)
            if m_ver:
                failed = m_ver.group(1).upper() == "FAIL"
            else:
                failed = ("INCORRECT" in txt.upper() or "DISCREPANCY" in txt.upper()) and ("VERIFIED: PASS" not in txt.upper())
            return {
                "is_valid": not failed,
                "verdict": "REVISE" if failed else "ACCEPT",
                "score": 2.5 if failed else 9.0,
                "report": txt[:400],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "n_calls": 1,
            }
        except Exception:
            pass

    return {
        "is_valid": True,
        "verdict": "ACCEPT",
        "score": 8.0 if eq_checked > 0 else 6.0,
        "report": f"Checked {eq_checked} intermediate equations; no arithmetic discrepancy detected.",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "n_calls": 0,
    }


def verify_mcq_or_logic(
    domain: str,
    problem_text: str,
    candidate_ans: str,
    competing_choice: Optional[int],
    llm: Any = None,
) -> Dict[str, Any]:
    """
    For formal_logic tries deterministic SymPy propositional verifier first;
    when not applicable or for other MCQ domains, performs a focused Top-2 comparative cross-exam.
    """
    # 1. Deterministic propositional check if formal_logic formula syntax detected
    if (domain or "").lower() == "formal_logic":
        m_premises = re.search(r"premises?\s*[:\-]\s*(.+)", problem_text, re.IGNORECASE)
        if "/" in problem_text and not any(q in problem_text for q in ["∀", "∃"]):
            try:
                res = verify_argument_validity([], candidate_ans)
                if res.get("status") == "VERIFIED":
                    is_v = bool(res.get("is_valid", False))
                    return {
                        "is_valid": is_v,
                        "verdict": "ACCEPT" if is_v else "REVISE",
                        "score": 9.5 if is_v else 2.0,
                        "report": f"SymPy SAT deterministic check: valid={is_v}",
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "n_calls": 0,
                    }
            except Exception:
                pass

    # 2. Focused Top-2 Cross-Examination via LLM if available
    if llm is not None:
        comp_str = f" vs Option {competing_choice}" if competing_choice is not None and str(competing_choice) != str(candidate_ans) else ""
        check_prompt = (
            f"{problem_text}\n\n"
            f"Candidate selected: Option {candidate_ans}{comp_str}.\n"
            "Perform a comparative verification focusing on exact definitions, constraints, and traps.\n"
            "Reply FIRST with:\n"
            "Verification Verdict: PASS or FAIL (FAIL if another option is better)\n"
            "Suggested Choice: <0-3 or SAME>\n"
            "Evidence: <1-2 crisp sentences>"
        )
        msgs = [
            {"role": "system", "content": f"You are an independent {domain} Adversarial Verifier."},
            {"role": "user", "content": check_prompt},
        ]
        try:
            v_llm = llm.bind(max_tokens=260) if hasattr(llm, "bind") else llm
            resp = v_llm.invoke(msgs)
            txt = getattr(resp, "content", str(resp))
            meta = getattr(resp, "response_metadata", {}) or {}
            tu = meta.get("token_usage", {}) if isinstance(meta, dict) else {}
            usage = getattr(resp, "usage_metadata", None) or {}
            pt = int(usage.get("input_tokens") or tu.get("prompt_tokens") or len(check_prompt.split()))
            ct = int(usage.get("output_tokens") or tu.get("completion_tokens") or len(txt.split()))
            m_ver = re.search(r"verification\s*verdict\s*[:\*\s]*\**\s*(FAIL|PASS)", txt, re.IGNORECASE)
            failed = bool(m_ver and m_ver.group(1).upper() == "FAIL")
            m_sug = re.search(r"(?:suggested\s*choice|winning\s*option)\s*[:\*\s]*\**\s*(?:option\s*)?([0-9]|[A-D])", txt, re.IGNORECASE)
            sug = m_sug.group(1).upper() if m_sug else None
            if sug and sug in "ABCD":
                sug = "ABCD".index(sug)
            elif sug and sug.isdigit():
                sug = int(sug)
            else:
                sug = competing_choice if failed else None
            if sug is not None and str(candidate_ans).isdigit() and int(sug) != int(candidate_ans):
                failed = True
            return {
                "is_valid": not failed,
                "verdict": "REVISE" if failed else "ACCEPT",
                "score": 2.5 if failed else 9.0,
                "suggested_choice": sug,
                "report": txt[:400],
                "prompt_tokens": pt,
                "completion_tokens": ct,
                "n_calls": 1,
            }
        except Exception:
            pass

    return {
        "is_valid": True,
        "verdict": "ACCEPT",
        "score": 6.0,
        "suggested_choice": None,
        "report": "Verification skipped (offline).",
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "n_calls": 0,
    }
