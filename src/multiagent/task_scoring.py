"""
Shared Benchmark Scoring & Text Metric Engine (Zero Duplication Across Calibration, Eval, and Stats)
Supports all 5 benchmark families: MMLU (MCQ), WikiQA (MCQ + ROUGE-1/2/L),
CAMERA (Japanese BLEU-4, char ROUGE-1/L, CCV, Grounding), GSM8K (numeric), MATH (SymPy equivalence).
"""

import re
import json
from typing import Any, Dict, List, Optional, Tuple
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

from multiagent.verifiers import count_weighted_chars

class _JPCharTokenizer:
    """Character-level tokenizer for Japanese text so rouge_score preserves CJK glyphs."""

    def tokenize(self, text: str) -> List[str]:
        return [ch for ch in str(text).strip() if not ch.isspace()]


_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
_JP_ROUGE = rouge_scorer.RougeScorer(["rouge1", "rougeL"], tokenizer=_JPCharTokenizer())
_SMOOTH = SmoothingFunction().method1


def _jp_char_tokens(text: str) -> str:
    """Space-separates non-whitespace characters."""
    return " ".join(ch for ch in str(text).strip() if not ch.isspace())


def compute_text_rouge_en(prediction_text: str, reference_text: str) -> Dict[str, float]:
    sc = _ROUGE.score(str(reference_text), str(prediction_text))
    return {
        "rouge1": float(sc["rouge1"].fmeasure),
        "rouge2": float(sc["rouge2"].fmeasure),
        "rougeL": float(sc["rougeL"].fmeasure),
    }


def extract_camera_ad_fields(prediction_text: str) -> Tuple[List[str], List[str], bool]:
    """Parses Headline and Description lists from JSON or fallback lines."""
    if not prediction_text:
        return [], [], False
    try:
        m = re.search(r"\{[\s\S]*\}", str(prediction_text))
        if m:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                lmap = {str(k).lower(): v for k, v in obj.items()}
                hl = lmap.get("headline", lmap.get("headlines", []))
                ds = lmap.get("description", lmap.get("descriptions", []))
                if isinstance(hl, str):
                    hl = [hl]
                if isinstance(ds, str):
                    ds = [ds]
                return [str(x).strip() for x in (hl or []) if str(x).strip()], [
                    str(x).strip() for x in (ds or []) if str(x).strip()
                ], True
    except Exception:
        pass
    lines = [l.strip() for l in str(prediction_text).splitlines() if l.strip()]
    return (lines[:1], lines[1:2], False) if lines else ([], [], False)


def score_camera_item(
    prediction_text: str,
    references: List[str],
    keyword: str = "",
    headline_limit: int = 30,
    desc_limit: int = 90,
) -> Dict[str, Any]:
    """Computes CAMERA metrics matching ACL 2024 & TalkHier Table I."""
    headlines, descriptions, valid_json = extract_camera_ad_fields(prediction_text)
    cand_hl = headlines[0] if headlines else str(prediction_text)[:120]
    refs = [r for r in (references or []) if r and str(r).strip()]
    if not refs:
        refs = [cand_hl]

    # Multi-reference character-level BLEU-4 & ROUGE-1/L
    hyp_chars = list(re.sub(r"\s+", "", cand_hl))
    ref_chars_list = [list(re.sub(r"\s+", "", r)) for r in refs if re.sub(r"\s+", "", r)]
    bleu4 = 0.0
    if hyp_chars and ref_chars_list:
        try:
            bleu4 = float(sentence_bleu(ref_chars_list, hyp_chars, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=_SMOOTH))
        except Exception:
            bleu4 = 0.0

    best_r1 = 0.0
    best_rl = 0.0
    for r in refs:
        sc = _JP_ROUGE.score(str(r), cand_hl)
        best_r1 = max(best_r1, float(sc["rouge1"].fmeasure))
        best_rl = max(best_rl, float(sc["rougeL"].fmeasure))

    # Character Constraint Violation (CCV): headlines <= 30, descriptions <= 90 weighted chars
    hl_ok = bool(headlines) and all(0 < count_weighted_chars(h) <= headline_limit for h in headlines)
    ds_ok = True if not descriptions else all(0 < count_weighted_chars(d) <= desc_limit for d in descriptions)
    ccv = 0 if (valid_json and hl_ok and ds_ok) else 1

    # Keyword faithfulness
    combined = " ".join(headlines + descriptions)
    kw_tokens = [w for w in str(keyword).split() if len(w) >= 2]
    kw_cov = (sum(1 for w in kw_tokens if w in combined) / len(kw_tokens)) if kw_tokens else 1.0

    # Strict pass for binary task evaluation (zero violation + non-trivial relevance)
    is_pass = (ccv == 0) and (best_r1 >= 0.12 or kw_cov >= 0.5)
    return {
        "is_correct": is_pass,
        "bleu4": bleu4,
        "rouge1": best_r1,
        "rougeL": best_rl,
        "ccv": ccv,
        "kw_coverage": kw_cov,
        "valid_json": int(valid_json),
    }


def extract_math_prediction(raw_text: str, fallback: Any = "") -> str:
    """Extracts complete final numeric or LaTeX math answer from raw_text."""
    if not raw_text:
        return str(fallback) if fallback is not None else ""
    idx = raw_text.rfind("\\boxed{")
    if idx != -1:
        depth = 0
        start = idx + len("\\boxed{")
        for j in range(start, len(raw_text)):
            if raw_text[j] == "{":
                depth += 1
            elif raw_text[j] == "}":
                if depth == 0:
                    return raw_text[start:j].strip()
                depth -= 1

    lines = [l.strip() for l in raw_text.strip().splitlines() if l.strip()]
    for l in reversed(lines):
        m = re.match(r"^(?:\*\*)?final\s+answer\s*[:]\s*(.+)$", l, re.IGNORECASE)
        if m:
            rhs = m.group(1).strip().rstrip(".")
            m_paren = re.search(
                r"(?:which is|replaced by|correct answer is|corresponds to|is the \w+|being|answer is)\s*(?:\\\(|\\$)?\s*(.+?)(?:\\\)|\\$|\)\.?$|$)",
                rhs,
                re.IGNORECASE,
            )
            if m_paren and "Option" not in m_paren.group(1):
                val = m_paren.group(1).strip().rstrip(".").rstrip(")")
                if val.upper() != "X":
                    return val
            m_comma = re.match(r"^option\s+[0-9A-D],\s*(.+)$", rhs, re.IGNORECASE)
            if m_comma:
                return m_comma.group(1).strip()
            if re.match(r"^option\s+(?:[A-DX]|[1-4]\s*\(assuming[^)]*\))$", rhs, re.IGNORECASE):
                pre = raw_text[: raw_text.rfind(l)].strip()
                last_lines = [pl.strip() for pl in pre.splitlines() if pl.strip()]
                last_chunk = " ".join(last_lines[-2:]) if last_lines else pre[-200:]
                m_disp = re.findall(r"\\\[(.*?)\\\]", last_chunk, re.DOTALL)
                if m_disp:
                    expr = m_disp[-1].strip()
                    return expr.split("=")[-1].strip() if "=" in expr else expr
                m_is = re.findall(r"(?:is|=)\s*(?:\\\(|\\$)?([^.,;\n$]+)", last_chunk)
                if m_is:
                    return m_is[-1].strip()
            return re.sub(r"^option\s+", "", rhs, flags=re.IGNORECASE).strip()

    return str(fallback) if fallback is not None else ""


def _latex_to_sympy_str(s: str) -> str:
    s = str(s).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\(", "").replace("\\)", "").replace("$", "").replace("\\,", "").replace(" ", "")
    s = s.replace("π", "\\pi").replace("\\pi", "pi")
    s = re.sub(r"√(\d+)", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt(\d)", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\d?frac(\d)(\d)", r"((\1)/(\2))", s)
    s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
    return s.replace("^\\circ", "").replace("°", "").rstrip("\\").rstrip(".")


def is_math_answer_correct(prediction: Any, ground_truth: Any, task_type: str = "gsm8k") -> bool:
    if ground_truth is None or prediction is None:
        return False
    p_raw = str(prediction).strip()
    g_raw = str(ground_truth).strip()

    if task_type == "gsm8k":
        try:
            g_val = float(g_raw.replace(",", "").strip())
            nums = re.findall(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?", p_raw)
            if nums:
                return abs(float(nums[-1].replace(",", "")) - g_val) < 1e-6
        except Exception:
            pass
        return p_raw.lower() == g_raw.lower()

    p_clean = re.sub(r"\s+(?:inches|miles|hours|minutes|bolts|gold coins|mph|%)\.?$", "", p_raw, flags=re.IGNORECASE)
    ps, gs = _latex_to_sympy_str(p_clean), _latex_to_sympy_str(g_raw)
    if ps.lower() == gs.lower():
        return True
    if "=" in gs and "=" not in ps and ps.lower() == gs.split("=")[-1].lower():
        return True
    if "," in gs and "," in ps and not ps.startswith("(") and not gs.startswith("("):
        p_parts = sorted(_latex_to_sympy_str(x) for x in p_clean.split(","))
        g_parts = sorted(_latex_to_sympy_str(x) for x in g_raw.split(","))
        if p_parts == g_parts:
            return True
    if ps.startswith("(") and gs.startswith("(") and ps.endswith(")") and gs.endswith(")"):
        pp, gp = ps[1:-1].split(","), gs[1:-1].split(",")
        if len(pp) == len(gp) and all(is_math_answer_correct(a, b, task_type="math") for a, b in zip(pp, gp)):
            return True

    try:
        import sympy
        from sympy.parsing.sympy_parser import (
            parse_expr,
            standard_transformations,
            implicit_multiplication_application,
            convert_xor,
        )
        transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
        pe = parse_expr(ps.replace(",", ""), local_dict={"i": sympy.I, "pi": sympy.pi}, transformations=transforms)
        ge = parse_expr(gs.replace(",", ""), local_dict={"i": sympy.I, "pi": sympy.pi}, transformations=transforms)
        if sympy.simplify(pe - ge) == 0:
            return True
    except Exception:
        pass

    try:
        g_num = float(re.sub(r"\^\\circ|°|\$", "", g_raw).replace(",", "").strip())
        nums = re.findall(r"[-+]?\d+(?:,\d+)*(?:\.\d+)?", p_clean)
        if len(nums) == 1 and re.match(r"^[-+]?\d+(?:,\d+)*(?:\.\d+)?$", p_clean.replace("$", "").strip()):
            return abs(float(nums[0].replace(",", "")) - g_num) < 1e-6
    except Exception:
        pass
    return False


def is_mcq_answer_correct(prediction: Any, ground_truth: Any) -> bool:
    if ground_truth is None or prediction is None:
        return False
    pred_str = str(prediction).strip().upper()
    gt_str = str(ground_truth).strip().upper()
    if pred_str == gt_str:
        return True
    letters = "ABCD"
    if len(gt_str) == 1 and gt_str in letters:
        if pred_str.startswith(gt_str) or f"({gt_str})" in pred_str or f"OPTION {gt_str}" in pred_str or f"CHOICE {gt_str}" in pred_str:
            return True
    if gt_str.isdigit() and 0 <= int(gt_str) < 4:
        gt_letter = letters[int(gt_str)]
        if pred_str == gt_letter or pred_str.startswith(gt_letter) or f"({gt_letter})" in pred_str or f"OPTION {gt_letter}" in pred_str:
            return True
        if f"OPTION {gt_str}" in pred_str or f"CHOICE {gt_str}" in pred_str or f"({gt_str})" in pred_str or pred_str.startswith(gt_str):
            return True
    if pred_str in letters and gt_str.isdigit() and letters.find(pred_str) == int(gt_str):
        return True
    return False


def evaluate_trace_round(
    dataset_key: str,
    candidate_ans: Any,
    raw_text: str,
    ground_truth: Any,
    references: Optional[List[str]] = None,
    keyword: str = "",
) -> Dict[str, Any]:
    """Unified evaluator for a single round (A0 or Final) across all 5 benchmark datasets."""
    ds = (dataset_key or "").lower().strip()
    if ds in ("gsm8k", "math", "math500"):
        pred = extract_math_prediction(raw_text, candidate_ans) if raw_text else str(candidate_ans or "")
        ok = is_math_answer_correct(pred, ground_truth, task_type="gsm8k" if ds == "gsm8k" else "math")
        return {"is_correct": ok, "extracted": pred}
    if ds == "camera":
        txt = str(candidate_ans or "") if "{" in str(candidate_ans or "") else str(raw_text or candidate_ans or "")
        return score_camera_item(txt, references or ([str(ground_truth)] if ground_truth else []), keyword=keyword)
    ok = is_mcq_answer_correct(candidate_ans, ground_truth)
    return {"is_correct": ok, "extracted": str(candidate_ans or "")}
