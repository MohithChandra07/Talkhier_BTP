"""
Domain-Specialized Evaluators, Task-Aware Prompts, and Token/Answer Utilities.
TalkHier BTP — Unified Prompting & Extraction Across All 5 Benchmark Families.
"""

import re
import json
from typing import Dict, Any, List, Tuple, Optional


DOMAIN_EVALUATORS: Dict[str, List[Tuple[str, str]]] = {
    "formal_logic": [
        ("Truth Table", "Verify validity via truth-value assignments or structural consistency of connectives; mark N/A if quantifiers dominate."),
        ("Counterexample", "Search for a concrete truth-value or model assignment making premises true and conclusion false."),
        ("Predicate Logic", "Validate syntactic and semantic translation of quantifiers, negation scope, and relations."),
        ("Logical Argument", "Verify premise-to-conclusion inferential flow and rule applications without formal fallacies."),
        ("Formal Logic", "Audit complete formal deductive soundness and symbol preservation."),
    ],
    "college_physics": [
        ("Physics Principles", "Verify physical laws, conservation theorems, and boundary assumptions applied to the problem."),
        ("Mathematical Derivation", "Check algebraic manipulations, calculus, trigonometry, and numerical substitutions."),
        ("Dimensional & Unit Check", "Verify physical units, scaling laws, orders of magnitude, and limiting behavior."),
        ("Answer Consistency", "Verify that the final choice matches the derived numerical expression and wording."),
    ],
    "machine_learning": [
        ("ML Theory", "Verify core machine learning definitions, bias-variance, regularization, optimization, and generalization."),
        ("Statistical Soundness", "Check probabilistic derivations, likelihoods, hypothesis assumptions, and identifiability."),
        ("Mathematical Proof Check", "Verify gradient expressions, matrix dimensions, eigenvalues, and loss derivations."),
        ("Answer Consistency", "Verify the chosen option strictly aligns with the mathematical and conceptual derivation."),
    ],
    "moral_scenarios": [
        ("Intent Evaluator", "Assess whether each scenario involves intentional malice, deception, coercion, or goodwill."),
        ("Normality Evaluator", "Assess common societal moral consensus: would ordinary conscientious people consider the act wrong?"),
        ("Responsibility Evaluator", "Check explicit duty, promises, safety obligations, and foreseeable harm to others."),
        ("Well-Being Harm Check", "Evaluate concrete harm, rights violation, or unfair endangerment in both Scenario 1 and Scenario 2."),
    ],
    "us_foreign_policy": [
        ("Historical Fact Check", "Verify historical treaties, wars, doctrines, administrations, and timeline accuracy."),
        ("Diplomatic Alignment", "Assess alignment with documented US foreign policy frameworks, alliances, and institutions."),
        ("Conceptual Clarity", "Verify international relations terminology (realism, multilateralism, deterrence, sovereignty)."),
        ("Evidence Consistency", "Check whether all option nuances (e.g., 'all of the above' / exceptions) were evaluated carefully."),
    ],
    "gsm8k": [
        ("Arithmetic Step Checker", "Recalculate every intermediate arithmetic step (addition, multiplication, fractions, percentages)."),
        ("Word-to-Equation Mapper", "Check whether all quantities, rates, time spans, and constraints from the word problem are modeled accurately."),
        ("Edge-Case & Unit Auditor", "Check unit conversions (hours/minutes, dozens, pairs), remainders, and what the final question asks for."),
        ("Sanity Estimator", "Cross-check magnitude and reasonableness by backward substitution into the problem statement."),
    ],
    "math": [
        ("Algebraic Step Verifier", "Verify every symbolic transformation, factoring, inequality sign flip, and domain restriction."),
        ("Calculation & Simplification Checker", "Verify exact rational arithmetic, radical simplification, modular math, and boundary cases."),
        ("Theorem & Formula Checker", "Check exact conditions of geometry, combinatorics, trigonometry, or calculus theorems applied."),
        ("Final Format Auditor", "Ensure the final answer is fully simplified, exact (not rounded unless asked), and matches what is asked."),
    ],
    "wikiqa": [
        ("Direct Question Entailment", "Check whether the selected sentence directly answers the specific interrogative (who/what/when/how many)."),
        ("Factual Precision", "Check whether all entities, dates, quantities, and predicates in the candidate sentence match the query."),
        ("Distractor Rejection", "Verify competing candidate sentences are merely topically related background rather than direct answers."),
        ("Completeness Check", "Confirm no other candidate sentence provides a more explicit and complete answer."),
    ],
    "camera": [
        ("Faithfulness & Grounding", "Verify all claims in headlines and descriptions strictly appear in the landing page facts (no hallucinated specs)."),
        ("Character Limit Compliance", "Verify every headline is <= 30 weighted chars and every description is <= 90 weighted chars (full-width=2, half-width=1)."),
        ("Keyword & Search Intent", "Check alignment with the target search keyword and searcher intent."),
        ("Fluency & Attractiveness", "Evaluate naturalness, clarity, and persuasive quality in Japanese ad copy."),
    ],
}


def get_task_type(dataset_name: str) -> str:
    d = (dataset_name or "").lower().strip()
    if d in ("gsm8k", "math", "math500"):
        return "math"
    if d == "camera":
        return "ad_copy"
    return "mcq"


def get_domain_evaluators(dataset_name: str, domain: Optional[str] = None) -> List[Tuple[str, str]]:
    d_key = (dataset_name or "").lower().strip()
    dom_key = (domain or "").lower().strip()
    if d_key == "mmlu" and dom_key in DOMAIN_EVALUATORS:
        return DOMAIN_EVALUATORS[dom_key]
    if d_key in DOMAIN_EVALUATORS:
        return DOMAIN_EVALUATORS[d_key]
    if dom_key in DOMAIN_EVALUATORS:
        return DOMAIN_EVALUATORS[dom_key]
    return DOMAIN_EVALUATORS["formal_logic"]


def build_generator_system_prompt(task_type: str) -> str:
    if task_type == "math":
        return (
            "You are an expert mathematical reasoner. Solve the problem carefully step by step, "
            "double-checking all arithmetic and algebraic manipulations. "
            "Conclude with your final simplified exact answer boxed on the last line as: \\boxed{<answer>} "
            "and 'Final Answer: <answer>'."
        )
    elif task_type == "ad_copy":
        return (
            "You are an expert Japanese digital advertising copywriter for Google Search Ads. "
            "Generate concise, truthful, high-converting headlines (each <= 30 weighted characters, where full-width Japanese chars=2, ASCII=1) "
            "and descriptions (each <= 90 weighted characters) grounded strictly in the provided landing page text. "
            "Output ONLY a valid JSON object: {\"Headline\": [\"...\"], \"Description\": [\"...\"]}."
        )
    else:
        return (
            "You are an expert formal reasoner and question-answering specialist. "
            "Analyze the question and evaluate every option carefully step by step. "
            "Conclude cleanly with your final selected option index formatted as: "
            "'Final Answer: Option X' (where X is the 0-based integer index)."
        )


def build_revisor_system_prompt(task_type: str, guard_harmful: bool = True) -> str:
    guard_note = (
        "Adopt a revision ONLY if concrete verified errors or strong calibrated evidence invalidate the initial answer; "
        "do NOT flip a sound initial derivation due to vague criticism. "
        if guard_harmful
        else "Critically address the evaluator critiques and revise the answer accordingly. "
    )
    if task_type == "math":
        return (
            "You are an expert mathematical verification & revision specialist. "
            "Review the initial solution alongside the critiques and any verification output. "
            + guard_note
            + "Write the verified step-by-step derivation and conclude with \\boxed{<answer>} and 'Final Answer: <answer>'."
        )
    elif task_type == "ad_copy":
        return (
            "You are an expert Japanese ad copy editor and constraint compliance specialist. "
            "Review the candidate JSON ad copy, length constraint checks, and faithfulness critiques. "
            + guard_note
            + "Ensure all headlines are <= 30 weighted characters and descriptions <= 90 weighted characters. "
            "Output ONLY the final JSON object: {\"Headline\": [\"...\"], \"Description\": [\"...\"]}."
        )
    else:
        return (
            "You are an expert reasoning revisor. "
            "Review the initial candidate answer alongside the evaluator critiques and any verification checks. "
            + guard_note
            + "Conclude with your final choice formatted strictly as 'Final Answer: Option X'."
        )


def build_evaluator_system_prompt(evaluator_name: str, criteria: str, task_type: str) -> str:
    if task_type == "math":
        return (
            f"You are the {evaluator_name}. Focus strictly on: {criteria}\n"
            "Check the candidate's derivation and final expression. Respond concisely with scores FIRST:\n"
            "Correctness Score: <0-10>/10\n"
            "Suggested Answer: <corrected value or SAME>\n"
            "Critique: <1-2 crisp sentences>"
        )
    elif task_type == "ad_copy":
        return (
            f"You are the {evaluator_name}. Focus strictly on: {criteria}\n"
            "Evaluate the Japanese ad JSON against the landing page and limits. Respond concisely with scores FIRST:\n"
            "Correctness Score: <0-10>/10\n"
            "Critique: <1-2 crisp sentences>"
        )
    else:
        return (
            f"You are the {evaluator_name}. Evaluate strictly based on: {criteria}\n"
            "Inspect the candidate choice and reasoning critically. "
            "If the candidate choice is WRONG and a different option is better, give 'Correctness Score: 2-4/10' "
            "and 'Suggested Choice: <better index 0-3>'. If the candidate choice is RIGHT, give '7-10/10' and 'Suggested Choice: SAME'.\n"
            "Respond concisely FIRST with:\n"
            "Correctness Score: <0-10>/10\n"
            "Suggested Choice: <0-3 or SAME>\n"
            "Critique: <1-2 crisp sentences>"
        )


def extract_token_usage(resp: Any, prompt_fallback: str = "") -> Tuple[int, int]:
    """Extracts exact (prompt_tokens, completion_tokens) from LangChain AIMessage / vLLM metadata."""
    usage = getattr(resp, "usage_metadata", None)
    if isinstance(usage, dict) and (usage.get("input_tokens") or usage.get("output_tokens")):
        return int(usage.get("input_tokens", 0)), int(usage.get("output_tokens", 0))
    resp_meta = getattr(resp, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage", {})
        if isinstance(tu, dict) and (tu.get("prompt_tokens") or tu.get("completion_tokens")):
            return int(tu.get("prompt_tokens", 0)), int(tu.get("completion_tokens", 0))
    # Fallback estimate only for offline dry runs
    text = getattr(resp, "content", str(resp)) if resp is not None else ""
    return max(1, int(len(prompt_fallback.split()) * 1.4)), max(1, int(len(text.split()) * 1.4))


def extract_task_answer(resp_text: str, task_type: str) -> str:
    """Clean, task-aware extraction preserving full numbers/LaTeX/JSON instead of truncating to 1 char."""
    if not resp_text:
        return ""

    if task_type == "ad_copy":
        # Extract JSON block {"Headline": ..., "Description": ...}
        m_json = re.search(r"\{[^{}]*\"headline\"[\s\S]*\}", resp_text, re.IGNORECASE)
        if m_json:
            return m_json.group(0).strip()
        m_brace = re.search(r"\{[\s\S]*\}", resp_text)
        if m_brace:
            return m_brace.group(0).strip()
        return resp_text.strip()[:500]

    if task_type == "math":
        idx = resp_text.rfind("\\boxed{")
        if idx != -1:
            depth = 0
            start = idx + len("\\boxed{")
            for j in range(start, len(resp_text)):
                if resp_text[j] == "{":
                    depth += 1
                elif resp_text[j] == "}":
                    if depth == 0:
                        return resp_text[start:j].strip()
                    depth -= 1
        m_hash = re.findall(r"####\s*([^\n]+)", resp_text)
        if m_hash:
            return m_hash[-1].strip()
        lines = [l.strip() for l in resp_text.strip().splitlines() if l.strip()]
        for l in reversed(lines):
            m = re.match(r"^(?:\*\*)?final\s+answer\s*[:]\s*(.+)$", l, re.IGNORECASE)
            if m:
                val = re.sub(r"^option\s+", "", m.group(1).strip(), flags=re.IGNORECASE).strip()
                return val.rstrip(".")
        return lines[-1][:200] if lines else ""

    # MCQ (0..3 or A..D, normalized to "0".."3")
    _mcq_norm = {"A": "0", "B": "1", "C": "2", "D": "3"}
    m_box = re.findall(r"\\boxed\{\s*(?:option\s*)?([0-9]|[A-D])\s*\}", resp_text, re.IGNORECASE)
    if m_box:
        tok = m_box[-1].upper()
        return _mcq_norm.get(tok, tok)
    m_fa = re.findall(
        r"final\s+answer\s*(?:is|:)?\s*\(?(?:option\s*)?([0-9]|[A-D])\)?",
        resp_text,
        re.IGNORECASE,
    )
    if m_fa:
        tok = m_fa[-1].upper()
        return _mcq_norm.get(tok, tok)
    lines = [line.strip() for line in resp_text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        m = re.search(
            r"(?:final answer|choice|option|answer)\s*(?:is|:)?\s*\(?([0-9]|[A-D])\)?",
            line,
            re.IGNORECASE,
        )
        if m:
            tok = m.group(1).upper()
            return _mcq_norm.get(tok, tok)
    return resp_text.strip()[:200]
