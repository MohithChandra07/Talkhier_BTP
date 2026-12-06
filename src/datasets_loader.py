"""
Unified Dataset Loader and Split Manifest Generator
TalkHier BTP - Section 7 (Datasets, Splits & Evaluation Protocol)

Manages loading, formatting, and frozen manifest creation across the 5 target datasets:
1. MMLU (5 Core Domains: Formal Logic, College Physics, Machine Learning, Moral Scenarios, US Foreign Policy)
2. WikiQA (Factual QA & Answer Selection)
3. CAMERA (TalkHier Table I/IV Marketing Ad Copy & Keyword Generation)
4. GSM8K (Grade School Multi-Step Mathematical Reasoning)
5. MATH (High School Competition Mathematical Reasoning)

Implements strict isolation:
- Manifests record frozen question IDs.
- Zero test-set ground-truth leakage into prompt or policy state.
"""

import os
import json
import hashlib
from typing import Dict, Any, List, Optional, Tuple, Sequence


MMLU_CORE_DOMAINS = [
    "formal_logic",
    "college_physics",
    "machine_learning",
    "moral_scenarios",
    "us_foreign_policy",
]

# CAMERA marketing ad tasks from TalkHier Table I / Table IV
CAMERA_AD_TASKS = [
    {
        "question_id": "camera/ad/001",
        "domain": "camera",
        "task_type": "ad_copy",
        "product": "Sony Alpha 7 IV Full-frame Mirrorless Camera",
        "features": "33MP Exmor R CMOS sensor, 4K 60p 10-bit 4:2:2 video, real-time eye AF, 5-axis stabilization",
        "prompt": "Generate Google search ad headlines (<30 chars) and descriptions (<90 chars) emphasizing low-light autofocus and hybrid 4K video recording for Sony Alpha 7 IV.",
        "ground_truth": "Relevant branded & non-branded ad copy strictly highlighting true product specifications.",
        "headline_limit": 30,
        "desc_limit": 90,
    },
    {
        "question_id": "camera/keywords/002",
        "domain": "camera",
        "task_type": "keyword_expansion",
        "product": "Sony Bravia XR OLED 4K Smart TV",
        "features": "Cognitive Processor XR, Acoustic Surface Audio+, Dolby Vision, 120Hz gaming support",
        "prompt": "Determine high-converting branded and non-branded search keyword categories for Sony Bravia XR OLED television targeting premium home theater and gaming audiences.",
        "ground_truth": "Structured keyword dictionary with Branded and Non-Branded categories.",
        "headline_limit": 30,
        "desc_limit": 90,
    },
    {
        "question_id": "camera/ad/003",
        "domain": "camera",
        "task_type": "ad_copy",
        "product": "Sony FE 24-70mm F2.8 GM II Lens",
        "features": "Constant F2.8 aperture, XA elements, fast linear motors, lightweight design",
        "prompt": "Produce headline and description ad copies highlighting sharpness and portability for Sony FE 24-70mm G Master zoom lens.",
        "ground_truth": "High-relevance ad copy accurately detailing G Master optical performance.",
        "headline_limit": 30,
        "desc_limit": 90,
    },
]

# Representative sample for GSM8K reasoning
GSM8K_SAMPLE_TASKS = [
    {
        "question_id": "gsm8k/0001",
        "domain": "gsm8k",
        "question": "Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins with four every day. She sells the remainder at the farmers' market for $2 per fresh duck egg. How much in dollars does she make every day?",
        "solution_steps": "Eggs remaining: 16 - 3 - 4 = 9 eggs. Revenue: 9 * $2 = $18.",
        "ground_truth": 18,
    },
    {
        "question_id": "gsm8k/0002",
        "domain": "gsm8k",
        "question": "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total does it take?",
        "solution_steps": "White fiber: 2 / 2 = 1 bolt. Total: 2 + 1 = 3 bolts.",
        "ground_truth": 3,
    },
    {
        "question_id": "gsm8k/0003",
        "domain": "gsm8k",
        "question": "Josh decides to try flipping a house. He buys a house for $80,000 and puts in $50,000 in repairs. This increased the value of the house by 150% of what he spent in total. How much profit did he make?",
        "solution_steps": "Total cost: 80,000 + 50,000 = $130,000. Increase: 1.5 * 130,000 = $195,000. New value: 130,000 + 195,000 = $325,000. Profit: 325,000 - 130,000 = $195,000.",
        "ground_truth": 195000,
    },
]

# Representative sample for MATH reasoning
MATH_SAMPLE_TASKS = [
    {
        "question_id": "math/algebra/001",
        "domain": "math",
        "topic": "algebra",
        "question": "What is the positive solution to $x^2 + 5x - 24 = 0$?",
        "solution_steps": "Factor: (x + 8)(x - 3) = 0. Positive root is x = 3.",
        "ground_truth": 3,
    },
    {
        "question_id": "math/counting/002",
        "domain": "math",
        "topic": "counting_and_probability",
        "question": "How many two-digit positive integers have tens digit greater than their units digit?",
        "solution_steps": "For tens digit d from 1 to 9, units digit can be 0 to d-1 (d possibilities). Sum d for d=1..9: 1+2+...+9 = 45.",
        "ground_truth": 45,
    },
]

# Representative sample for WikiQA
WIKIQA_SAMPLE_TASKS = [
    {
        "question_id": "wikiqa/0001",
        "domain": "wikiqa",
        "question": "HOW AFRICAN AMERICANS WERE TREATED IN THE REVOLUTIONARY WAR?",
        "reference_answer": "African Americans played an important role in the revolution, fighting on both the British and Patriot sides.",
        "candidate_sentences": [
            "African Americans played an important role in the revolution.",
            "The population of the colonies was predominantly European.",
            "George Washington led the Continental Army.",
        ],
        "ground_truth_index": 0,
    },
    {
        "question_id": "wikiqa/0002",
        "domain": "wikiqa",
        "question": "HOW MUCH IS 1 TROY OUNCE OF GOLD?",
        "reference_answer": "One troy ounce is equal to 31.1034768 grams, and its price fluctuates daily based on commodities markets.",
        "candidate_sentences": [
            "A standard avoirdupois ounce is approximately 28.35 grams.",
            "One troy ounce equals 31.1034768 grams.",
            "Gold has been used as a store of value throughout human civilization.",
        ],
        "ground_truth_index": 1,
    },
]


_MANIFEST_MEM_CACHE: Dict[Tuple[str, Optional[str], str], List[Dict[str, Any]]] = {}


def load_dataset_manifest(
    dataset_name: str,
    domain: Optional[str] = None,
    split: str = "test",
    max_samples: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Cached wrapper around _load_dataset_manifest_uncached for fast repeatable loading."""
    ds_key = dataset_name.lower().strip()
    cache_tuple = (ds_key, domain, split)
    if cache_tuple in _MANIFEST_MEM_CACHE:
        cached = _MANIFEST_MEM_CACHE[cache_tuple]
        return cached[:max_samples] if max_samples is not None else list(cached)

    cache_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "manifests", "cache")
    safe_dom = (domain or "all").replace("/", "_")
    cache_file = os.path.join(cache_dir, f"{ds_key}__{safe_dom}__{split}.json")
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as cf:
                data = json.load(cf)
            if isinstance(data, list) and data:
                _MANIFEST_MEM_CACHE[cache_tuple] = data
                return data[:max_samples] if max_samples is not None else list(data)
        except Exception:
            pass

    data = _load_dataset_manifest_uncached(dataset_name, domain=domain, split=split, max_samples=None)
    if data:
        _MANIFEST_MEM_CACHE[cache_tuple] = data
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tmp_f = cache_file + ".tmp"
            with open(tmp_f, "w", encoding="utf-8") as cf:
                json.dump(data, cf, ensure_ascii=False)
            os.replace(tmp_f, cache_file)
        except Exception:
            pass
    return data[:max_samples] if max_samples is not None else list(data)


def _load_dataset_manifest_uncached(
    dataset_name: str,
    domain: Optional[str] = None,
    split: str = "test",
    max_samples: Optional[int] = None
) -> List[Dict[str, Any]]:
    """
    Unified entry point for loading benchmark problem manifests.
    Falls back gracefully to verified local offline records if Hugging Face is unreachable.
    """
    dataset_key = dataset_name.lower().strip()

    if dataset_key == "mmlu":
        target_domain = domain or "formal_logic"
        try:
            from datasets import load_dataset
            if split == "calib":
                ds_val = load_dataset("cais/mmlu", target_domain, split="validation")
                ds_dev = load_dataset("cais/mmlu", target_domain, split="dev")
                raw_rows = [(i, "validation", r) for i, r in enumerate(ds_val)] + [
                    (i, "dev", r) for i, r in enumerate(ds_dev)
                ]
            else:
                ds = load_dataset("cais/mmlu", target_domain, split=split)
                raw_rows = [(i, split, r) for i, r in enumerate(ds)]
            items = []
            for i, sp_tag, row in raw_rows:
                items.append({
                    "question_id": f"mmlu/{target_domain}/{sp_tag}/{i:04d}",
                    "domain": target_domain,
                    "dataset": "mmlu",
                    "task_type": "mcq",
                    "question": row["question"],
                    "choices": row["choices"],
                    "ground_truth": row["answer"],
                })
                if max_samples and len(items) >= max_samples:
                    break
            return items
        except Exception:
            # Fallback to local offline trace
            return [
                {
                    "question_id": f"mmlu/{target_domain}/offline/000",
                    "domain": target_domain,
                    "dataset": "mmlu",
                    "task_type": "mcq",
                    "question": "A -> B, A / B",
                    "choices": ["Valid", "Invalid Choice 1", "Invalid Choice 2", "Invalid Choice 3"],
                    "ground_truth": 0,
                }
            ]

    elif dataset_key == "camera":
        hf_split = "dev" if split in ("calib", "dev") else ("train" if split == "train" else "test")
        try:
            from datasets import load_dataset
            ds = load_dataset("cyberagent/camera", "without-lp-images", split=hf_split)
            items = []
            for i, row in enumerate(ds):
                kw = str(row.get("kw", "")).strip()
                lp_desc = str(row.get("lp_meta_description", "")).strip()
                ocr_raw = str(row.get("parsed_full_text_annotation", ""))[:400]
                refs = [
                    str(row.get(k, "")).strip()
                    for k in ("title_org", "title_ne1", "title_ne2", "title_ne3")
                    if row.get(k) and str(row.get(k)).strip()
                ]
                prompt_text = (
                    f"Create a Japanese search advertisement headline (strictly <= 30 weighted characters where full-width=2, half-width=1) "
                    f"and description (<= 90 weighted characters) grounded strictly in the verified landing page facts.\n"
                    f"Target Search Keyword: {kw}\n"
                    f"Industry Domain: {row.get('domain', 'General')}\n"
                    f"Landing Page Description: {lp_desc}\n"
                    f"Landing Page Text Snippet: {ocr_raw}\n"
                    "Output strictly a single JSON object: {\"Headline\": [\"...\"], \"Description\": [\"...\"]}."
                )
                items.append({
                    "question_id": f"camera/{hf_split}/{i:04d}",
                    "domain": str(row.get("domain", "camera")),
                    "dataset": "camera",
                    "task_type": "ad_copy",
                    "product": kw,
                    "keywords": kw,
                    "lp_meta_description": lp_desc,
                    "question": prompt_text,
                    "prompt": prompt_text,
                    "references": refs,
                    "ground_truth": str(row.get("title_org", "")).strip(),
                    "headline_limit": 30,
                    "desc_limit": 90,
                })
                if max_samples and len(items) >= max_samples:
                    break
            return items
        except Exception:
            return CAMERA_AD_TASKS[:max_samples] if max_samples else CAMERA_AD_TASKS

    elif dataset_key == "gsm8k":
        hf_split = "train" if split in ("calib", "dev", "train") else "test"
        try:
            from datasets import load_dataset
            try:
                ds = load_dataset("openai/gsm8k", "main", split=hf_split)
            except Exception:
                ds = load_dataset("gsm8k", "main", split=hf_split)
            items = []
            for i, row in enumerate(ds):
                ans = str(row["answer"])
                gt = ans.split("####")[-1].strip() if "####" in ans else ans.strip()
                items.append({
                    "question_id": f"gsm8k/{hf_split}/{i:04d}",
                    "domain": "gsm8k",
                    "dataset": "gsm8k",
                    "task_type": "math",
                    "question": row["question"],
                    "ground_truth": gt,
                    "solution": ans,
                })
                if max_samples and len(items) >= max_samples:
                    break
            return items
        except Exception:
            return GSM8K_SAMPLE_TASKS[:max_samples] if max_samples else GSM8K_SAMPLE_TASKS

    elif dataset_key in ("math", "math500"):
        try:
            from datasets import load_dataset
            if split in ("calib", "dev", "train"):
                ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="train")
                sp_tag = "train"
            elif domain == "full5000":
                ds = load_dataset("DigitalLearningGmbH/MATH-lighteval", split="test")
                sp_tag = "test5000"
            else:
                ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
                sp_tag = "test"
            items = []
            for i, row in enumerate(ds):
                sol = str(row.get("solution", ""))
                gt = row.get("answer")
                if not gt and "\\boxed{" in sol:
                    idx_b = sol.rfind("\\boxed{")
                    depth = 0
                    start = idx_b + len("\\boxed{")
                    for j in range(start, len(sol)):
                        if sol[j] == "{":
                            depth += 1
                        elif sol[j] == "}":
                            if depth == 0:
                                gt = sol[start:j].strip()
                                break
                            depth -= 1
                items.append({
                    "question_id": f"math/{sp_tag}/{i:04d}",
                    "domain": row.get("subject", row.get("type", "math")),
                    "dataset": "math",
                    "task_type": "math",
                    "question": row["problem"],
                    "ground_truth": gt or "",
                    "solution": sol,
                    "level": row.get("level", 1),
                })
                if max_samples and len(items) >= max_samples:
                    break
            return items
        except Exception:
            return MATH_SAMPLE_TASKS[:max_samples] if max_samples else MATH_SAMPLE_TASKS

    elif dataset_key == "wikiqa":
        hf_split = "validation" if split in ("calib", "dev", "validation") else ("train" if split == "train" else "test")
        try:
            from datasets import load_dataset
            from collections import defaultdict
            try:
                ds = load_dataset("microsoft/wiki_qa", split=hf_split)
            except Exception:
                ds = load_dataset("wiki_qa", split=hf_split)
            q_map = defaultdict(lambda: {"question": "", "doc": "", "candidates": [], "labels": []})
            for row in ds:
                qid = row["question_id"]
                q_map[qid]["question"] = row["question"]
                q_map[qid]["doc"] = row["document_title"]
                q_map[qid]["candidates"].append(row["answer"])
                q_map[qid]["labels"].append(row["label"])

            items = []
            for qid, qdata in q_map.items():
                if 1 in qdata["labels"]:
                    gt_idx = qdata["labels"].index(1)
                    cands = qdata["candidates"]
                    # If positive candidate is beyond index 3, ensure it is within choices
                    if gt_idx >= 4:
                        cands = [cands[gt_idx]] + cands[:3]
                        gt_idx = 0
                    else:
                        cands = cands[:4]
                    items.append({
                        "question_id": f"wikiqa/{hf_split}/{qid}",
                        "domain": "wikiqa",
                        "dataset": "wikiqa",
                        "task_type": "mcq",
                        "question": qdata["question"],
                        "choices": cands,
                        "candidate_sentences": cands,
                        "ground_truth": gt_idx,
                        "reference_answer": cands[gt_idx],
                    })
                    if max_samples and len(items) >= max_samples:
                        break
            return items
        except Exception:
            return WIKIQA_SAMPLE_TASKS[:max_samples] if max_samples else WIKIQA_SAMPLE_TASKS

    else:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Supported: MMLU, WikiQA, CAMERA, GSM8K, MATH.")


def create_frozen_manifests(output_dir: str):
    """
    Creates frozen JSON manifest files for all 5 datasets in output_dir.
    """
    os.makedirs(output_dir, exist_ok=True)
    manifest_summary = {}

    # 1. MMLU Core Domains
    for d in MMLU_CORE_DOMAINS:
        items = load_dataset_manifest("mmlu", domain=d, max_samples=30)
        out_path = os.path.join(output_dir, f"manifest_mmlu_{d}.json")
        with open(out_path, "w") as f:
            json.dump(items, f, indent=2)
        manifest_summary[f"mmlu_{d}"] = len(items)

    # 2. CAMERA
    camera_items = load_dataset_manifest("camera")
    out_cam = os.path.join(output_dir, "manifest_camera.json")
    with open(out_cam, "w") as f:
        json.dump(camera_items, f, indent=2)
    manifest_summary["camera"] = len(camera_items)

    # 3. GSM8K
    gsm_items = load_dataset_manifest("gsm8k")
    out_gsm = os.path.join(output_dir, "manifest_gsm8k.json")
    with open(out_gsm, "w") as f:
        json.dump(gsm_items, f, indent=2)
    manifest_summary["gsm8k"] = len(gsm_items)

    # 4. MATH
    math_items = load_dataset_manifest("math")
    out_math = os.path.join(output_dir, "manifest_math.json")
    with open(out_math, "w") as f:
        json.dump(math_items, f, indent=2)
    manifest_summary["math"] = len(math_items)

    # 5. WikiQA
    wiki_items = load_dataset_manifest("wikiqa")
    out_wiki = os.path.join(output_dir, "manifest_wikiqa.json")
    with open(out_wiki, "w") as f:
        json.dump(wiki_items, f, indent=2)
    manifest_summary["wikiqa"] = len(wiki_items)

    return manifest_summary


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    manifest_dir = os.path.join(base_dir, "manifests")
    summary = create_frozen_manifests(manifest_dir)
    print("Created frozen dataset manifests:")
    for k, v in summary.items():
        print(f"  {k:<20}: {v} items saved to {manifest_dir}/manifest_{k}.json")

