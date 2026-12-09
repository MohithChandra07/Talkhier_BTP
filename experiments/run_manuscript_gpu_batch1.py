"""
Batch 1 GPU Runner (Qwen/Qwen2.5-7B-Instruct on GPU 4 port 8005):
1. ReAct 11 dropped long CAMERA items under max_model_len=8192 -> results/metrics/react_long11_audit.csv
2. Robustness suite (live N=60 perm, N=20*3 bias, N=60 live adversarial peer injection + clearly labeled synthetic curves)
3. Full BERTScore + CAMERA 1-5 Blinded LLM-as-a-Judge Rubric
4. Matched 6 new 2025-2026 SOTA MAS baselines across all 9 splits (N=940 matched items)
"""

import csv
import glob
import json
import os
import subprocess
import sys
import time

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from datasets_loader import load_dataset_manifest
from multiagent.baselines import run_sota_baseline
from multiagent.llm import LLM
from multiagent.task_scoring import evaluate_trace_round

PY = sys.executable
BASE_URL = "http://127.0.0.1:8005/v1"
MODEL = "Qwen/Qwen2.5-7B-Instruct"


def run_react_dropped_11():
    prop_dir = os.path.join(ROOT_DIR, "results", "raw", "camera_proposed_A0_seed0")
    react_dir = os.path.join(ROOT_DIR, "results", "raw", "camera_react_A0_seed0")
    out_dir = os.path.join(ROOT_DIR, "results", "raw_react_long11")
    os.makedirs(out_dir, exist_ok=True)

    prop_ids = set(os.path.basename(p) for p in glob.glob(os.path.join(prop_dir, "*.json")))
    react_ids = set(os.path.basename(p) for p in glob.glob(os.path.join(react_dir, "*.json")))
    missing_fnames = sorted(prop_ids - react_ids)

    items = load_dataset_manifest("camera", split="test")
    by_iid = {it["question_id"]: it for it in items}

    llm_cfg = {
        "LLM": {"provider": "vllm", "model": MODEL, "base_url": BASE_URL, "temperature": "0.0", "num_predict": "2048", "think": "false"},
        "KEYS": {"OPENAI_API_KEY": "EMPTY"},
    }
    llm = LLM(llm_cfg).llm

    audit = []
    for fname in missing_fnames:
        prop_tr = json.load(open(os.path.join(prop_dir, fname)))
        iid = prop_tr["item_id"]
        it = by_iid.get(iid, {})
        prompt_text = prop_tr["prompt"]
        kw = prop_tr.get("keyword", it.get("keywords", ""))
        refs = prop_tr.get("references", it.get("references"))
        gt = prop_tr.get("ground_truth", it.get("ground_truth"))

        out_path = os.path.join(out_dir, fname)
        if os.path.exists(out_path):
            tr_r = json.load(open(out_path))
        else:
            t0 = time.time()
            try:
                res = run_sota_baseline("react", llm, prompt_text, dataset="camera", domain="camera", keyword=kw, max_rounds=2)
                crs = res["_candidate_rounds"]
                fin_ans = crs[-1]["answer"] if crs else ""
                tr_r = {
                    "item_id": iid,
                    "method": "react_8192",
                    "prompt": prompt_text,
                    "keyword": kw,
                    "references": refs,
                    "candidate_rounds": crs,
                    "final_answer": fin_ans,
                    "ground_truth": gt,
                    "prompt_tokens": res["_prompt_tokens"],
                    "completion_tokens": res["_completion_tokens"],
                    "n_llm_calls": res["_n_llm_calls"],
                    "latency_s": round(time.time() - t0, 3),
                }
            except Exception as exc:
                tr_r = {
                    "item_id": iid,
                    "method": "react_8192",
                    "error": str(exc),
                    "candidate_rounds": [{"round": 0, "answer": "", "raw_text": ""}],
                    "final_answer": "",
                    "ground_truth": gt,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "n_llm_calls": 0,
                    "latency_s": round(time.time() - t0, 3),
                }
            json.dump(tr_r, open(out_path, "w"), indent=2)

        ev_r = evaluate_trace_round("camera", tr_r["final_answer"], tr_r["candidate_rounds"][-1]["raw_text"], gt, references=refs, keyword=kw)
        ev_p = evaluate_trace_round("camera", prop_tr["final_answer"], prop_tr["candidate_rounds"][-1]["raw_text"], gt, references=refs, keyword=kw)
        audit.append({
            "item_id": iid,
            "prompt_chars": len(prompt_text),
            "react_8192_pass": int(bool(ev_r["is_correct"])),
            "react_8192_tokens": tr_r["prompt_tokens"] + tr_r["completion_tokens"],
            "proposed_4096_pass": int(bool(ev_p["is_correct"])),
            "proposed_4096_tokens": prop_tr.get("prompt_tokens", 0) + prop_tr.get("completion_tokens", 0),
        })

    out_csv = os.path.join(ROOT_DIR, "results", "metrics", "react_long11_audit.csv")
    if audit:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(audit[0].keys()))
            w.writeheader()
            w.writerows(audit)
    r_pass = sum(a["react_8192_pass"] for a in audit)
    p_pass = sum(a["proposed_4096_pass"] for a in audit)
    print(f"[ReAct-11] On 11 dropped prompts under 8192 ctx: ReAct pass={r_pass}/{len(audit)}, Proposed={p_pass}/{len(audit)} -> {out_csv}", flush=True)


def main():
    print("=== [Batch 1 Step 1/4] Testing 11 dropped ReAct CAMERA prompts under 8192 ctx ===", flush=True)
    run_react_dropped_11()

    print("=== [Batch 1 Step 2/4] Running expanded Robustness & Live Adversarial Peer Stress Tests ===", flush=True)
    subprocess.check_call([
        PY, "experiments/robustness.py",
        "--base_url", BASE_URL,
        "--model", MODEL,
    ], cwd=ROOT_DIR)

    print("=== [Batch 1 Step 3/4] Running BERTScore + CAMERA Qualitative Rubric Judge ===", flush=True)
    subprocess.check_call([
        PY, "experiments/eval_text_and_judge.py",
        "--base_url", BASE_URL,
        "--model", MODEL,
        "--judge_limit", "120",
    ], cwd=ROOT_DIR)

    print("=== [Batch 1 Step 4/4] Running 6 New 2025-2026 SOTA MAS Baselines (Matched 9-Split Suite N=940) ===", flush=True)
    split_plan = [
        ("mmlu", "formal_logic", 126),
        ("mmlu", "college_physics", 102),
        ("mmlu", "machine_learning", 112),
        ("mmlu", "us_foreign_policy", 100),
        ("mmlu", "moral_scenarios", 100),
        ("wikiqa", "wikiqa", 100),
        ("camera", "camera", 100),
        ("gsm8k", "gsm8k", 100),
        ("math", "math", 100),
    ]
    new_methods = ["agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter"]
    for meth in new_methods:
        for ds, dom, lim in split_plan:
            print(f"  -> Running {meth} on {ds}/{dom} (N={lim})...", flush=True)
            subprocess.check_call([
                PY, "experiments/run.py",
                "--model", MODEL,
                "--base_url", BASE_URL,
                "--dataset", ds,
                "--domain", dom,
                "--method", meth,
                "--limit", str(lim),
                "--workers", "16",
                "--output_dir", "results/raw_sota_2025",
            ], cwd=ROOT_DIR)

    print("=== BATCH 1 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
