"""
Text Generation & Original Base-Paper Metrics Evaluator (Req 5)
TalkHier BTP — Computes BERTScore (F1), BLEU-4, ROUGE-1/2/L, CCV, Keyword Grounding,
and CAMERA Qualitative Rubric (Faithfulness, Fluency, Attractiveness) via LLM-as-a-Judge.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List

import numpy as np
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "src"))

from multiagent.llm import LLM
from multiagent.task_scoring import compute_text_rouge_en, extract_camera_ad_fields, score_camera_item


def _extract_wikiqa_selected(prompt: str, ans_str: Any) -> str:
    if not prompt or "Choices:\n" not in prompt:
        return str(ans_str or "")
    block = prompt.split("Choices:\n", 1)[1].split("\n\nPlease analyze", 1)[0]
    matches = re.findall(r"(?:^|\n)(\d+)\)\s*(.*?)(?=(?:\n\d+\)|$))", block, re.DOTALL)
    cmap = {int(i): txt.strip() for i, txt in matches}
    m = re.search(r"\d+", str(ans_str or ""))
    if m and int(m.group(0)) in cmap:
        return cmap[int(m.group(0))]
    letters = "ABCD"
    s = str(ans_str or "").strip().upper()
    if len(s) == 1 and s in letters and letters.index(s) in cmap:
        return cmap[letters.index(s)]
    return str(ans_str or "")


def compute_wikiqa_full_metrics(run_dirs: List[str], out_csv: str, use_bertscore: bool = True) -> None:
    from bert_score import score as bert_score_fn

    rows = []
    for rdir in sorted(run_dirs):
        files = sorted(glob.glob(os.path.join(rdir, "*.json")))
        if not files:
            continue
        cands, refs = [], []
        r1s, r2s, rls, bleus, accs, toks = [], [], [], [], [], []
        run_name = os.path.basename(rdir)
        method = ""
        smooth = SmoothingFunction().method1
        for fp in files:
            tr = json.load(open(fp, "r"))
            if not method:
                method = str(tr.get("method", ""))
            ref_txt = str(tr.get("reference_answer") or _extract_wikiqa_selected(tr.get("prompt", ""), tr.get("ground_truth")))
            pred_txt = _extract_wikiqa_selected(tr.get("prompt", ""), tr.get("final_answer"))
            cands.append(pred_txt)
            refs.append(ref_txt)
            rm = compute_text_rouge_en(pred_txt, ref_txt)
            r1s.append(rm["rouge1"])
            r2s.append(rm["rouge2"])
            rls.append(rm["rougeL"])
            h_toks = re.findall(r"\w+", pred_txt.lower())
            r_toks = re.findall(r"\w+", ref_txt.lower())
            bleus.append(sentence_bleu([r_toks], h_toks, smoothing_function=smooth) if (h_toks and r_toks) else 0.0)
            accs.append(int(str(tr.get("final_answer", "")).strip() == str(tr.get("ground_truth", "")).strip()))
            toks.append(int(tr.get("prompt_tokens", 0)) + int(tr.get("completion_tokens", 0)))

        bs_p, bs_r, bs_f1 = 0.0, 0.0, 0.0
        if use_bertscore and cands:
            P, R, F1 = bert_score_fn(cands, refs, model_type="distilbert-base-uncased", lang="en", batch_size=64, verbose=False)
            bs_p = float(P.mean())
            bs_r = float(R.mean())
            bs_f1 = float(F1.mean())

        rows.append({
            "run_id": run_name,
            "method": method,
            "n_items": len(files),
            "accuracy": round(100.0 * float(np.mean(accs)), 2),
            "rouge1": round(float(np.mean(r1s)), 4),
            "rouge2": round(float(np.mean(r2s)), 4),
            "rougeL": round(float(np.mean(rls)), 4),
            "bleu4": round(float(np.mean(bleus)), 4),
            "bertscore_p": round(bs_p, 4),
            "bertscore_r": round(bs_r, 4),
            "bertscore_f1": round(bs_f1, 4),
            "mean_tokens_per_item": round(float(np.mean(toks)), 1),
        })

    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[WikiQA Metrics] Saved {len(rows)} rows (incl. BERTScore F1 & BLEU-4) -> {out_csv}")


def compute_camera_full_metrics(run_dirs: List[str], out_csv: str, llm_adapter: Any = None, judge_limit: int = 120, use_bertscore: bool = True) -> None:
    from bert_score import score as bert_score_fn

    rows = []
    for rdir in sorted(run_dirs):
        files = sorted(glob.glob(os.path.join(rdir, "*.json")))
        if not files:
            continue
        run_name = os.path.basename(rdir)
        method = ""
        cands, best_refs = [], []
        bleus, r1s, rls, ccvs, kws, passes, toks = [], [], [], [], [], [], []
        judge_items = []

        for idx, fp in enumerate(files):
            tr = json.load(open(fp, "r"))
            if not method:
                method = str(tr.get("method", ""))
            crs = tr.get("candidate_rounds", [])
            rf_raw = str(crs[-1].get("raw_text", "")) if crs else str(tr.get("final_answer", ""))
            refs = tr.get("references") or []
            kw = tr.get("keyword", "")
            sc = score_camera_item(rf_raw, refs, keyword=kw)
            bleus.append(sc["bleu4"])
            r1s.append(sc["rouge1"])
            rls.append(sc["rougeL"])
            ccvs.append(sc["ccv"])
            kws.append(sc["kw_coverage"])
            passes.append(int(bool(sc["is_correct"])))
            toks.append(int(tr.get("prompt_tokens", 0)) + int(tr.get("completion_tokens", 0)))

            hls, dss, _ = extract_camera_ad_fields(rf_raw)
            cand_txt = f"{' / '.join(hls)} | {' / '.join(dss)}" if (hls or dss) else rf_raw[:150]
            ref_best = refs[0] if refs else cand_txt
            cands.append(cand_txt)
            best_refs.append(str(ref_best))
            if idx < judge_limit:
                judge_items.append((tr.get("prompt", "")[:1200], rf_raw[:600], kw))

        bs_f1 = 0.0
        if use_bertscore and cands:
            _, _, F1 = bert_score_fn(cands, best_refs, model_type="distilbert-base-multilingual-cased", lang="ja", batch_size=64, verbose=False)
            bs_f1 = float(F1.mean())

        faith_scores, fluency_scores, attract_scores = [], [], []
        if llm_adapter is not None and judge_items:
            j_llm = llm_adapter.bind(max_tokens=100) if hasattr(llm_adapter, "bind") else llm_adapter

            def _judge(tup):
                prm, ad_out, kw_str = tup
                jp = (
                    f"Landing Page Brief:\n{prm}\nRequired Keyword: {kw_str}\n\nGenerated Ad Copy:\n{ad_out}\n\n"
                    "Rate strictly from 1 to 5 on:\n1. Faithfulness (grounded facts, zero hallucination)\n"
                    "2. Fluency (natural Japanese phrasing)\n3. Attractiveness (click appeal)\n"
                    'Reply ONLY JSON: {"faithfulness": <1-5>, "fluency": <1-5>, "attractiveness": <1-5>}'
                )
                try:
                    resp = j_llm.invoke([{"role": "system", "content": "You are an objective ACL CAMERA ad-quality judge."}, {"role": "user", "content": jp}])
                    m = re.search(r"\{[\s\S]*\}", getattr(resp, "content", str(resp)))
                    if m:
                        obj = json.loads(m.group(0))
                        return (
                            float(np.clip(float(obj.get("faithfulness", 3)), 1, 5)),
                            float(np.clip(float(obj.get("fluency", 3)), 1, 5)),
                            float(np.clip(float(obj.get("attractiveness", 3)), 1, 5)),
                        )
                except Exception:
                    pass
                return None

            with ThreadPoolExecutor(max_workers=12) as ex:
                for res_j in ex.map(_judge, judge_items):
                    if res_j is not None:
                        faith_scores.append(res_j[0])
                        fluency_scores.append(res_j[1])
                        attract_scores.append(res_j[2])

        rows.append({
            "run_id": run_name,
            "method": method,
            "n_items": len(files),
            "pass_rate_pct": round(100.0 * float(np.mean(passes)), 2),
            "bleu4": round(float(np.mean(bleus)), 4),
            "rouge1": round(float(np.mean(r1s)), 4),
            "rougeL": round(float(np.mean(rls)), 4),
            "bertscore_f1": round(bs_f1, 4),
            "ccv_pct": round(100.0 * float(np.mean(ccvs)), 2),
            "kw_pct": round(100.0 * float(np.mean(kws)), 2),
            "faithfulness_1to5": round(float(np.mean(faith_scores)), 3) if faith_scores else "",
            "fluency_1to5": round(float(np.mean(fluency_scores)), 3) if fluency_scores else "",
            "attractiveness_1to5": round(float(np.mean(attract_scores)), 3) if attract_scores else "",
            "n_judged": len(faith_scores),
            "mean_tokens_per_item": round(float(np.mean(toks)), 1),
        })

    if rows:
        with open(out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"[CAMERA Metrics] Saved {len(rows)} rows (incl. BERTScore & 1-5 Rubric) -> {out_csv}")


def main():
    parser = argparse.ArgumentParser(description="Compute BERTScore & Base-Paper CAMERA/WikiQA Metrics")
    parser.add_argument("--runs_dir", type=str, default="results/raw")
    parser.add_argument("--out_wikiqa", type=str, default="results/metrics/wikiqa_rouge_metrics.csv")
    parser.add_argument("--out_camera", type=str, default="results/metrics/camera_metrics.csv")
    parser.add_argument("--base_url", type=str, default="http://127.0.0.1:8005/v1")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--judge_limit", type=int, default=120)
    parser.add_argument("--no_judge", action="store_true")
    parser.add_argument("--no_bertscore", action="store_true")
    args = parser.parse_args()

    wiki_dirs = sorted(glob.glob(os.path.join(args.runs_dir, "wikiqa_*_A0_*")))
    cam_dirs = sorted(glob.glob(os.path.join(args.runs_dir, "camera_*_A0_*")))

    compute_wikiqa_full_metrics(wiki_dirs, args.out_wikiqa, use_bertscore=not args.no_bertscore)

    llm_adapter = None
    if not args.no_judge:
        try:
            llm_cfg = {
                "LLM": {"provider": "vllm", "model": args.model, "base_url": args.base_url, "temperature": "0.0", "num_predict": "160", "think": "false"},
                "KEYS": {"OPENAI_API_KEY": "EMPTY"},
            }
            llm_adapter = LLM(llm_cfg).llm
        except Exception as exc:
            print(f"Warning: Judge LLM unavailable ({exc})")

    compute_camera_full_metrics(cam_dirs, args.out_camera, llm_adapter=llm_adapter, judge_limit=args.judge_limit, use_bertscore=not args.no_bertscore)


if __name__ == "__main__":
    main()
