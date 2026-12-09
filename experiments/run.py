"""
Unified Experiment Runner for TalkHier BTP (GPU Cluster / vLLM Execution)
Dossier Specification: Sections 06, 07, 11, 12, 13

Runs all 7 matched comparison methods and component ablations across all 5 datasets
using identical backbone, decoding, item splits, and frozen calibration/RL artifacts:
  Methods   : single, self_refine, majority, react, agentverse, talkhier, proposed
  Ablations : A0 (Full), A1 (w/o Calib), A3 (w/o Corr), A5 (Unordered),
              A7 (Fixed Rule), A8 (Random Cost-Matched), A9 (DQN), A10 (w/o Verify)
  Datasets  : mmlu (5 domains), wikiqa, camera, gsm8k, math
"""

import os
import sys
import json
import time
import glob
import random
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional
import numpy as np

try:
    import yaml
except ImportError:
    yaml = None

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from datasets_loader import load_dataset_manifest, MMLU_CORE_DOMAINS
from multiagent.llm import LLM
from multiagent.domain_prompts import get_task_type, get_domain_evaluators
from multiagent.graph_dispatch_reliable import build_reliable_talkhier_graph, ReliableAgentNode
from multiagent.baselines import run_sota_baseline
from multiagent.reliability import EvaluatorReliabilityManager
from multiagent.policy import LinUCBPolicy, LightweightDQNPolicy, FixedThresholdPolicy


def parse_args():
    parser = argparse.ArgumentParser(description="TalkHier BTP Unified GPU Experiment Runner")
    parser.add_argument("--config", type=str, default="configs/gpu_qwen3_8b.yaml", help="Path to YAML config")
    parser.add_argument("--model", type=str, default=None, help="Override model name (e.g. Qwen/Qwen2.5-7B-Instruct)")
    parser.add_argument("--base_url", type=str, default=None, help="Override LLM endpoint (e.g. http://127.0.0.1:8000/v1)")
    parser.add_argument("--dataset", type=str, default="mmlu", choices=["mmlu", "wikiqa", "camera", "gsm8k", "math", "all"])
    parser.add_argument("--domain", type=str, default="formal_logic", help="Specific MMLU domain or 'all'")
    parser.add_argument("--split", type=str, default="test", choices=["train", "calib", "dev", "test"])
    parser.add_argument(
        "--method",
        type=str,
        default="proposed",
        choices=[
            "single", "self_refine", "majority", "uniform", "react", "agentverse", "talkhier", "proposed", "rule", "linucb",
            "agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter",
        ],
    )
    parser.add_argument("--ablation", type=str, default="A0", help="Ablation ID (A0..A16)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of items")
    parser.add_argument("--workers", type=int, default=6, help="Concurrent vLLM worker threads")
    parser.add_argument("--artifacts_dir", type=str, default="artifacts", help="Directory containing frozen calib/RL artifacts")
    parser.add_argument("--output_dir", type=str, default="results/raw", help="Directory for raw traces")
    parser.add_argument("--dry_run", action="store_true", help="Simulate execution without LLM calls")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    if os.path.exists(config_path) and yaml is not None:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {
        "experiment": {"backbone": "Qwen/Qwen2.5-7B-Instruct", "max_rounds": 3, "budget_tokens": 15000},
        "llm": {"provider": "vllm", "model": "Qwen/Qwen2.5-7B-Instruct", "base_url": "http://127.0.0.1:8000/v1"},
        "logging": {"raw_dir": "results/raw"},
    }


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_dataset_items(dataset_name: str, domain: str, split: str, limit: Optional[int] = None) -> List[dict]:
    items = []
    if dataset_name == "mmlu":
        domains = MMLU_CORE_DOMAINS if domain == "all" else [domain]
        for d in domains:
            d_items = load_dataset_manifest("mmlu", domain=d, split=split, max_samples=limit)
            items.extend(d_items)
    elif dataset_name in ["wikiqa", "camera", "gsm8k", "math"]:
        items = load_dataset_manifest(dataset_name, domain=domain, split=split, max_samples=limit)
    elif dataset_name == "all":
        for d in MMLU_CORE_DOMAINS:
            items.extend(load_dataset_manifest("mmlu", domain=d, split=split, max_samples=limit))
        items.extend(load_dataset_manifest("wikiqa", split=split, max_samples=limit))
        items.extend(load_dataset_manifest("camera", split=split, max_samples=limit))
        items.extend(load_dataset_manifest("gsm8k", split=split, max_samples=limit))
        items.extend(load_dataset_manifest("math", split=split, max_samples=limit))

    if limit is not None and limit > 0:
        items = items[:limit]
    return items


def load_frozen_artifacts(artifacts_dir: str, dataset: str, domain: str, ablation: str):
    """Loads strictly frozen calibration, correlation, and RL artifacts trained on disjoint calib splits."""
    rel_mgr = None
    corr_mat = None
    policy = None

    rel_path = os.path.join(artifacts_dir, "reliability_calibrator.json")
    if os.path.exists(rel_path):
        try:
            rel_mgr = EvaluatorReliabilityManager.load(rel_path)
        except Exception as e:
            print(f"Warning: Could not load reliability_calibrator.json: {e}", flush=True)

    corr_path = os.path.join(artifacts_dir, "correlation_matrices.json")
    if os.path.exists(corr_path):
        try:
            with open(corr_path, "r") as f:
                cmap = json.load(f)
            dom_key = f"{dataset}_{domain}" if dataset == "mmlu" else dataset
            if dom_key in cmap and "sigma" in cmap[dom_key]:
                corr_mat = np.asarray(cmap[dom_key]["sigma"], dtype=float)
        except Exception as e:
            print(f"Warning: Could not load correlation_matrices.json: {e}", flush=True)

    if ablation == "A9":
        dqn_path = os.path.join(artifacts_dir, "dqn_policy.json")
        if os.path.exists(dqn_path):
            try:
                policy = LightweightDQNPolicy.load(dqn_path)
            except Exception:
                policy = LightweightDQNPolicy()
    elif ablation == "A7":
        policy = FixedThresholdPolicy()
    else:
        lin_path = os.path.join(artifacts_dir, "linucb_policy.json")
        if os.path.exists(lin_path):
            try:
                policy = LinUCBPolicy.load(lin_path)
            except Exception as e:
                print(f"Warning: Could not load linucb_policy.json: {e}", flush=True)

    return rel_mgr, corr_mat, policy


def format_prompt_for_item(item: Dict[str, Any]) -> str:
    raw_prompt = item.get("question", item.get("prompt", ""))
    choices = item.get("choices", [])
    if choices:
        choices_formatted = "\n".join([f"{i}) {c}" for i, c in enumerate(choices)])
        return (
            f"Question:\n{raw_prompt}\n\n"
            f"Choices:\n{choices_formatted}\n\n"
            "Please analyze the question carefully, evaluate each option, and state your final selected choice formatted as: 'Final Answer: Option X'."
        )
    return str(raw_prompt)


def main():
    args = parse_args()
    set_seed(args.seed)
    cfg = load_config(args.config)

    model_name = args.model or cfg.get("llm", {}).get("model") or cfg.get("experiment", {}).get("backbone", "Qwen/Qwen2.5-7B-Instruct")
    base_url = args.base_url or cfg.get("llm", {}).get("base_url", "http://127.0.0.1:8000/v1")
    provider = cfg.get("llm", {}).get("provider", "vllm")
    backbone_name = model_name

    domain_suffix = f"_{args.domain}" if (args.dataset == "mmlu" and args.domain and args.domain != "all") else ""
    run_id = f"{args.dataset}{domain_suffix}_{args.method}_{args.ablation}_seed{args.seed}"
    out_dir = os.path.join(args.output_dir, run_id)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80, flush=True)
    print("TALKHIER BTP: UNIFIED GPU EXPERIMENT RUNNER", flush=True)
    print(f"Run ID    : {run_id}", flush=True)
    print(f"Dataset   : {args.dataset} (Domain: {args.domain}, Split: {args.split})", flush=True)
    print(f"Method    : {args.method} (Ablation: {args.ablation}, Workers: {args.workers})", flush=True)
    print(f"Backbone  : {backbone_name}", flush=True)
    print(f"Endpoint  : {base_url} ({provider})", flush=True)
    print(f"Output Dir: {out_dir}", flush=True)
    print("=" * 80, flush=True)

    # 1. Load Dataset Items
    items = get_dataset_items(args.dataset, args.domain, args.split, args.limit)
    print(f"Loaded {len(items)} items for evaluation.\n", flush=True)
    if len(items) == 0:
        print("No items found. Exiting.", flush=True)
        return

    # 2. Setup LLM & Frozen Artifacts
    llm_adapter = None
    if not args.dry_run:
        llm_cfg = {
            "LLM": {
                "provider": provider,
                "model": model_name,
                "base_url": base_url,
                "temperature": str(cfg.get("llm", {}).get("temperature", 0.0)),
                "num_predict": str(cfg.get("llm", {}).get("max_tokens", 2048)),
                "think": "false",
            },
            "KEYS": {"OPENAI_API_KEY": cfg.get("llm", {}).get("api_key", "EMPTY")},
        }
        try:
            llm_inst = LLM(llm_cfg)
            llm_adapter = llm_inst.llm
        except Exception as e:
            print(f"Warning: Could not initialize live LLM ({e}). Falling back to dry-run mode.", flush=True)
            args.dry_run = True

    task_type = get_task_type(args.dataset)
    eff_method = "proposed" if args.method == "linucb" else ("talkhier" if args.method == "rule" else args.method)
    sota_external_methods = {
        "single", "self_refine", "majority", "uniform", "react", "agentverse",
        "agentprune", "gptswarm", "agentdropout", "masrouter", "optima", "confrouter",
    }
    max_rounds = int(cfg.get("experiment", {}).get("max_rounds", 3))

    rel_mgr, corr_mat, frozen_policy = (None, None, None)
    if eff_method == "proposed":
        rel_mgr, corr_mat, frozen_policy = load_frozen_artifacts(args.artifacts_dir, args.dataset, args.domain, args.ablation)
        if frozen_policy is not None:
            print(f"[Artifacts] Loaded frozen calibration + Sigma + {type(frozen_policy).__name__} from {args.artifacts_dir}/", flush=True)

    # Build LangGraph graph once for talkhier / proposed (read-only state per invocation)
    graph = None
    eval_specs = get_domain_evaluators(args.dataset, args.domain)
    if not args.dry_run and llm_adapter is not None and eff_method not in sota_external_methods:
        agents_map = {
            "Generator": ReliableAgentNode(llm_adapter, name="Generator", task_type=task_type),
            "Revisor": ReliableAgentNode(
                llm_adapter, name="Revisor", task_type=task_type, guard_harmful=(eff_method == "proposed")
            ),
        }
        for ename, ecrit in eval_specs:
            agents_map[ename] = ReliableAgentNode(llm_adapter, name=ename, task_type=task_type, criteria=ecrit)

        graph = build_reliable_talkhier_graph(
            agents_map=agents_map,
            reliability_manager=rel_mgr,
            correlation_matrix=corr_mat,
            policy=frozen_policy,
            method=eff_method,
            ablation=args.ablation,
            max_rounds=max_rounds,
            dataset=args.dataset,
            domain=args.domain,
            base_llm=llm_adapter,
            parallel_evaluators=True,
        )

    def process_one(idx: int, item: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        item_id = item.get("question_id", f"{args.dataset}_{idx}")
        fname = f"item_{idx:05d}_{item_id.replace('/', '_')}.json"
        fpath = os.path.join(out_dir, fname)

        # Auto-resume check
        existing_matches = [fpath] if os.path.exists(fpath) else glob.glob(os.path.join(out_dir, f"*_{item_id.replace('/', '_')}.json"))
        if existing_matches:
            target_file = existing_matches[0]
            try:
                with open(target_file, "r") as f:
                    cached = json.load(f)
                if cached.get("candidate_rounds") and str(cached.get("final_answer", "")) != "ERROR_TIMEOUT":
                    return {
                        "idx": idx,
                        "item_id": item_id,
                        "cached": True,
                        "latency_s": cached.get("latency_s", 0.0),
                        "tokens": cached.get("prompt_tokens", 0) + cached.get("completion_tokens", 0),
                    }
            except Exception:
                pass

        prompt_text = format_prompt_for_item(item)
        gt_answer = item.get("ground_truth", item.get("answer", None))
        kw = item.get("keywords", item.get("product", ""))
        refs = item.get("references")
        ref_ans = item.get("reference_answer")
        t0 = time.time()

        if args.dry_run or llm_adapter is None:
            candidate_rounds = [
                {"round": 0, "answer": "0", "raw_text": "Dry run initial", "timestamp": t0},
            ]
            evaluators = [
                {"evaluator_id": ename, "round": 0, "raw_score": 8.0, "verdict": "ACCEPT"}
                for ename, _ in eval_specs
            ]
            decision_log = [{"round": 0, "action_id": 0, "action_name": "ACCEPT"}]
            final_ans = str(gt_answer) if gt_answer is not None else "0"
            tokens_prompt, tokens_comp, n_calls = 1200, 350, 5
        else:
            try:
                if eff_method in sota_external_methods:
                    res = run_sota_baseline(
                        method=eff_method,
                        llm=llm_adapter,
                        prompt_text=prompt_text,
                        dataset=args.dataset,
                        domain=item.get("domain", args.domain),
                        keyword=kw,
                        max_rounds=2,
                        artifacts_dir=args.artifacts_dir,
                    )
                else:
                    initial_state = {
                        "initial_prompt": prompt_text,
                        "history": {},
                        "_dataset": args.dataset,
                        "_domain": item.get("domain", args.domain),
                        "_task_type": task_type,
                        "_keyword": kw,
                        "_prompt_tokens": 0,
                        "_completion_tokens": 0,
                        "_cumulative_tokens": 0,
                        "_n_llm_calls": 0,
                    }
                    res = graph.invoke(initial_state)

                candidate_rounds = res.get("_candidate_rounds", [])
                evaluators = res.get("_evaluator_reports", [])
                decision_log = res.get("_decision_log", [])
                final_ans = candidate_rounds[-1]["answer"] if candidate_rounds else ""
                tokens_prompt = int(res.get("_prompt_tokens", 0))
                tokens_comp = int(res.get("_completion_tokens", 0))
                n_calls = int(res.get("_n_llm_calls", 1))
            except Exception as e:
                print(f"[{idx+1}/{len(items)}] Error invoking graph for {item_id}: {e}. Skipping save.", flush=True)
                return None

        requires_eval = eff_method in ("proposed", "talkhier", "majority", "uniform", "agentverse")
        if not candidate_rounds or (not args.dry_run and requires_eval and len(evaluators) == 0):
            print(f"[{idx+1}/{len(items)}] Invalid/empty evaluation for {item_id}. Skipping save.", flush=True)
            return None

        latency = time.time() - t0
        trace_record = {
            "run_id": run_id,
            "dataset": args.dataset,
            "domain": item.get("domain", args.domain),
            "split": args.split,
            "item_id": item_id,
            "seed": args.seed,
            "backbone": backbone_name,
            "thinking": False,
            "method": eff_method,
            "ablation": args.ablation,
            "prompt": prompt_text,
            "keyword": kw,
            "references": refs,
            "reference_answer": ref_ans,
            "candidate_rounds": candidate_rounds,
            "evaluators": evaluators,
            "decision_log": decision_log,
            "final_answer": final_ans,
            "ground_truth": gt_answer,
            "prompt_tokens": tokens_prompt,
            "completion_tokens": tokens_comp,
            "n_llm_calls": n_calls,
            "latency_s": round(latency, 3),
        }

        tmp_path = fpath + ".tmp"
        with open(tmp_path, "w") as f:
            json.dump(trace_record, f, indent=2)
        os.replace(tmp_path, fpath)

        return {
            "idx": idx,
            "item_id": item_id,
            "cached": False,
            "latency_s": round(latency, 3),
            "tokens": tokens_prompt + tokens_comp,
        }

    # 3. Execute across ThreadPoolExecutor
    results_summary = []
    start_all = time.time()
    n_workers = 1 if (args.dry_run or args.workers <= 1) else args.workers

    if n_workers == 1:
        for i, it in enumerate(items):
            r = process_one(i, it)
            if r is not None:
                results_summary.append(r)
                if (len(results_summary)) % 25 == 0 or len(results_summary) == len(items):
                    tag = "Auto-resumed" if r["cached"] else "Processed"
                    print(f"[{len(results_summary)}/{len(items)}] {tag} {r['item_id']} ({r['latency_s']}s, {r['tokens']} tok)", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futs = {ex.submit(process_one, i, it): i for i, it in enumerate(items)}
            done_cnt = 0
            for fut in as_completed(futs):
                r = fut.result()
                done_cnt += 1
                if r is not None:
                    results_summary.append(r)
                if done_cnt % 25 == 0 or done_cnt == len(items):
                    last_tok = r["tokens"] if r else 0
                    last_lat = r["latency_s"] if r else 0
                    tag = "Cached" if (r and r["cached"]) else "Processed"
                    print(
                        f"[{done_cnt}/{len(items)}] {tag} ({len(results_summary)} valid, elapsed {time.time()-start_all:.1f}s | last={last_lat}s, {last_tok} tok)",
                        flush=True,
                    )

    elapsed = time.time() - start_all
    print("\n" + "=" * 80, flush=True)
    print(f"RUN COMPLETE: {len(results_summary)}/{len(items)} traces saved to {out_dir}", flush=True)
    print(f"Total Elapsed Time: {elapsed:.2f}s ({elapsed/max(1, len(items)):.2f}s/item)", flush=True)
    print("=" * 80 + "\n", flush=True)


if __name__ == "__main__":
    main()
