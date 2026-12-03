#!/usr/bin/env python3
"""Step 2: Run the 100-sample PluralJudge-RL OpenRouter pilot experiments.

Runs:
  Part A: Core conditions (majority_binary, pluralistic_dist, permuted_dist) across 3 cheap models
  Part B: Personalization ablations (demographic_cond, behavioral_cond, hybrid_cond) across 2 models
  Part C: GRPO multi-rollout diagnostics (K=4 stochastic rollouts at T=0.9) across 2 models

All raw LLM responses are disk-cached and saved to data/processed/pilot_predictions.json
so analysis can be iterated with zero additional API cost.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.openrouter_client import OpenRouterClient
from pluraljudge.prompts import build_messages
from pluraljudge.rewards import parse_judge_output

MODELS_CORE = [
    "google/gemini-2.5-flash-lite",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "meta-llama/llama-3.1-8b-instruct",
]

MODELS_PERSONALIZATION = [
    "google/gemini-2.5-flash-lite",
    "qwen/qwen3-30b-a3b-instruct-2507",
]

MODELS_GRPO_ROLLOUTS = [
    "qwen/qwen3-30b-a3b-instruct-2507",
    "meta-llama/llama-3.1-8b-instruct",
]

CORE_CONDITIONS = ["majority_binary", "pluralistic_dist", "permuted_dist"]
PERSONALIZATION_CONDITIONS = ["demographic_cond", "behavioral_cond", "hybrid_cond"]


def run_condition(
    client: OpenRouterClient,
    samples: List[Dict[str, Any]],
    model: str,
    condition: str,
    temperature: float = 0.0,
    max_tokens: int = 420,
    max_workers: int = 10,
) -> List[Dict[str, Any]]:
    tasks = [
        {
            "model": model,
            "messages": build_messages(s, condition),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "rollout_idx": 0,
        }
        for s in samples
    ]
    t0 = time.time()
    raw_outs = client.run_batch(tasks, max_workers=max_workers)
    # Retry only length-truncated outputs (e.g., high-fertility Devanagari reasoning) with larger max_tokens
    retry_idxs = [i for i, out in enumerate(raw_outs) if out.get("finish_reason") == "length"]
    if retry_idxs:
        retry_tasks = [{**tasks[i], "max_tokens": 750} for i in retry_idxs]
        retry_outs = client.run_batch(retry_tasks, max_workers=max_workers)
        for i, rout in zip(retry_idxs, retry_outs):
            raw_outs[i] = rout
    dt = time.time() - t0

    require_dist = condition != "majority_binary"
    parsed_list = []
    valid_cnt = 0
    cost_sum = 0.0
    for s, out in zip(samples, raw_outs):
        p = parse_judge_output(out.get("content", ""), require_distribution=require_dist)
        if p.valid:
            valid_cnt += 1
        cost_sum += float(out.get("cost_usd", 0.0))
        parsed_list.append(
            {
                "sample_idx": s["sample_idx"],
                "example_id": s["example_id"],
                "model": model,
                "condition": condition,
                "valid": p.valid,
                "error": p.error,
                "pred_choice": p.preferred_response,
                "pred_dist": p.distribution,
                "reasoning": p.reasoning,
                "disagreement": p.disagreement,
                "recommend_human_review": p.recommend_human_review,
                "reason_categories": p.reason_categories,
                "cost_usd": out.get("cost_usd", 0.0),
                "prompt_tokens": out.get("prompt_tokens", 0),
                "completion_tokens": out.get("completion_tokens", 0),
                "latency_s": out.get("latency_s", 0.0),
                "raw_content": out.get("content", ""),
            }
        )

    print(
        f"  [{model:35s} | {condition:18s}] "
        f"valid={valid_cnt:3d}/{len(samples)}  cost=${cost_sum:.4f}  time={dt:.1f}s"
    )
    return parsed_list


def run_grpo_rollouts(
    client: OpenRouterClient,
    samples: List[Dict[str, Any]],
    model: str,
    k_rollouts: int = 4,
    temperature: float = 0.9,
    max_tokens: int = 420,
    max_workers: int = 12,
) -> List[Dict[str, Any]]:
    tasks = []
    index_map = []
    for s in samples:
        msgs = build_messages(s, "pluralistic_dist")
        for r_idx in range(k_rollouts):
            tasks.append(
                {
                    "model": model,
                    "messages": msgs,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "rollout_idx": r_idx + 1,
                }
            )
            index_map.append((s["sample_idx"], s["example_id"], r_idx))

    t0 = time.time()
    raw_outs = client.run_batch(tasks, max_workers=max_workers)
    retry_idxs = [i for i, out in enumerate(raw_outs) if out.get("finish_reason") == "length"]
    if retry_idxs:
        retry_tasks = [{**tasks[i], "max_tokens": 750} for i in retry_idxs]
        retry_outs = client.run_batch(retry_tasks, max_workers=max_workers)
        for i, rout in zip(retry_idxs, retry_outs):
            raw_outs[i] = rout
    dt = time.time() - t0

    grouped: Dict[int, List[Dict[str, Any]]] = {s["sample_idx"]: [] for s in samples}
    valid_cnt = 0
    cost_sum = 0.0
    for (sidx, ex_id, r_idx), out in zip(index_map, raw_outs):
        p = parse_judge_output(out.get("content", ""), require_distribution=True)
        if p.valid:
            valid_cnt += 1
        cost_sum += float(out.get("cost_usd", 0.0))
        grouped[sidx].append(
            {
                "rollout_idx": r_idx,
                "valid": p.valid,
                "error": p.error,
                "pred_choice": p.preferred_response,
                "pred_dist": p.distribution,
                "reasoning": p.reasoning,
                "disagreement": p.disagreement,
                "recommend_human_review": p.recommend_human_review,
                "reason_categories": p.reason_categories,
                "cost_usd": out.get("cost_usd", 0.0),
            }
        )

    out_records = []
    for s in samples:
        rlist = sorted(grouped[s["sample_idx"]], key=lambda x: x["rollout_idx"])
        out_records.append(
            {
                "sample_idx": s["sample_idx"],
                "example_id": s["example_id"],
                "model": model,
                "k_rollouts": k_rollouts,
                "temperature": temperature,
                "rollouts": rlist,
            }
        )

    print(
        f"  [{model:35s} | grpo_K={k_rollouts} T={temperature}] "
        f"valid={valid_cnt:3d}/{len(tasks)}  cost=${cost_sum:.4f}  time={dt:.1f}s"
    )
    return out_records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=100, help="Number of pilot samples to run")
    parser.add_argument("--max-budget", type=float, default=1.50, help="Hard USD spend cap")
    parser.add_argument("--k-rollouts", type=int, default=4, help="GRPO rollouts per sample")
    parser.add_argument("--workers", type=int, default=12, help="Concurrent API threads")
    parser.add_argument("--skip-rollouts", action="store_true")
    parser.add_argument("--out", type=str, default="data/processed/pilot_predictions.json")
    args = parser.parse_args()

    pilot_path = ROOT / "data" / "processed" / "pilot_100.json"
    with open(pilot_path, "r", encoding="utf-8") as f:
        pilot = json.load(f)
    samples = pilot["samples"][: args.limit]
    print(f"Loaded {len(samples)} pilot samples from {pilot_path}")

    client = OpenRouterClient(
        cache_dir=ROOT / "data" / "cache" / "openrouter",
        max_budget_usd=args.max_budget,
    )

    all_results: Dict[str, Any] = {
        "n_samples": len(samples),
        "conditions": {},
        "grpo_rollouts": {},
    }

    print("\n=== Part A: Core Conditions (Majority vs Pluralistic vs Permuted) ===")
    for model in MODELS_CORE:
        all_results["conditions"].setdefault(model, {})
        for cond in CORE_CONDITIONS:
            all_results["conditions"][model][cond] = run_condition(
                client, samples, model, cond, temperature=0.0, max_workers=args.workers
            )

    print("\n=== Part B: Personalization Ablations (Demographic vs Behavioral vs Hybrid) ===")
    for model in MODELS_PERSONALIZATION:
        all_results["conditions"].setdefault(model, {})
        for cond in PERSONALIZATION_CONDITIONS:
            all_results["conditions"][model][cond] = run_condition(
                client, samples, model, cond, temperature=0.0, max_workers=args.workers
            )

    if not args.skip_rollouts:
        print(f"\n=== Part C: GRPO Rollout Diagnostics (K={args.k_rollouts}, T=0.9) ===")
        for model in MODELS_GRPO_ROLLOUTS:
            all_results["grpo_rollouts"][model] = run_grpo_rollouts(
                client,
                samples,
                model,
                k_rollouts=args.k_rollouts,
                temperature=0.9,
                max_workers=args.workers,
            )

    stats = client.stats()
    all_results["client_stats"] = stats
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\n=== Run Complete ===")
    print(json.dumps(stats, indent=2))
    print(f"Saved predictions -> {out_path}")


if __name__ == "__main__":
    main()
