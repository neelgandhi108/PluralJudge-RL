#!/usr/bin/env python3
"""Step 6: Run the ~$1.00 USD N=500 position-debiased multilingual PluralJudge scale-up experiment.

Doubles down on our strongest pilot findings across 4 diverse cheap OpenRouter models:
  - google/gemini-2.5-flash-lite
  - openai/gpt-4.1-nano
  - qwen/qwen3-30b-a3b-instruct-2507
  - mistralai/mistral-small-24b-instruct-2501

Uses anchor-free JSON schema placeholders (<float> instead of 0.25) to eliminate the
uniform-anchoring artifact discovered in our 100-sample pilot.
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
from pluraljudge.prompts import (
    LANG_NAMES,
    TAXONOMY_STR,
    _format_behavioral_history,
    _format_candidates,
    _format_demographics,
)
from pluraljudge.rewards import parse_judge_output

MODELS_4 = [
    "google/gemini-2.5-flash-lite",
    "openai/gpt-4.1-nano",
    "qwen/qwen3-30b-a3b-instruct-2507",
    "mistralai/mistral-small-24b-instruct-2501",
]

MODELS_PERS = [
    "google/gemini-2.5-flash-lite",
    "openai/gpt-4.1-nano",
]

SYS_MAJORITY_V2 = (
    "You are an expert multilingual LLM-as-a-Judge evaluating four candidate assistant responses "
    "(A, B, C, D) to a user prompt. Select the single best response most likely to be preferred by "
    "a human evaluator. Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
    '{"reasoning": "<concise 1-2 sentence evaluation>", '
    '"preferred_response": "<A|B|C|D>", '
    f'"reason_categories": ["<1 to 3 from: {TAXONOMY_STR}>"]}}'
)

SYS_PLURAL_V2 = (
    "You are PluralJudge, a population-aware and disagreement-calibrated multilingual LLM-as-a-Judge. "
    "Given a user prompt and four candidate responses (A, B, C, D), estimate the true fraction of "
    "human annotators who would prefer each response. Probabilities must sum strictly to 1.00.\n"
    "- When one response is clearly stronger, assign it higher mass (e.g., 0.65-0.85) rather than flat scores.\n"
    "- When multiple responses are genuinely competitive or involve value/style trade-offs, spread probability "
    "mass across the plausible contenders to reflect real human disagreement.\n"
    "Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
    "{\n"
    '  "reasoning": "<concise 1-2 sentence evaluation of strengths and likely disagreement>",\n'
    '  "preference_distribution": {"A": <float>, "B": <float>, "C": <float>, "D": <float>},\n'
    '  "preferred_response": "<A|B|C|D matching the highest probability>",\n'
    '  "disagreement": "<low|moderate|high>",\n'
    '  "recommend_human_review": <true|false>,\n'
    f'  "reason_categories": ["<1 to 3 from: {TAXONOMY_STR}>"]\n'
    "}"
)

SYS_PERS_V2 = (
    "You are PluralJudge, a personalized and disagreement-calibrated multilingual LLM-as-a-Judge. "
    "Given context about a SPECIFIC human evaluator plus a new user prompt and four candidate "
    "responses (A, B, C, D), estimate the calibrated probability distribution over which response "
    "THIS SPECIFIC evaluator will prefer (four floats summing strictly to 1.00).\n"
    "Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
    "{\n"
    '  "reasoning": "<concise 1-2 sentence analysis connecting responses to this evaluator>",\n'
    '  "preference_distribution": {"A": <float>, "B": <float>, "C": <float>, "D": <float>},\n'
    '  "preferred_response": "<A|B|C|D matching the highest probability>",\n'
    '  "disagreement": "<low|moderate|high>",\n'
    '  "recommend_human_review": <true|false>,\n'
    f'  "reason_categories": ["<1 to 3 from: {TAXONOMY_STR}>"]\n'
    "}"
)


def build_v2_messages(sample: Dict[str, Any], condition: str) -> List[Dict[str, str]]:
    lang_code = sample["language"]
    lang_name = LANG_NAMES.get(lang_code, lang_code)
    if condition == "permuted_dist":
        perm = sample["perm_new_to_orig"]
        responses = {nl: sample["responses"][ol] for nl, ol in perm.items()}
    else:
        responses = sample["responses"]

    base = (
        f"Language: {lang_name} ({lang_code})\n"
        f"User Prompt:\n{sample['prompt']}\n\n"
        f"{_format_candidates(responses)}"
    )
    if condition == "majority_binary":
        return [{"role": "system", "content": SYS_MAJORITY_V2}, {"role": "user", "content": base}]
    if condition in ("pluralistic_dist", "permuted_dist"):
        return [{"role": "system", "content": SYS_PLURAL_V2}, {"role": "user", "content": base}]
    if condition == "demographic_cond":
        return [
            {"role": "system", "content": SYS_PERS_V2},
            {"role": "user", "content": f"{_format_demographics(sample)}\n\n### New Evaluation Task\n{base}"},
        ]
    if condition == "behavioral_cond":
        return [
            {"role": "system", "content": SYS_PERS_V2},
            {"role": "user", "content": f"{_format_behavioral_history(sample)}\n\n### New Evaluation Task\n{base}"},
        ]
    raise ValueError(f"Unknown condition: {condition}")


def run_stage(
    client: OpenRouterClient,
    samples: List[Dict[str, Any]],
    model: str,
    condition: str,
    max_tokens: int = 380,
    max_workers: int = 24,
) -> List[Dict[str, Any]]:
    tasks = [
        {
            "model": model,
            "messages": build_v2_messages(s, condition),
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "rollout_idx": 0,
        }
        for s in samples
    ]
    t0 = time.time()
    raw_outs = client.run_batch(tasks, max_workers=max_workers)
    retry_idxs = [i for i, out in enumerate(raw_outs) if out.get("finish_reason") == "length"]
    if retry_idxs:
        retry_tasks = [{**tasks[i], "max_tokens": 750} for i in retry_idxs]
        retry_outs = client.run_batch(retry_tasks, max_workers=max_workers)
        for i, rout in zip(retry_idxs, retry_outs):
            raw_outs[i] = rout
    dt = time.time() - t0

    req_dist = condition != "majority_binary"
    parsed = []
    valid_cnt = 0
    cost_sum = 0.0
    for s, out in zip(samples, raw_outs):
        p = parse_judge_output(out.get("content", ""), require_distribution=req_dist)
        if p.valid:
            valid_cnt += 1
        cost_sum += float(out.get("cost_usd", 0.0))
        parsed.append(
            {
                "sample_idx": s["sample_idx"],
                "example_id": s["example_id"],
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
    print(
        f"  [{model:42s} | {condition:17s} | N={len(samples):3d}] "
        f"valid={valid_cnt:3d}/{len(samples)}  cost=${cost_sum:.4f}  time={dt:.1f}s  "
        f"(session=${client.session_spend_usd:.4f})",
        flush=True,
    )
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-budget", type=float, default=1.05)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--stage", type=str, default="all", choices=["all", "core", "perm", "pers"])
    args = parser.parse_args()

    data = json.load(open(ROOT / "data" / "processed" / "scale_500.json", encoding="utf-8"))
    samples: List[Dict[str, Any]] = data["samples"]
    # 200-sample stratified subset (first 40 per language) for position-swap audit
    perm_samples = [s for i, s in enumerate(samples) if (i % 100) < 40]

    out_path = ROOT / "data" / "processed" / "scale500_predictions.json"
    if out_path.exists():
        results = json.load(open(out_path, encoding="utf-8"))
    else:
        results = {"n_samples": len(samples), "n_perm_samples": len(perm_samples), "conditions": {}}

    client = OpenRouterClient(
        cache_dir=ROOT / "data" / "cache" / "openrouter_scale500",
        max_budget_usd=args.max_budget,
        timeout_s=25.0,
    )

    def _save() -> None:
        results["last_client_stats"] = client.stats()
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)

    if args.stage in ("all", "core"):
        print("\n=== Stage 1: Core N=500 (Majority vs Pluralistic v2 across 4 models) ===", flush=True)
        for m in MODELS_4:
            results["conditions"].setdefault(m, {})
            for cond in ("majority_binary", "pluralistic_dist"):
                results["conditions"][m][cond] = run_stage(client, samples, m, cond, max_workers=args.workers)
                _save()

    if args.stage in ("all", "perm"):
        print("\n=== Stage 2: Position-Swap Audit N=200 (40/lang across 4 models) ===", flush=True)
        for m in MODELS_4:
            results["conditions"].setdefault(m, {})
            results["conditions"][m]["permuted_dist"] = run_stage(
                client, perm_samples, m, "permuted_dist", max_workers=args.workers
            )
            _save()

    if args.stage in ("all", "pers"):
        print("\n=== Stage 3: Personalization N=500 (Demographic vs Behavioral on top 2 models) ===", flush=True)
        for m in MODELS_PERS:
            results["conditions"].setdefault(m, {})
            for cond in ("demographic_cond", "behavioral_cond"):
                results["conditions"][m][cond] = run_stage(client, samples, m, cond, max_workers=args.workers)
                _save()

    print("\n=== Scale-500 Run Finished ===", flush=True)
    print(json.dumps(client.stats(), indent=2), flush=True)


if __name__ == "__main__":
    main()
