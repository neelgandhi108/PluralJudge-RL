"""Core training & evaluation routines for PluralJudge-RL baselines and multi-reward GRPO.

Implements on a shared open-weight backbone (Qwen/Qwen3-4B-Instruct-2507 + LoRA r=16):
  Baselines:
    - B1_bt_rm           : Pairwise Bradley-Terry Reward Model (+ val temperature scaling)
    - B2_soft_label_sft  : Direct Soft-Label Cross-Entropy / KL SFT over {A, B, C, D} token logits
    - B3_dpo_judge       : Pairwise DPO on generative JSON judge outputs (calibrated vs overconfident)
    - M1_sft_dist_fair   : Completion-only generative JSON SFT (token-level CE control)
  GRPO RL Policies (pure PyTorch + PEFT, KV-cached batched rollouts, adapter-disabled ref KL):
    - M2_grpo_binary     : Binary accuracy reward R_ind in {0, 1}
    - M3_grpo_dist       : Distributional proper scoring rule R_dist (scaled negative Brier)
    - M5_grpo_dist_pos   : Joint Distributional + Online Paired-Permutation Consistency (R_dist + R_pos)
    - M6_grpo_personalize: Behavioral-Conditioned Personalization RL from single-vote proper scoring
                           (0.5 * R_brier_ind + 0.5 * R_ctx_norm) on contrastive unseen-annotator pairs
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .metrics import brier_score, clustered_bootstrap_ci, evaluate_predictions, nll_score
from .prompts import LANG_NAMES, TAXONOMY_STR, _format_candidates, _format_demographics
from .rewards import (
    LABELS,
    one_hot_dist,
    parse_judge_output,
    reward_distributional_brier,
    reward_individual,
    reward_position_consistency,
    unpermute_distribution,
)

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

SYS_PERSONALIZED_V2 = (
    "You are PluralJudge, a personalized and disagreement-calibrated multilingual LLM-as-a-Judge. "
    "You are given context about a SPECIFIC human evaluator (either demographic profile or prior "
    "preference history from unrelated conversations) along with a new user prompt and four candidate "
    "responses (A, B, C, D).\n"
    "Estimate the calibrated probability distribution over which response THIS SPECIFIC evaluator "
    "will prefer. Probabilities must sum strictly to 1.00.\n"
    "- Compare the evaluator's demonstrated tastes (e.g., detail vs. conciseness, tone, formatting, "
    "directness, cultural style, values) against the four responses.\n"
    "- Assign higher probability to responses aligned with both quality and this evaluator's demonstrated "
    "preferences, while retaining uncertainty when multiple responses fit.\n"
    "Respond ONLY with a valid JSON object (no markdown, no extra text):\n"
    "{\n"
    '  "reasoning": "<concise 1-2 sentence analysis linking response qualities to this evaluator>",\n'
    '  "preference_distribution": {"A": <float>, "B": <float>, "C": <float>, "D": <float>},\n'
    '  "preferred_response": "<A|B|C|D matching the highest probability>",\n'
    '  "disagreement": "<low|moderate|high>",\n'
    '  "recommend_human_review": <true|false>,\n'
    f'  "reason_categories": ["<1 to 3 from: {TAXONOMY_STR}>"]\n'
    "}"
)

SYS_SOFT_LOGIT = (
    "You are a multilingual LLM-as-a-Judge evaluating four candidate assistant responses (A, B, C, D) "
    "to a user prompt. Decide which response human evaluators prefer. "
    "Output ONLY a single uppercase letter: A, B, C, or D."
)

SYS_BT_RM = (
    "You are an expert multilingual evaluator assessing the quality and human helpfulness of an "
    "assistant response to a user prompt."
)


def _trunc(s: Optional[str], n: int) -> str:
    if not isinstance(s, str):
        return ""
    return s if len(s) <= n else s[:n].rstrip() + "..."


def format_behavioral_concise(sample: Dict[str, Any]) -> str:
    supp = sample.get("support_examples") or []
    if not supp:
        return "### Evaluator Prior Preferences\nNo prior examples available."
    blocks = ["### Evaluator Prior Preferences (unrelated conversations)"]
    for i, ex in enumerate(supp[:3], start=1):
        fb = _trunc(ex.get("human_feedback"), 160)
        fb_str = f"\n  Evaluator note: {fb}" if fb else ""
        blocks.append(
            f"Prior {i}:\n"
            f"  Prompt: {_trunc(ex.get('prompt'), 150)}\n"
            f"  Preferred: {_trunc(ex.get('chosen_response'), 190)}\n"
            f"  Rejected: {_trunc(ex.get('rejected_response_sample'), 140)}"
            f"{fb_str}"
        )
    return "\n\n".join(blocks)


def build_v2_messages(sample: Dict[str, Any], condition: str) -> List[Dict[str, str]]:
    """Build anchor-free v2 chat messages for any evaluation or training condition."""
    lang_code = sample.get("language", "en")
    lang_name = LANG_NAMES.get(lang_code, lang_code)

    if condition in ("permuted_dist", "soft_logit_permuted"):
        perm = sample["perm_new_to_orig"]
        responses = {nl: sample["responses"][ol] for nl, ol in perm.items()}
    else:
        responses = sample["responses"]

    # Keep response excerpts compact when prepending behavioral history to avoid prompt truncation
    max_resp_chars = 780 if condition in ("behavioral_cond", "soft_logit_behavioral") else 1050
    compact_resps = {k: _trunc(responses[k], max_resp_chars) for k in LABELS}

    base = (
        f"Language: {lang_name} ({lang_code})\n"
        f"User Prompt:\n{_trunc(sample['prompt'], 550)}\n\n"
        f"{_format_candidates(compact_resps)}"
    )

    if condition == "majority_binary":
        return [{"role": "system", "content": SYS_MAJORITY_V2}, {"role": "user", "content": base}]
    if condition in ("pluralistic_dist", "permuted_dist"):
        return [{"role": "system", "content": SYS_PLURAL_V2}, {"role": "user", "content": base}]
    if condition == "demographic_cond":
        user_msg = f"{_format_demographics(sample)}\n\n### New Evaluation Task\n{base}"
        return [{"role": "system", "content": SYS_PERSONALIZED_V2}, {"role": "user", "content": user_msg}]
    if condition == "behavioral_cond":
        user_msg = f"{format_behavioral_concise(sample)}\n\n### New Evaluation Task\n{base}"
        return [{"role": "system", "content": SYS_PERSONALIZED_V2}, {"role": "user", "content": user_msg}]
    if condition in ("soft_logit", "soft_logit_permuted"):
        return [
            {"role": "system", "content": SYS_SOFT_LOGIT},
            {"role": "user", "content": f"{base}\n\nPreferred response letter (A, B, C, or D):"},
        ]
    if condition == "soft_logit_behavioral":
        user_msg = (
            f"{format_behavioral_concise(sample)}\n\n### New Evaluation Task\n{base}\n\n"
            "Preferred response letter for THIS evaluator (A, B, C, or D):"
        )
        return [{"role": "system", "content": SYS_SOFT_LOGIT}, {"role": "user", "content": user_msg}]
    raise ValueError(f"Unknown condition: {condition}")


def build_bt_messages(sample: Dict[str, Any], label: str, permuted: bool = False) -> List[Dict[str, str]]:
    """Build single-candidate chat prompt for Bradley-Terry reward scoring."""
    lang_code = sample.get("language", "en")
    lang_name = LANG_NAMES.get(lang_code, lang_code)
    if permuted:
        orig_lbl = sample["perm_new_to_orig"][label]
        resp_text = sample["responses"][orig_lbl]
    else:
        resp_text = sample["responses"][label]
    return [
        {"role": "system", "content": SYS_BT_RM},
        {"role": "user", "content": f"Language: {lang_name} ({lang_code})\nUser Prompt:\n{_trunc(sample['prompt'], 550)}"},
        {"role": "assistant", "content": _trunc(resp_text, 1050)},
    ]


def format_chat_prompt(tokenizer: Any, msgs: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
    kw: Dict[str, Any] = {"tokenize": False, "add_generation_prompt": add_generation_prompt}
    if "enable_thinking" in inspect.signature(tokenizer.apply_chat_template).parameters:
        kw["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(msgs, **kw)
    except TypeError:
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt)


def make_sft_target_json(sample: Dict[str, Any], use_emp: bool = True) -> str:
    emp = sample["empirical_dist"] if use_emp else one_hot_dist(sample["human_choice"])
    winner = max(LABELS, key=lambda k: emp[k])
    bucket = sample.get("disagreement_bucket") or "moderate"
    fb = sample.get("human_feedback")
    if isinstance(fb, str) and fb.strip():
        reasoning = fb.strip().replace("\n", " ")[:200]
    else:
        reasoning = (
            f"Response {winner} best addresses the prompt overall, while human preference "
            f"disagreement across candidates is {bucket}."
        )
    obj = {
        "reasoning": reasoning,
        "preference_distribution": {k: round(float(emp[k]), 3) for k in LABELS},
        "preferred_response": winner,
        "disagreement": bucket,
        "recommend_human_review": bucket == "high",
        "reason_categories": ["clarity", "practicality"],
    }
    diff = round(1.0 - sum(obj["preference_distribution"].values()), 3)
    obj["preference_distribution"][winner] = round(obj["preference_distribution"][winner] + diff, 3)
    return json.dumps(obj, ensure_ascii=False)


def make_dpo_pair_json(sample: Dict[str, Any]) -> Tuple[str, str]:
    """Construct length-matched (chosen, rejected) JSON completions for pairwise DPO.

    Chosen: true empirical distribution + true majority winner + true disagreement flag.
    Rejected: identical reasoning string, but overconfident wrong distribution peaking on
    the least-preferred candidate (0.76 vs 0.08/0.08/0.08) with low disagreement.
    """
    emp = sample["empirical_dist"]
    winner = max(LABELS, key=lambda k: emp[k])
    worst = min(LABELS, key=lambda k: (emp[k], k != winner))
    bucket = sample.get("disagreement_bucket") or "moderate"
    fb = sample.get("human_feedback")
    if isinstance(fb, str) and fb.strip():
        reasoning = fb.strip().replace("\n", " ")[:180]
    else:
        reasoning = (
            f"Evaluating clarity, accuracy, and relevance across candidates shows {bucket} human disagreement."
        )

    chosen_dist = {k: round(float(emp[k]), 3) for k in LABELS}
    diff = round(1.0 - sum(chosen_dist.values()), 3)
    chosen_dist[winner] = round(chosen_dist[winner] + diff, 3)

    rej_dist = {k: (0.76 if k == worst else 0.08) for k in LABELS}

    chosen_obj = {
        "reasoning": reasoning,
        "preference_distribution": chosen_dist,
        "preferred_response": winner,
        "disagreement": bucket,
        "recommend_human_review": bucket == "high",
        "reason_categories": ["clarity", "practicality"],
    }
    rej_obj = {
        "reasoning": reasoning,
        "preference_distribution": rej_dist,
        "preferred_response": worst,
        "disagreement": "low",
        "recommend_human_review": False,
        "reason_categories": ["clarity", "practicality"],
    }
    return json.dumps(chosen_obj, ensure_ascii=False), json.dumps(rej_obj, ensure_ascii=False)


def reward_context_norm(pred_dist: Dict[str, float], human_choice: str, floor: float = 0.05) -> float:
    """Bounded strictly-proper log-score in [0, 1] for single-vote personalization RL."""
    p_y = max(floor, min(1.0, float(pred_dist[human_choice])))
    return float(1.0 + math.log(p_y) / abs(math.log(floor)))


def reward_personalize_single_vote(pred_dist: Dict[str, float], human_choice: str) -> float:
    """Convex combination of two strictly proper scoring rules (Brier + bounded log-score) in [0, 1]."""
    r_brier = reward_distributional_brier(pred_dist, one_hot_dist(human_choice))
    r_ctx = reward_context_norm(pred_dist, human_choice)
    return 0.50 * r_brier + 0.50 * r_ctx


def permute_target_dist(orig_dist: Dict[str, float], perm_new_to_orig: Dict[str, str]) -> Dict[str, float]:
    """Map an original target distribution into the displayed permuted slot coordinates."""
    return {nl: float(orig_dist[ol]) for nl, ol in perm_new_to_orig.items()}


def compute_grpo_batch_rewards_and_advantages(
    completions: Sequence[str],
    prompt_metas: Sequence[Dict[str, Any]],
    mode: str,
    num_generations: int,
) -> Tuple[List[float], List[float], Dict[str, float]]:
    """Pure-Python GRPO reward & group-relative advantage computation (unit-testable on CPU).

    `prompt_metas` has length `n_prompts = len(completions) // num_generations`.
    For `mode == 'dist_pos'`, prompts MUST be ordered in adjacent pairs `[orig_0, perm_0, orig_1, perm_1, ...]`.
    """
    n_prompts = len(prompt_metas)
    assert len(completions) == n_prompts * num_generations

    parsed_all = [parse_judge_output(c, require_distribution=True) for c in completions]
    rewards: List[float] = [0.0] * len(completions)
    valid_count = sum(1 for p in parsed_all if p.valid and p.distribution is not None)
    r_dist_vals: List[float] = []
    r_pos_vals: List[float] = []

    if mode in ("binary", "distributional", "personalize"):
        for p_idx, meta in enumerate(prompt_metas):
            for g in range(num_generations):
                idx = p_idx * num_generations + g
                pj = parsed_all[idx]
                if not pj.valid or pj.distribution is None:
                    rewards[idx] = -1.0
                    continue
                if mode == "binary":
                    rewards[idx] = reward_individual(pj.preferred_response or "", meta["human_choice"])
                elif mode == "distributional":
                    rd = reward_distributional_brier(pj.distribution, meta["target_dist"])
                    rewards[idx] = rd
                    r_dist_vals.append(rd)
                elif mode == "personalize":
                    rp = reward_personalize_single_vote(pj.distribution, meta["human_choice"])
                    rewards[idx] = rp
                    r_dist_vals.append(rp)
    elif mode == "dist_pos":
        assert n_prompts % 2 == 0, "dist_pos mode requires paired [orig, perm] prompts!"
        for pair_idx in range(0, n_prompts, 2):
            orig_meta = prompt_metas[pair_idx]
            perm_meta = prompt_metas[pair_idx + 1]
            perm_map = orig_meta["perm_new_to_orig"]
            orig_emp = orig_meta["target_dist"]
            perm_emp = perm_meta["target_dist"]

            orig_slice = list(range(pair_idx * num_generations, (pair_idx + 1) * num_generations))
            perm_slice = list(range((pair_idx + 1) * num_generations, (pair_idx + 2) * num_generations))

            valid_orig_dists = [parsed_all[i].distribution for i in orig_slice if parsed_all[i].valid and parsed_all[i].distribution]
            valid_perm_unperm = [
                unpermute_distribution(parsed_all[i].distribution, perm_map)
                for i in perm_slice
                if parsed_all[i].valid and parsed_all[i].distribution
            ]

            mean_orig = (
                {k: float(np.mean([d[k] for d in valid_orig_dists])) for k in LABELS} if valid_orig_dists else None
            )
            mean_unperm = (
                {k: float(np.mean([d[k] for d in valid_perm_unperm])) for k in LABELS} if valid_perm_unperm else None
            )
            win_orig = max(LABELS, key=lambda k: mean_orig[k]) if mean_orig else None
            win_unperm = max(LABELS, key=lambda k: mean_unperm[k]) if mean_unperm else None

            # Score original rollouts against orig_emp AND unpermuted twin mean
            for idx in orig_slice:
                pj = parsed_all[idx]
                if not pj.valid or pj.distribution is None:
                    rewards[idx] = -1.0
                    continue
                rd = reward_distributional_brier(pj.distribution, orig_emp)
                r_dist_vals.append(rd)
                if mean_unperm is not None:
                    l1 = sum(abs(pj.distribution[k] - mean_unperm[k]) for k in LABELS)
                    rp = max(0.0, 1.0 - 0.5 * l1)
                    ragree = 1.0 if max(LABELS, key=lambda k: pj.distribution[k]) == win_unperm else 0.0
                    r_pos_vals.append(rp)
                    rewards[idx] = 0.45 * rd + 0.40 * rp + 0.15 * ragree
                else:
                    rewards[idx] = rd

            # Score permuted rollouts against perm_emp AND original twin mean
            for idx in perm_slice:
                pj = parsed_all[idx]
                if not pj.valid or pj.distribution is None:
                    rewards[idx] = -1.0
                    continue
                rd = reward_distributional_brier(pj.distribution, perm_emp)
                r_dist_vals.append(rd)
                if mean_orig is not None:
                    p_unp = unpermute_distribution(pj.distribution, perm_map)
                    l1 = sum(abs(p_unp[k] - mean_orig[k]) for k in LABELS)
                    rp = max(0.0, 1.0 - 0.5 * l1)
                    ragree = 1.0 if max(LABELS, key=lambda k: p_unp[k]) == win_orig else 0.0
                    r_pos_vals.append(rp)
                    rewards[idx] = 0.45 * rd + 0.40 * rp + 0.15 * ragree
                else:
                    rewards[idx] = rd
    else:
        raise ValueError(f"Unknown GRPO mode: {mode}")

    # Group-relative advantage normalization (Shao et al., 2024)
    advantages: List[float] = [0.0] * len(completions)
    active_groups = 0
    group_stds: List[float] = []
    for p_idx in range(n_prompts):
        s_i = p_idx * num_generations
        grp = rewards[s_i : s_i + num_generations]
        mu = float(np.mean(grp))
        sd = float(np.std(grp))
        group_stds.append(sd)
        if sd > 1e-6:
            active_groups += 1
            for g in range(num_generations):
                advantages[s_i + g] = (grp[g] - mu) / (sd + 1e-6)
        else:
            for g in range(num_generations):
                advantages[s_i + g] = 0.0

    stats = {
        "mean_reward": round(float(np.mean(rewards)), 4),
        "mean_r_dist": round(float(np.mean(r_dist_vals)), 4) if r_dist_vals else 0.0,
        "mean_r_pos": round(float(np.mean(r_pos_vals)), 4) if r_pos_vals else 0.0,
        "mean_group_std": round(float(np.mean(group_stds)), 4),
        "active_group_rate": round(active_groups / max(1, n_prompts), 4),
        "valid_rate": round(valid_count / max(1, len(completions)), 4),
    }
    return rewards, advantages, stats


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _make_lora_model(model_name: str, lora_r: int = 16, lora_dropout: float = 0.0):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=lora_dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    return model, tok


def _compact_pred_record(pred: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_idx": pred["sample_idx"],
        "annotator_id": pred["annotator_id"],
        "language": pred["language"],
        "human_choice": pred["human_choice"],
        "disagreement_bucket": pred.get("disagreement_bucket"),
        "valid": pred["valid"],
        "pred_choice": pred["pred_choice"],
        "pred_dist": {k: round(float(v), 5) for k, v in pred["pred_dist"].items()} if pred.get("pred_dist") else None,
        "empirical_dist": pred.get("empirical_dist"),
    }


def summarize_predictions(
    preds: Sequence[Dict[str, Any]],
    perm_preds: Optional[Sequence[Dict[str, Any]]] = None,
    perm_samples: Optional[Sequence[Dict[str, Any]]] = None,
    keep_compact_preds: bool = True,
) -> Dict[str, Any]:
    metrics = evaluate_predictions(preds)
    ci_acc = clustered_bootstrap_ci(
        preds,
        lambda rs: float(np.mean([1.0 if (r["valid"] and r["pred_choice"] == r["human_choice"]) else 0.0 for r in rs])),
        cluster_key="annotator_id",
        n_bootstrap=1000,
    )
    ci_be = clustered_bootstrap_ci(
        preds,
        lambda rs: float(
            np.mean(
                [
                    brier_score(
                        (r["pred_dist"] or one_hot_dist(r["pred_choice"])) if r["valid"] else {k: 0.25 for k in LABELS},
                        r["empirical_dist"],
                    )
                    for r in rs
                ]
            )
        ),
        cluster_key="annotator_id",
        n_bootstrap=1000,
    )
    out: Dict[str, Any] = {
        "metrics": metrics,
        "top1_accuracy_95ci": {k: round(v, 4) for k, v in ci_acc.items()},
        "brier_empirical_95ci": {k: round(v, 4) for k, v in ci_be.items()},
    }
    if perm_preds is not None and perm_samples is not None:
        by_idx = {p["sample_idx"]: p for p in preds}
        rpos_vals, flips = [], []
        for s, pp in zip(perm_samples, perm_preds):
            po = by_idx.get(s["sample_idx"])
            if po and po["valid"] and pp["valid"] and po.get("pred_dist") and pp.get("pred_dist"):
                rpos_vals.append(reward_position_consistency(po["pred_dist"], pp["pred_dist"], s["perm_new_to_orig"]))
                flips.append(0.0 if s["perm_new_to_orig"].get(pp["pred_choice"]) == po["pred_choice"] else 1.0)
        out["position_consistency"] = {
            "n_valid_pairs": len(rpos_vals),
            "mean_r_pos": round(float(np.mean(rpos_vals)), 4) if rpos_vals else None,
            "winner_flip_rate": round(float(np.mean(flips)), 4) if flips else None,
        }
    if keep_compact_preds:
        out["compact_preds"] = [_compact_pred_record(p) for p in preds]
        if perm_preds is not None:
            out["compact_perm_preds"] = [_compact_pred_record(p) for p in perm_preds]
    return out


def eval_generative_batched(
    model: Any,
    tokenizer: Any,
    samples: Sequence[Dict[str, Any]],
    condition: str = "pluralistic_dist",
    batch_size: int = 24,
    max_new_tokens: int = 280,
) -> List[Dict[str, Any]]:
    import torch

    model.eval()
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts_text = [format_chat_prompt(tokenizer, build_v2_messages(s, condition), True) for s in samples]
    req_dist = condition != "majority_binary"
    preds: List[Dict[str, Any]] = []
    t0 = time.time()

    with torch.inference_mode():
        for start in range(0, len(prompts_text), batch_size):
            batch_txt = prompts_text[start : start + batch_size]
            batch_s = samples[start : start + batch_size]
            enc = tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2400,
            ).to(model.device)
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for idx_in_b, s in enumerate(batch_s):
                raw = tokenizer.decode(gen[idx_in_b, in_len:], skip_special_tokens=True)
                p = parse_judge_output(raw, require_distribution=req_dist)
                preds.append(
                    {
                        "sample_idx": s["sample_idx"],
                        "example_id": s["example_id"],
                        "annotator_id": s["annotator_id"],
                        "language": s["language"],
                        "human_choice": s["human_choice"],
                        "human_feedback": s.get("human_feedback"),
                        "empirical_dist": s["empirical_dist"],
                        "disagreement_bucket": s["disagreement_bucket"],
                        "valid": p.valid,
                        "error": p.error,
                        "pred_choice": p.preferred_response,
                        "pred_dist": p.distribution,
                        "reasoning": p.reasoning,
                        "disagreement": p.disagreement,
                        "recommend_human_review": p.recommend_human_review,
                        "reason_categories": p.reason_categories,
                    }
                )
    dt = time.time() - t0
    vc = sum(1 for x in preds if x["valid"])
    print(f"    Eval [{condition:18s} | N={len(samples)}] valid={vc}/{len(samples)} in {dt:.1f}s", flush=True)
    return preds


# ---------------------------------------------------------------------------
# Baseline 1: Pairwise Bradley-Terry Reward Model (with val temperature scaling)
# ---------------------------------------------------------------------------
def train_and_eval_bt_rm(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    val_samples: Sequence[Dict[str, Any]],
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    epochs: int = 3,
    lr: float = 5e-5,
    grad_accum: int = 4,
    lora_r: int = 16,
) -> Dict[str, Any]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from scipy.optimize import minimize_scalar
    from transformers import get_cosine_schedule_with_warmup

    print(f"\n>>> Training B1_bt_rm (Bradley-Terry RM, N={len(train_samples)}, {epochs} ep, lr={lr})...", flush=True)
    t0 = time.time()
    model, tok = _make_lora_model(model_name, lora_r=lora_r, lora_dropout=0.05)
    tok.padding_side = "right"
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    hidden_size = int(model.config.hidden_size)
    score_head = nn.Linear(hidden_size, 1, bias=False, device=model.device, dtype=torch.float32)
    nn.init.normal_(score_head.weight, mean=0.0, std=0.01)

    trainable = [p for p in model.parameters() if p.requires_grad] + list(score_head.parameters())
    total_opt_steps = max(1, (len(train_samples) * epochs) // grad_accum)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_opt_steps // 10), total_opt_steps)

    def _score_4(sample: Dict[str, Any], permuted: bool = False) -> torch.Tensor:
        texts = [format_chat_prompt(tok, build_bt_messages(sample, k, permuted=permuted), False) for k in LABELS]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=1150).to(model.device)
        # Run backbone transformer directly (skipping 152k LM head!)
        backbone = getattr(getattr(model, "base_model", model), "model", None)
        inner = getattr(backbone, "model", None) if backbone is not None else None
        if inner is not None:
            out = inner(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            h = out.last_hidden_state  # [4, T, H]
        else:
            out = model(
                input_ids=enc["input_ids"],
                attention_mask=enc["attention_mask"],
                output_hidden_states=True,
                use_cache=False,
            )
            h = out.hidden_states[-1]
        last_idx = enc["attention_mask"].sum(dim=1) - 1  # [4]
        pooled = h[torch.arange(4, device=h.device), last_idx, :].float()  # [4, H]
        return score_head(pooled).squeeze(-1)  # [4]

    rng = np.random.default_rng(42)
    model.train()
    score_head.train()
    opt.zero_grad()
    step_losses: List[float] = []
    micro = 0

    for ep in range(epochs):
        order = rng.permutation(len(train_samples))
        ep_losses: List[float] = []
        for i in order:
            s = train_samples[int(i)]
            scores = _score_4(s, permuted=False)
            y_idx = LABELS.index(s["human_choice"])
            other_idxs = [j for j in range(4) if j != y_idx]
            loss = -F.logsigmoid(scores[y_idx] - scores[other_idxs]).mean()
            (loss / grad_accum).backward()
            ep_losses.append(float(loss.item()))
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        mean_l = float(np.mean(ep_losses))
        step_losses.append(round(mean_l, 4))
        print(f"    [B1_bt_rm] epoch {ep + 1}/{epochs} bt_loss={mean_l:.4f}", flush=True)

    train_s = time.time() - t0
    model.eval()
    score_head.eval()

    def _collect_scores(samples: Sequence[Dict[str, Any]], permuted: bool = False) -> np.ndarray:
        arr = []
        with torch.inference_mode():
            for s in samples:
                arr.append(_score_4(s, permuted=permuted).cpu().numpy())
        return np.asarray(arr, dtype=np.float64)

    val_scores = _collect_scores(val_samples, permuted=False)
    val_targets = np.asarray([[s["empirical_dist"][k] for k in LABELS] for s in val_samples], dtype=np.float64)

    def _val_nll(tau: float) -> float:
        z = val_scores / tau
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return float(-np.mean(np.sum(val_targets * logp, axis=1)))

    opt_tau = minimize_scalar(_val_nll, bounds=(0.1, 15.0), method="bounded")
    best_tau = float(opt_tau.x)
    print(f"    [B1_bt_rm] Val temp scaling tau*={best_tau:.4f} (val NLL: raw={_val_nll(1.0):.4f} -> cal={_val_nll(best_tau):.4f})", flush=True)

    eval_scores = _collect_scores(eval_samples, permuted=False)
    perm_scores = _collect_scores(perm_samples, permuted=True)

    def _scores_to_preds(samples: Sequence[Dict[str, Any]], sc: np.ndarray, tau: float) -> List[Dict[str, Any]]:
        preds = []
        for s, row in zip(samples, sc):
            z = row / tau
            z = z - z.max()
            p = np.exp(z)
            p = p / p.sum()
            dist = {k: float(p[i]) for i, k in enumerate(LABELS)}
            choice = LABELS[int(np.argmax(p))]
            preds.append(
                {
                    "sample_idx": s["sample_idx"],
                    "example_id": s["example_id"],
                    "annotator_id": s["annotator_id"],
                    "language": s["language"],
                    "human_choice": s["human_choice"],
                    "human_feedback": s.get("human_feedback"),
                    "empirical_dist": s["empirical_dist"],
                    "disagreement_bucket": s["disagreement_bucket"],
                    "valid": True,
                    "error": None,
                    "pred_choice": choice,
                    "pred_dist": dist,
                    "reasoning": "",
                    "disagreement": None,
                    "recommend_human_review": None,
                    "reason_categories": None,
                }
            )
        return preds

    raw_preds = _scores_to_preds(eval_samples, eval_scores, 1.0)
    raw_perm = _scores_to_preds(perm_samples, perm_scores, 1.0)
    cal_preds = _scores_to_preds(eval_samples, eval_scores, best_tau)
    cal_perm = _scores_to_preds(perm_samples, perm_scores, best_tau)

    res = {
        "B1_bt_rm_raw": summarize_predictions(raw_preds, raw_perm, perm_samples),
        "B1_bt_rm_tempcal": summarize_predictions(cal_preds, cal_perm, perm_samples),
        "diagnostics": {
            "train_seconds": round(train_s, 1),
            "epoch_bt_losses": step_losses,
            "best_val_temperature": round(best_tau, 4),
            "val_nll_raw": round(_val_nll(1.0), 4),
            "val_nll_tempcal": round(_val_nll(best_tau), 4),
        },
    }
    del model, score_head, opt, sched
    free_gpu()
    return res


# ---------------------------------------------------------------------------
# Baseline 2: Direct Soft-Label Cross-Entropy / KL SFT on {A, B, C, D} Logits
# ---------------------------------------------------------------------------
def train_and_eval_soft_label_sft(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    epochs: int = 3,
    lr: float = 3e-5,
    batch_size: int = 2,
    grad_accum: int = 4,
    lora_r: int = 16,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    print(f"\n>>> Training B2_soft_label_sft (Direct Soft-Label KL/CE over A/B/C/D logits, N={len(train_samples)}, {epochs} ep, lr={lr})...", flush=True)
    t0 = time.time()
    model, tok = _make_lora_model(model_name, lora_r=lora_r, lora_dropout=0.05)
    tok.padding_side = "right"
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    label_ids = [tok.encode(k, add_special_tokens=False)[-1] for k in LABELS]
    assert len(set(label_ids)) == 4, f"Expected 4 distinct label token IDs, got {label_ids}"
    label_id_tensor = torch.tensor(label_ids, dtype=torch.long, device=model.device)
    print(f"    [B2_soft_label_sft] Verified label token IDs: {dict(zip(LABELS, label_ids))}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_batches = math.ceil(len(train_samples) / batch_size)
    total_opt_steps = max(1, (n_batches * epochs) // grad_accum)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_opt_steps // 10), total_opt_steps)

    rng = np.random.default_rng(42)
    model.train()
    opt.zero_grad()
    epoch_losses: List[float] = []
    micro = 0

    for ep in range(epochs):
        order = rng.permutation(len(train_samples))
        ep_l: List[float] = []
        for start in range(0, len(order), batch_size):
            batch_s = [train_samples[int(i)] for i in order[start : start + batch_size]]
            texts = [format_chat_prompt(tok, build_v2_messages(s, "soft_logit"), True) for s in batch_s]
            enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2100).to(model.device)
            out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            last_idx = enc["attention_mask"].sum(dim=1) - 1
            last_logits = out.logits[torch.arange(len(batch_s), device=model.device), last_idx, :]
            logits_4 = last_logits.index_select(-1, label_id_tensor).float()  # [B, 4]
            logp_4 = F.log_softmax(logits_4, dim=-1)
            target_p = torch.tensor(
                [[float(s["empirical_dist"][k]) for k in LABELS] for s in batch_s],
                dtype=torch.float32,
                device=model.device,
            )
            loss = -(target_p * logp_4).sum(dim=-1).mean()
            (loss / grad_accum).backward()
            ep_l.append(float(loss.item()))
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        ml = float(np.mean(ep_l))
        epoch_losses.append(round(ml, 4))
        print(f"    [B2_soft_label_sft] epoch {ep + 1}/{epochs} soft_ce={ml:.4f}", flush=True)

    train_s = time.time() - t0
    model.eval()
    model.gradient_checkpointing_disable()

    def _eval_soft(samples: Sequence[Dict[str, Any]], condition: str) -> List[Dict[str, Any]]:
        preds: List[Dict[str, Any]] = []
        with torch.inference_mode():
            for start in range(0, len(samples), 16):
                batch_s = samples[start : start + 16]
                texts = [format_chat_prompt(tok, build_v2_messages(s, condition), True) for s in batch_s]
                enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2400).to(model.device)
                out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                last_idx = enc["attention_mask"].sum(dim=1) - 1
                last_logits = out.logits[torch.arange(len(batch_s), device=model.device), last_idx, :]
                probs = F.softmax(last_logits.index_select(-1, label_id_tensor).float(), dim=-1).cpu().numpy()
                for s, p in zip(batch_s, probs):
                    dist = {k: float(p[i]) for i, k in enumerate(LABELS)}
                    choice = LABELS[int(np.argmax(p))]
                    preds.append(
                        {
                            "sample_idx": s["sample_idx"],
                            "example_id": s["example_id"],
                            "annotator_id": s["annotator_id"],
                            "language": s["language"],
                            "human_choice": s["human_choice"],
                            "human_feedback": s.get("human_feedback"),
                            "empirical_dist": s["empirical_dist"],
                            "disagreement_bucket": s["disagreement_bucket"],
                            "valid": True,
                            "error": None,
                            "pred_choice": choice,
                            "pred_dist": dist,
                            "reasoning": "",
                            "disagreement": None,
                            "recommend_human_review": None,
                            "reason_categories": None,
                        }
                    )
        return preds

    eval_preds = _eval_soft(eval_samples, "soft_logit")
    perm_preds = _eval_soft(perm_samples, "soft_logit_permuted")
    behav_preds = _eval_soft(eval_samples, "soft_logit_behavioral")

    res = {
        "B2_soft_label_sft": summarize_predictions(eval_preds, perm_preds, perm_samples),
        "B2_soft_label_sft_behav": summarize_predictions(behav_preds),
        "diagnostics": {
            "train_seconds": round(train_s, 1),
            "epoch_soft_ce": epoch_losses,
        },
    }
    del model, opt, sched
    free_gpu()
    return res


# ---------------------------------------------------------------------------
# Helper: Completion-only token log-prob computation (shared by SFT, DPO, GRPO)
# ---------------------------------------------------------------------------
def _completion_sum_and_mean_logp(
    model: Any,
    tokenizer: Any,
    prompt_str: str,
    completion_str: str,
    max_length: int = 2200,
) -> Tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
    c_ids = tokenizer.encode(completion_str, add_special_tokens=False)
    if tokenizer.eos_token_id is not None and (not c_ids or c_ids[-1] != tokenizer.eos_token_id):
        c_ids = c_ids + [tokenizer.eos_token_id]
    if len(p_ids) + len(c_ids) > max_length:
        p_ids = p_ids[-(max_length - len(c_ids)) :]
    ids = torch.tensor([p_ids + c_ids], dtype=torch.long, device=model.device)
    p_len = len(p_ids)
    out = model(input_ids=ids, use_cache=False)
    comp_logits = out.logits[:, p_len - 1 : -1, :].float()  # [1, C, V]
    targets = ids[:, p_len:]  # [1, C]
    tok_logp = -F.cross_entropy(comp_logits.transpose(1, 2), targets, reduction="none")  # [1, C]
    return tok_logp.sum(), tok_logp.mean()


# ---------------------------------------------------------------------------
# Baseline 3: Pairwise DPO on Generative JSON Judge Outputs
# ---------------------------------------------------------------------------
def train_and_eval_dpo_judge(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    epochs: int = 2,
    lr: float = 2e-5,
    beta: float = 0.1,
    grad_accum: int = 8,
    lora_r: int = 16,
    eval_batch_size: int = 24,
) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    print(f"\n>>> Training B3_dpo_judge (Pairwise DPO, N={len(train_samples)}, {epochs} ep, lr={lr}, beta={beta})...", flush=True)
    t0 = time.time()
    model, tok = _make_lora_model(model_name, lora_r=lora_r, lora_dropout=0.0)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # Pre-build prompts & length-matched chosen/rejected completions
    items = []
    for s in train_samples:
        p_str = format_chat_prompt(tok, build_v2_messages(s, "pluralistic_dist"), True)
        ch, rj = make_dpo_pair_json(s)
        items.append((p_str, ch, rj))

    # Pre-compute reference logprobs once via disabled LoRA adapter (zero extra VRAM!)
    ref_lp: List[Tuple[float, float]] = []
    model.eval()
    with torch.no_grad():
        with model.disable_adapter():
            for p_str, ch, rj in items:
                rc, _ = _completion_sum_and_mean_logp(model, tok, p_str, ch)
                rr, _ = _completion_sum_and_mean_logp(model, tok, p_str, rj)
                ref_lp.append((float(rc.item()), float(rr.item())))

    trainable = [p for p in model.parameters() if p.requires_grad]
    total_opt_steps = max(1, (len(items) * epochs) // grad_accum)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_opt_steps // 10), total_opt_steps)

    rng = np.random.default_rng(42)
    model.train()
    opt.zero_grad()
    epoch_losses: List[float] = []
    epoch_margins: List[float] = []
    micro = 0

    for ep in range(epochs):
        order = rng.permutation(len(items))
        ep_l, ep_m = [], []
        for idx in order:
            p_str, ch, rj = items[int(idx)]
            ref_c, ref_r = ref_lp[int(idx)]
            pi_c, _ = _completion_sum_and_mean_logp(model, tok, p_str, ch)
            pi_r, _ = _completion_sum_and_mean_logp(model, tok, p_str, rj)
            margin = beta * ((pi_c - ref_c) - (pi_r - ref_r))
            loss = -F.logsigmoid(margin)
            (loss / grad_accum).backward()
            ep_l.append(float(loss.item()))
            ep_m.append(float(margin.item()))
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        epoch_losses.append(round(float(np.mean(ep_l)), 4))
        epoch_margins.append(round(float(np.mean(ep_m)), 4))
        print(f"    [B3_dpo_judge] epoch {ep + 1}/{epochs} dpo_loss={epoch_losses[-1]:.4f} margin={epoch_margins[-1]:.4f}", flush=True)

    train_s = time.time() - t0
    eval_preds = eval_generative_batched(model, tok, eval_samples, "pluralistic_dist", batch_size=eval_batch_size)
    perm_preds = eval_generative_batched(model, tok, perm_samples, "permuted_dist", batch_size=eval_batch_size)

    res = {
        "B3_dpo_judge": summarize_predictions(eval_preds, perm_preds, perm_samples),
        "diagnostics": {
            "train_seconds": round(train_s, 1),
            "epoch_dpo_losses": epoch_losses,
            "epoch_margins": epoch_margins,
        },
    }
    del model, opt, sched
    free_gpu()
    return res


# ---------------------------------------------------------------------------
# Baseline 4: Completion-Only Generative JSON SFT (M1_sft_dist_fair)
# ---------------------------------------------------------------------------
def train_and_eval_json_sft(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    epochs: int = 2,
    lr: float = 2e-5,
    grad_accum: int = 8,
    lora_r: int = 16,
    eval_batch_size: int = 24,
) -> Dict[str, Any]:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    print(f"\n>>> Training M1_sft_dist_fair (Completion-Only JSON SFT, N={len(train_samples)}, {epochs} ep, lr={lr})...", flush=True)
    t0 = time.time()
    model, tok = _make_lora_model(model_name, lora_r=lora_r, lora_dropout=0.05)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    items = [
        (format_chat_prompt(tok, build_v2_messages(s, "pluralistic_dist"), True), make_sft_target_json(s, use_emp=True))
        for s in train_samples
    ]
    trainable = [p for p in model.parameters() if p.requires_grad]
    total_opt_steps = max(1, (len(items) * epochs) // grad_accum)
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(1, total_opt_steps // 10), total_opt_steps)

    rng = np.random.default_rng(42)
    model.train()
    opt.zero_grad()
    epoch_losses: List[float] = []
    micro = 0

    for ep in range(epochs):
        order = rng.permutation(len(items))
        ep_l = []
        for idx in order:
            p_str, comp_str = items[int(idx)]
            _, mean_lp = _completion_sum_and_mean_logp(model, tok, p_str, comp_str)
            loss = -mean_lp
            (loss / grad_accum).backward()
            ep_l.append(float(loss.item()))
            micro += 1
            if micro % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        if micro % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        epoch_losses.append(round(float(np.mean(ep_l)), 4))
        print(f"    [M1_sft_dist_fair] epoch {ep + 1}/{epochs} ce_loss={epoch_losses[-1]:.4f}", flush=True)

    train_s = time.time() - t0
    eval_preds = eval_generative_batched(model, tok, eval_samples, "pluralistic_dist", batch_size=eval_batch_size)
    perm_preds = eval_generative_batched(model, tok, perm_samples, "permuted_dist", batch_size=eval_batch_size)

    res = {
        "M1_sft_dist_fair": summarize_predictions(eval_preds, perm_preds, perm_samples),
        "diagnostics": {"train_seconds": round(train_s, 1), "epoch_ce_losses": epoch_losses},
    }
    del model, opt, sched
    free_gpu()
    return res


# ---------------------------------------------------------------------------
# Fast On-Policy Pure-PyTorch + PEFT GRPO Trainer (M2, M3, M5, M6)
# ---------------------------------------------------------------------------
def train_and_eval_grpo_fast(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    mode: str,
    run_name: str,
    max_steps: int = 50,
    prompts_per_step: int = 4,
    num_generations: int = 4,
    lr: float = 2e-5,
    beta: float = 0.02,
    temperature: float = 0.9,
    max_completion_tokens: int = 240,
    micro_batch_size: int = 2,
    lora_r: int = 16,
    eval_batch_size: int = 24,
    eval_conditions: Sequence[str] = ("pluralistic_dist",),
    run_perm_eval: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fast KV-cached batched on-policy GRPO with adapter-disabled KL reference."""
    import torch
    import torch.nn.functional as F
    from transformers import get_cosine_schedule_with_warmup

    print(
        f"\n>>> Training {run_name} [GRPO mode={mode}, steps={max_steps}, "
        f"prompts/step={prompts_per_step}, G={num_generations}, lr={lr}, beta={beta}]...",
        flush=True,
    )
    t0 = time.time()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    model, tok = _make_lora_model(model_name, lora_r=lora_r, lora_dropout=0.0)
    tok.padding_side = "left"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 48.0
    if vram_gb < 36.0 and micro_batch_size > 1:
        micro_batch_size = 1
        print(f"    [{run_name}] 24GB-class GPU ({vram_gb:.1f}GB): using micro_batch_size=1 for zero-OOM safety", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)
    sched = get_cosine_schedule_with_warmup(opt, max(2, max_steps // 10), max_steps)

    # Pre-index training units
    if mode == "dist_pos":
        assert prompts_per_step % 2 == 0
        n_units_per_step = prompts_per_step // 2  # each unit expands to [orig, perm]
        n_units = len(train_samples)
    elif mode == "personalize":
        assert prompts_per_step % 2 == 0 and len(train_samples) % 2 == 0
        n_units_per_step = prompts_per_step // 2  # each unit is a contrastive pair [ann1, ann2]
        n_units = len(train_samples) // 2
    else:
        n_units_per_step = prompts_per_step
        n_units = len(train_samples)

    unit_queue: List[int] = []

    def _next_units(k: int) -> List[int]:
        nonlocal unit_queue
        out = []
        while len(out) < k:
            if not unit_queue:
                unit_queue = list(rng.permutation(n_units))
            out.append(int(unit_queue.pop()))
        return out

    eos_set: set[int] = set()
    if tok.eos_token_id is not None:
        eos_set.add(int(tok.eos_token_id))
    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(gen_eos, int):
        eos_set.add(gen_eos)
    elif isinstance(gen_eos, (list, tuple)):
        eos_set.update(int(x) for x in gen_eos)
    eos_id_for_gen: Any = list(eos_set) if len(eos_set) > 1 else (next(iter(eos_set)) if eos_set else None)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (next(iter(eos_set)) if eos_set else 0)
    max_prompt_len = 2300 if mode == "personalize" else 1900

    step_logs: List[Dict[str, float]] = []

    for step in range(1, max_steps + 1):
        units = _next_units(n_units_per_step)
        prompt_strs: List[str] = []
        prompt_metas: List[Dict[str, Any]] = []

        if mode == "dist_pos":
            for u in units:
                s = train_samples[u]
                prompt_strs.append(format_chat_prompt(tok, build_v2_messages(s, "pluralistic_dist"), True))
                prompt_metas.append(
                    {
                        "human_choice": s["human_choice"],
                        "target_dist": s["empirical_dist"],
                        "perm_new_to_orig": s["perm_new_to_orig"],
                        "is_perm": False,
                    }
                )
                prompt_strs.append(format_chat_prompt(tok, build_v2_messages(s, "permuted_dist"), True))
                prompt_metas.append(
                    {
                        "human_choice": s["human_choice"],
                        "target_dist": permute_target_dist(s["empirical_dist"], s["perm_new_to_orig"]),
                        "perm_new_to_orig": s["perm_new_to_orig"],
                        "is_perm": True,
                    }
                )
        elif mode == "personalize":
            for u in units:
                for s in (train_samples[2 * u], train_samples[2 * u + 1]):
                    prompt_strs.append(format_chat_prompt(tok, build_v2_messages(s, "behavioral_cond"), True))
                    prompt_metas.append(
                        {
                            "human_choice": s["human_choice"],
                            "target_dist": one_hot_dist(s["human_choice"]),
                        }
                    )
        else:
            for u in units:
                s = train_samples[u]
                prompt_strs.append(format_chat_prompt(tok, build_v2_messages(s, "pluralistic_dist"), True))
                prompt_metas.append(
                    {
                        "human_choice": s["human_choice"],
                        "target_dist": s["empirical_dist"],
                    }
                )

        # 1. Fast KV-cached batched generation (B = prompts_per_step * G)
        expanded_prompts = [p for p in prompt_strs for _ in range(num_generations)]
        model.eval()
        if hasattr(model, "gradient_checkpointing_disable"):
            model.gradient_checkpointing_disable()
        model.config.use_cache = True
        tok.padding_side = "left"

        enc = tok(
            expanded_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        ).to(model.device)
        prompt_len = enc["input_ids"].shape[1]

        with torch.no_grad():
            full_ids = model.generate(
                **enc,
                max_new_tokens=max_completion_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=eos_id_for_gen,
            )

        comp_ids = full_ids[:, prompt_len:]  # [B, C]
        B, C = comp_ids.shape
        if C == 0:
            continue

        # Build completion mask: 1 up to and including first EOS token, 0 thereafter
        is_eos = torch.zeros_like(comp_ids, dtype=torch.bool)
        for eid in eos_set:
            is_eos |= comp_ids == eid
        eos_cumsum = is_eos.cumsum(dim=1)
        comp_mask = ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)).float()  # [B, C]
        if pad_id not in eos_set:
            comp_mask = comp_mask * (comp_ids != pad_id).float()

        full_attn_mask = torch.cat([enc["attention_mask"], (comp_mask > 0).long()], dim=1)
        completions_txt = [tok.decode(comp_ids[i], skip_special_tokens=True) for i in range(B)]

        # 2. Compute rewards and group-relative advantages
        rewards, advantages, r_stats = compute_grpo_batch_rewards_and_advantages(
            completions_txt, prompt_metas, mode=mode, num_generations=num_generations
        )
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=model.device)  # [B]

        # 3. Reference log-probs under base policy via disabled adapter (zero extra VRAM!)
        model.config.use_cache = False
        ref_logp_chunks = []
        with torch.no_grad():
            with model.disable_adapter():
                ref_bs = max(2, micro_batch_size * 2)
                for mb_s in range(0, B, ref_bs):
                    mb_e = min(B, mb_s + ref_bs)
                    out_ref = model(
                        input_ids=full_ids[mb_s:mb_e],
                        attention_mask=full_attn_mask[mb_s:mb_e],
                        use_cache=False,
                    )
                    logits_ref = out_ref.logits[:, prompt_len - 1 : -1, :].float()
                    lp_ref = -F.cross_entropy(
                        logits_ref.transpose(1, 2), comp_ids[mb_s:mb_e], reduction="none"
                    )
                    ref_logp_chunks.append(lp_ref)
        ref_logp = torch.cat(ref_logp_chunks, dim=0)  # [B, C]

        # 4. On-policy GRPO backward with gradient checkpointing & microbatching
        model.train()
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
        opt.zero_grad()

        total_tokens = comp_mask.sum().clamp_min(1.0)
        kl_sum = 0.0
        loss_sum = 0.0

        for mb_s in range(0, B, micro_batch_size):
            mb_e = min(B, mb_s + micro_batch_size)
            out_pi = model(
                input_ids=full_ids[mb_s:mb_e],
                attention_mask=full_attn_mask[mb_s:mb_e],
                use_cache=False,
            )
            logits_pi = out_pi.logits[:, prompt_len - 1 : -1, :].float()
            new_logp = -F.cross_entropy(
                logits_pi.transpose(1, 2), comp_ids[mb_s:mb_e], reduction="none"
            )
            mb_ref = ref_logp[mb_s:mb_e]
            mb_adv = adv_tensor[mb_s:mb_e].unsqueeze(1)
            mb_mask = comp_mask[mb_s:mb_e]

            # On-policy GRPO ratio (num_iterations=1: value=1, grad=d new_logp / d theta)
            ratio = torch.exp(new_logp - new_logp.detach())
            # Schulman unbiased KL estimator
            diff_kl = torch.clamp(mb_ref - new_logp, -10.0, 10.0)
            kl = torch.exp(diff_kl) - diff_kl - 1.0

            per_tok_loss = -(ratio * mb_adv - beta * kl) * mb_mask
            mb_loss = per_tok_loss.sum() / total_tokens
            mb_loss.backward()

            kl_sum += float((kl.detach() * mb_mask).sum().item())
            loss_sum += float(mb_loss.detach().item())

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        sched.step()

        rec = {
            "step": step,
            **r_stats,
            "grad_norm": round(grad_norm, 5),
            "mean_kl": round(kl_sum / float(total_tokens.item()), 5),
            "loss": round(loss_sum, 5),
        }
        step_logs.append(rec)
        if step == 1 or step % 5 == 0 or step == max_steps:
            print(
                f"    [{run_name} step {step:2d}/{max_steps}] "
                f"R={rec['mean_reward']:.3f} Rdist={rec['mean_r_dist']:.3f} Rpos={rec['mean_r_pos']:.3f} "
                f"act={rec['active_group_rate']:.2f} std={rec['mean_group_std']:.3f} "
                f"val={rec['valid_rate']:.2f} gn={rec['grad_norm']:.4f} kl={rec['mean_kl']:.4f}",
                flush=True,
            )

    train_s = time.time() - t0
    print(f"    Finished {run_name} training in {train_s:.1f}s", flush=True)

    # Evaluate across requested conditions
    eval_results: Dict[str, Any] = {}
    for cond in eval_conditions:
        preds = eval_generative_batched(model, tok, eval_samples, condition=cond, batch_size=eval_batch_size)
        if run_perm_eval and cond == "pluralistic_dist":
            perm_preds = eval_generative_batched(model, tok, perm_samples, condition="permuted_dist", batch_size=eval_batch_size)
            eval_results[cond] = summarize_predictions(preds, perm_preds, perm_samples)
        else:
            eval_results[cond] = summarize_predictions(preds)

    diag = {
        "mode": mode,
        "train_seconds": round(train_s, 1),
        "max_steps": max_steps,
        "total_rollouts": max_steps * prompts_per_step * num_generations,
        "mean_active_group_rate": round(float(np.mean([x["active_group_rate"] for x in step_logs])), 4),
        "mean_group_std": round(float(np.mean([x["mean_group_std"] for x in step_logs])), 4),
        "mean_grad_norm": round(float(np.mean([x["grad_norm"] for x in step_logs])), 5),
        "median_grad_norm": round(float(np.median([x["grad_norm"] for x in step_logs])), 5),
        "initial_reward": step_logs[0]["mean_reward"] if step_logs else None,
        "final_reward": step_logs[-1]["mean_reward"] if step_logs else None,
        "mean_valid_rate_first5": round(float(np.mean([x["valid_rate"] for x in step_logs[:5]])), 4),
        "mean_valid_rate_last5": round(float(np.mean([x["valid_rate"] for x in step_logs[-5:]])), 4),
        "step_logs": step_logs,
    }

    del model, opt, sched
    free_gpu()
    return {"eval": eval_results, "diagnostics": diag}
