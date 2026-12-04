#!/usr/bin/env python3
"""Step 9: End-to-end budget-optimized GPU post-training & evaluation pipeline for PluralJudge-RL.

Runs controlled ablations on an identical open-weight backbone (default: Qwen/Qwen3-4B-Instruct-2507):
  1. M0_base_majority   : Zero-shot base model (deterministic majority binary prompt)
  2. M0_base_plural     : Zero-shot base model (anchor-free v2 pluralistic distributional prompt)
  3. M1_sft_dist        : Distributional SFT baseline (cross-entropy on empirical human dist targets)
  4. M2_grpo_binary     : Binary-reward GRPO (R_ind in {0, 1}, -1 on invalid JSON)
  5. M3_grpo_dist       : Distributional-reward GRPO (scaled negative Brier vs empirical p_h)
  6. M4_sft_grpo_dist   : Distributional GRPO warm-started from merged M1_sft_dist adapter

Storage hygiene:
  - Evaluates each trained adapter immediately on `eval_fast_200.json` (N=200, 40/lang,
    position-debiased subset of Scale-500) + N=100 position-swap consistency audit (20/lang)
  - Saves compact JSON metrics + predictions + GRPO reward/variance curves
  - Immediately deletes checkpoint directories (when --cleanup-checkpoints is set) so disk usage
    never grows across runs!
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.metrics import brier_score, clustered_bootstrap_ci, evaluate_predictions
from pluraljudge.prompts import LANG_NAMES, TAXONOMY_STR, _format_candidates
from pluraljudge.rewards import (
    LABELS,
    one_hot_dist,
    parse_judge_output,
    reward_distributional_brier,
    reward_individual,
    reward_position_consistency,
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
    sys_msg = SYS_MAJORITY_V2 if condition == "majority_binary" else SYS_PLURAL_V2
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": base}]


def make_sft_target_json(sample: Dict[str, Any]) -> str:
    emp = sample["empirical_dist"]
    winner = max(LABELS, key=lambda k: emp[k])
    bucket = sample.get("disagreement_bucket") or "moderate"
    fb = sample.get("human_feedback")
    if isinstance(fb, str) and fb.strip():
        reasoning = fb.strip().replace("\n", " ")[:220]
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
    # Ensure exact sum to 1.000
    diff = round(1.0 - sum(obj["preference_distribution"].values()), 3)
    obj["preference_distribution"][winner] = round(obj["preference_distribution"][winner] + diff, 3)
    return json.dumps(obj, ensure_ascii=False)


def filter_kwargs(cls: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Filter kwargs dynamically to match installed transformers/trl version."""
    sig = inspect.signature(cls.__init__)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    allowed = set(sig.parameters.keys())
    return {k: v for k, v in kwargs.items() if k in allowed}


def free_gpu() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def eval_model_batched(
    model: Any,
    tokenizer: Any,
    samples: Sequence[Dict[str, Any]],
    condition: str = "pluralistic_dist",
    batch_size: int = 16,
    max_new_tokens: int = 300,
) -> List[Dict[str, Any]]:
    import torch

    model.eval()
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts_text = []
    for s in samples:
        msgs = build_v2_messages(s, condition)
        chat_kw = {"tokenize": False, "add_generation_prompt": True}
        if "enable_thinking" in inspect.signature(tokenizer.apply_chat_template).parameters:
            chat_kw["enable_thinking"] = False
        try:
            txt = tokenizer.apply_chat_template(msgs, **chat_kw)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_text.append(txt)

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
                max_length=2048,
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
                out_ids = gen[idx_in_b, in_len:]
                raw = tokenizer.decode(out_ids, skip_special_tokens=True)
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
    valid_cnt = sum(1 for x in preds if x["valid"])
    print(f"    Eval [{condition:17s} | N={len(samples)}] valid={valid_cnt}/{len(samples)} in {dt:.1f}s", flush=True)
    return preds


def evaluate_and_summarize(
    model: Any,
    tokenizer: Any,
    eval_samples: Sequence[Dict[str, Any]],
    perm_samples: Sequence[Dict[str, Any]],
    condition: str = "pluralistic_dist",
    batch_size: int = 16,
    run_perm: bool = True,
) -> Dict[str, Any]:
    preds = eval_model_batched(model, tokenizer, eval_samples, condition=condition, batch_size=batch_size)
    metrics = evaluate_predictions(preds)
    ci_acc = clustered_bootstrap_ci(
        preds,
        lambda rs: float(np.mean([1.0 if (r["valid"] and r["pred_choice"] == r["human_choice"]) else 0.0 for r in rs])),
        cluster_key="annotator_id",
        n_bootstrap=1000,
    )
    ci_be = clustered_bootstrap_ci(
        preds,
        lambda rs: float(np.mean([
            brier_score((r["pred_dist"] or one_hot_dist(r["pred_choice"])) if r["valid"] else {k: 0.25 for k in LABELS}, r["empirical_dist"])
            for r in rs
        ])),
        cluster_key="annotator_id",
        n_bootstrap=1000,
    )
    res: Dict[str, Any] = {
        "metrics": metrics,
        "top1_accuracy_95ci": {k: round(v, 4) for k, v in ci_acc.items()},
        "brier_empirical_95ci": {k: round(v, 4) for k, v in ci_be.items()},
    }
    if run_perm and condition == "pluralistic_dist":
        perm_preds = eval_model_batched(model, tokenizer, perm_samples, condition="permuted_dist", batch_size=batch_size)
        perm_ids = {s["sample_idx"] for s in perm_samples}
        orig_sub = [p for p in preds if p["sample_idx"] in perm_ids]
        rpos, flips = [], []
        for s, po, pp in zip(perm_samples, orig_sub, perm_preds):
            if po["valid"] and pp["valid"] and po["pred_dist"] and pp["pred_dist"]:
                rpos.append(reward_position_consistency(po["pred_dist"], pp["pred_dist"], s["perm_new_to_orig"]))
                flips.append(0.0 if s["perm_new_to_orig"].get(pp["pred_choice"]) == po["pred_choice"] else 1.0)
        res["position_consistency"] = {
            "n_valid_pairs": len(rpos),
            "mean_r_pos": round(float(np.mean(rpos)), 4) if rpos else None,
            "winner_flip_rate": round(float(np.mean(flips)), 4) if flips else None,
        }
    return res


def run_sft_dist(
    model_name: str,
    train_samples: Sequence[Dict[str, Any]],
    out_dir: Path,
    epochs: int = 2,
    lr: float = 2e-5,
    lora_r: int = 16,
) -> Path:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    print(f"\n>>> Training M1_sft_dist ({len(train_samples)} samples, {epochs} epochs, lr={lr}, completion-only loss)...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Use prompt/completion columns so TRL computes cross-entropy loss ONLY on assistant JSON completion tokens
    rows = []
    for s in train_samples:
        msgs = build_v2_messages(s, "pluralistic_dist")
        try:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        completion_str = make_sft_target_json(s) + (tokenizer.eos_token or "")
        rows.append({"prompt": prompt_str, "completion": completion_str})
    ds = Dataset.from_list(rows)

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    use_gc = vram_gb < 42.0
    if use_gc:
        model.config.use_cache = False
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    sft_params = inspect.signature(SFTConfig.__init__).parameters
    sft_raw: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": 2,
        "gradient_accumulation_steps": 4,
        "gradient_checkpointing": use_gc,
        "gradient_checkpointing_kwargs": {"use_reentrant": False} if use_gc else None,
        "completion_only_loss": True,
        "bf16": True,
        "logging_steps": 10,
        "save_strategy": "no",
        "report_to": "none",
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "cosine",
    }
    if not use_gc:
        sft_raw.pop("gradient_checkpointing_kwargs", None)
    if "max_length" in sft_params:
        sft_raw["max_length"] = 1800
    elif "max_seq_length" in sft_params:
        sft_raw["max_seq_length"] = 1800
    sft_args = SFTConfig(**filter_kwargs(SFTConfig, sft_raw))

    tr_params = inspect.signature(SFTTrainer.__init__).parameters
    trainer_raw: Dict[str, Any] = {
        "model": model,
        "args": sft_args,
        "train_dataset": ds,
        "peft_config": lora_cfg,
    }
    if "processing_class" in tr_params:
        trainer_raw["processing_class"] = tokenizer
    elif "tokenizer" in tr_params:
        trainer_raw["tokenizer"] = tokenizer
    trainer = SFTTrainer(**filter_kwargs(SFTTrainer, trainer_raw))
    trainer.train()
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"    Finished M1_sft_dist in {time.time() - t0:.1f}s -> {out_dir}", flush=True)
    del trainer, model
    free_gpu()
    return out_dir


def run_grpo(
    base_model_or_merged: str,
    train_samples: Sequence[Dict[str, Any]],
    out_dir: Path,
    mode: str = "distributional",
    num_generations: int = 4,
    max_steps: int = 30,
    lr: float = 1e-5,
    lora_r: int = 16,
    temperature: float = 0.9,
) -> Dict[str, Any]:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    print(
        f"\n>>> Training GRPO [{mode}] from {base_model_or_merged} "
        f"(steps={max_steps}, G={num_generations}, lr={lr})...",
        flush=True,
    )
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(base_model_or_merged, trust_remote_code=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    records = []
    for s in train_samples:
        msgs = build_v2_messages(s, "pluralistic_dist")
        try:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        records.append(
            {
                "prompt": prompt_str,
                "human_choice": s["human_choice"],
                "emp_a": float(s["empirical_dist"]["A"]),
                "emp_b": float(s["empirical_dist"]["B"]),
                "emp_c": float(s["empirical_dist"]["C"]),
                "emp_d": float(s["empirical_dist"]["D"]),
            }
        )
    ds = Dataset.from_list(records)

    step_logs: List[Dict[str, float]] = []

    def reward_fn(
        completions: Sequence[Any],
        human_choice: Sequence[str],
        emp_a: Sequence[float],
        emp_b: Sequence[float],
        emp_c: Sequence[float],
        emp_d: Sequence[float],
        **kwargs: Any,
    ) -> List[float]:
        rewards: List[float] = []
        valid_c = 0
        for comp, hc, a, b, c, d in zip(completions, human_choice, emp_a, emp_b, emp_c, emp_d):
            text = comp if isinstance(comp, str) else comp[0]["content"]
            parsed = parse_judge_output(text, require_distribution=True)
            if not parsed.valid or parsed.distribution is None:
                rewards.append(-1.0)
                continue
            valid_c += 1
            emp = {"A": float(a), "B": float(b), "C": float(c), "D": float(d)}
            r_ind = reward_individual(parsed.preferred_response or "", hc)
            r_dist = reward_distributional_brier(parsed.distribution, emp)
            if mode == "binary":
                rewards.append(r_ind)
            elif mode == "distributional":
                rewards.append(r_dist)
            elif mode == "composite":
                rewards.append(0.30 * r_ind + 0.70 * r_dist)
            else:
                raise ValueError(mode)

        n_groups = max(1, len(rewards) // num_generations)
        active = 0
        stds = []
        for g in range(n_groups):
            grp = rewards[g * num_generations : (g + 1) * num_generations]
            sd = float(np.std(grp))
            stds.append(sd)
            if sd > 1e-6:
                active += 1
        rec = {
            "mean_reward": round(float(np.mean(rewards)), 4),
            "mean_group_std": round(float(np.mean(stds)), 4),
            "active_group_rate": round(active / n_groups, 4),
            "valid_rate": round(valid_c / max(1, len(rewards)), 4),
        }
        step_logs.append(rec)
        if len(step_logs) % 4 == 0:
            print(f"    [GRPO {mode} call {len(step_logs):3d}] {rec}", flush=True)
        return rewards

    model = AutoModelForCausalLM.from_pretrained(
        base_model_or_merged,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    use_gc = vram_gb < 38.0
    if use_gc:
        model.enable_input_require_grads()
    else:
        # Keep KV cache enabled during GRPO generation (10-15x faster rollouts!)
        model.config.use_cache = True

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    grpo_raw: Dict[str, Any] = {
        "output_dir": str(out_dir),
        "learning_rate": lr,
        "max_steps": max_steps,
        "num_generations": num_generations,
        "max_prompt_length": 1280,
        "max_completion_length": 240,
        "per_device_train_batch_size": 1,
        "generation_batch_size": num_generations,
        "gradient_accumulation_steps": num_generations * 2,
        "gradient_checkpointing": use_gc,
        "beta": 0.04,
        "temperature": temperature,
        "bf16": True,
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
        "warmup_ratio": 0.1,
        "lr_scheduler_type": "cosine",
    }
    if use_gc:
        grpo_raw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    grpo_args = GRPOConfig(**filter_kwargs(GRPOConfig, grpo_raw))

    g_params = inspect.signature(GRPOTrainer.__init__).parameters
    g_trainer_raw: Dict[str, Any] = {
        "model": model,
        "reward_funcs": [reward_fn],
        "args": grpo_args,
        "train_dataset": ds,
        "peft_config": lora_cfg,
    }
    if "processing_class" in g_params:
        g_trainer_raw["processing_class"] = tokenizer
    elif "tokenizer" in g_params:
        g_trainer_raw["tokenizer"] = tokenizer
    trainer = GRPOTrainer(**filter_kwargs(GRPOTrainer, g_trainer_raw))
    trainer.train()
    out_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    dt = time.time() - t0
    print(f"    Finished GRPO [{mode}] in {dt:.1f}s -> {out_dir}", flush=True)
    del trainer, model
    free_gpu()
    return {
        "train_seconds": round(dt, 1),
        "n_reward_calls": len(step_logs),
        "mean_active_group_rate": round(float(np.mean([x["active_group_rate"] for x in step_logs])), 4) if step_logs else None,
        "mean_group_std": round(float(np.mean([x["mean_group_std"] for x in step_logs])), 4) if step_logs else None,
        "initial_reward": step_logs[0]["mean_reward"] if step_logs else None,
        "final_reward": step_logs[-1]["mean_reward"] if step_logs else None,
        "step_logs": step_logs,
    }


def load_adapter_for_eval(base_model: str, adapter_dir: Optional[Path]):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if adapter_dir is not None:
        mdl = PeftModel.from_pretrained(mdl, str(adapter_dir))
        mdl = mdl.merge_and_unload()
    mdl.config.use_cache = True
    return mdl, tok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--train-file", type=str, default="data/gpu_splits/train_dist_400.json")
    parser.add_argument("--eval-file", type=str, default="data/gpu_splits/eval_fast_200.json")
    parser.add_argument("--train-limit", type=int, default=200)
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--grpo-steps", type=int, default=25)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=0, help="0 = auto based on VRAM")
    parser.add_argument("--reuse-m0", type=str, default="", help="Optional JSON path to reuse deterministic M0 base results")
    parser.add_argument("--cleanup-checkpoints", action="store_true", default=True)
    parser.add_argument("--out", type=str, default="results/gpu_ablation_summary.json")
    args = parser.parse_args()

    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    if args.eval_batch_size <= 0:
        args.eval_batch_size = 20 if vram_gb >= 38.0 else 8
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | eval_batch_size={args.eval_batch_size}", flush=True)

    t_global = time.time()
    all_train = json.load(open(ROOT / args.train_file, encoding="utf-8"))["samples"]
    all_eval = json.load(open(ROOT / args.eval_file, encoding="utf-8"))["samples"]

    # Balanced selection across 5 languages for train & eval limits
    if args.train_limit < len(all_train):
        per_l = max(1, args.train_limit // 5)
        by_l: Dict[str, List[Dict[str, Any]]] = {}
        for s in all_train:
            by_l.setdefault(s["language"], []).append(s)
        train_samples = [x for l in sorted(by_l) for x in by_l[l][:per_l]]
    else:
        train_samples = all_train

    if args.eval_limit < len(all_eval):
        per_l = max(1, args.eval_limit // 5)
        by_l_e: Dict[str, List[Dict[str, Any]]] = {}
        for s in all_eval:
            by_l_e.setdefault(s["language"], []).append(s)
        eval_samples = [x for l in sorted(by_l_e) for x in by_l_e[l][:per_l]]
    else:
        eval_samples = all_eval

    # Balanced 50% subset (e.g., 50 items = 10/lang) for position-swap audit
    by_l_p: Dict[str, List[Dict[str, Any]]] = {}
    for s in eval_samples:
        by_l_p.setdefault(s["language"], []).append(s)
    perm_per_l = max(1, (len(eval_samples) // 5) // 2)
    perm_samples = [x for l in sorted(by_l_p) for x in by_l_p[l][:perm_per_l]]

    ckpt_root = ROOT / "outputs" / "gpu_ckpts"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {
        "model": args.model,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "n_train": len(train_samples),
        "n_eval": len(eval_samples),
        "n_perm_eval": len(perm_samples),
        "grpo_steps": args.grpo_steps,
        "sft_epochs": args.sft_epochs,
        "num_generations": args.num_generations,
        "methods": {},
        "training_diagnostics": {},
    }

    def _save() -> None:
        summary["elapsed_seconds"] = round(time.time() - t_global, 1)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

    # 1. Reuse cached M0 + M1_sft_dist metrics if provided (saving ~12 min GPU time)
    reuse_path = (ROOT / args.reuse_m0) if args.reuse_m0 else None
    has_cached_m1 = False
    if reuse_path and reuse_path.exists():
        print(f"\n=== 1/5: Reusing cached M0 + M1 results from {reuse_path} ===", flush=True)
        prev = json.load(open(reuse_path, encoding="utf-8"))
        for k in ("M0_base_majority", "M0_base_plural", "M1_sft_dist"):
            if k in prev.get("methods", {}):
                summary["methods"][k] = prev["methods"][k]
        has_cached_m1 = "M1_sft_dist" in summary["methods"]
        _save()
    else:
        print(f"\n=== 1/5: Evaluating Base {args.model} ===", flush=True)
        mdl, tok = load_adapter_for_eval(args.model, None)
        summary["methods"]["M0_base_majority"] = evaluate_and_summarize(
            mdl, tok, eval_samples, perm_samples, condition="majority_binary", batch_size=args.eval_batch_size, run_perm=False
        )
        summary["methods"]["M0_base_plural"] = evaluate_and_summarize(
            mdl, tok, eval_samples, perm_samples, condition="pluralistic_dist", batch_size=args.eval_batch_size, run_perm=True
        )
        del mdl, tok
        free_gpu()
        _save()

    # 2. Binary-Reward GRPO (M2_grpo_binary) from base
    print("\n=== 2/5: Binary-Reward GRPO (M2_grpo_binary) ===", flush=True)
    bin_dir = ckpt_root / "M2_grpo_binary"
    summary["training_diagnostics"]["M2_grpo_binary"] = run_grpo(
        args.model, train_samples, bin_dir, mode="binary",
        num_generations=args.num_generations, max_steps=args.grpo_steps,
    )
    mdl, tok = load_adapter_for_eval(args.model, bin_dir)
    summary["methods"]["M2_grpo_binary"] = evaluate_and_summarize(
        mdl, tok, eval_samples, perm_samples, condition="pluralistic_dist", batch_size=args.eval_batch_size, run_perm=True
    )
    del mdl, tok
    free_gpu()
    if args.cleanup_checkpoints:
        shutil.rmtree(bin_dir, ignore_errors=True)
    _save()

    # 3. Distributional-Reward GRPO (M3_grpo_dist) from base
    print("\n=== 3/5: Distributional-Reward GRPO (M3_grpo_dist) ===", flush=True)
    dist_dir = ckpt_root / "M3_grpo_dist"
    summary["training_diagnostics"]["M3_grpo_dist"] = run_grpo(
        args.model, train_samples, dist_dir, mode="distributional",
        num_generations=args.num_generations, max_steps=args.grpo_steps,
    )
    mdl, tok = load_adapter_for_eval(args.model, dist_dir)
    summary["methods"]["M3_grpo_dist"] = evaluate_and_summarize(
        mdl, tok, eval_samples, perm_samples, condition="pluralistic_dist", batch_size=args.eval_batch_size, run_perm=True
    )
    del mdl, tok
    free_gpu()
    if args.cleanup_checkpoints:
        shutil.rmtree(dist_dir, ignore_errors=True)
    _save()

    # 4. Distributional SFT (M1_sft_dist) weights -> warm-start for M4_sft_grpo_dist
    print("\n=== 4/5: Training M1_sft_dist weights for M4 warm-start ===", flush=True)
    sft_dir = ckpt_root / "M1_sft_dist"
    run_sft_dist(args.model, train_samples, sft_dir, epochs=args.sft_epochs)
    mdl, tok = load_adapter_for_eval(args.model, sft_dir)
    if not has_cached_m1:
        summary["methods"]["M1_sft_dist"] = evaluate_and_summarize(
            mdl, tok, eval_samples, perm_samples, condition="pluralistic_dist", batch_size=args.eval_batch_size, run_perm=True
        )
    sft_merged_dir = ckpt_root / "M1_sft_merged_tmp"
    mdl.save_pretrained(str(sft_merged_dir))
    tok.save_pretrained(str(sft_merged_dir))
    del mdl, tok
    free_gpu()
    if args.cleanup_checkpoints:
        shutil.rmtree(sft_dir, ignore_errors=True)
    _save()

    # 5. SFT + Distributional GRPO (M4_sft_grpo_dist) warm-started from merged M1_sft_dist
    print("\n=== 5/5: SFT + Distributional GRPO (M4_sft_grpo_dist) ===", flush=True)
    warm_dir = ckpt_root / "M4_sft_grpo_dist"
    summary["training_diagnostics"]["M4_sft_grpo_dist"] = run_grpo(
        str(sft_merged_dir), train_samples, warm_dir, mode="distributional",
        num_generations=args.num_generations, max_steps=args.grpo_steps, lr=5e-6,
    )
    mdl, tok = load_adapter_for_eval(str(sft_merged_dir), warm_dir)
    summary["methods"]["M4_sft_grpo_dist"] = evaluate_and_summarize(
        mdl, tok, eval_samples, perm_samples, condition="pluralistic_dist", batch_size=args.eval_batch_size, run_perm=True
    )
    del mdl, tok
    free_gpu()
    if args.cleanup_checkpoints:
        shutil.rmtree(warm_dir, ignore_errors=True)
        shutil.rmtree(sft_merged_dir, ignore_errors=True)
        shutil.rmtree(ckpt_root, ignore_errors=True)
    _save()

    # Print executive summary table
    print(f"\n=== GPU POST-TRAINING ABLATION RESULTS (N={len(eval_samples)} Position-Debiased Eval) ===", flush=True)
    hdr = f"{'Method':22s} | {'Val':4s} | {'Top1↑':6s} | {'Maj↑':6s} | {'BrInd↓':6s} | {'BrEmp↓':6s} | {'JSD↓':6s} | {'ECE↓':6s} | {'Flip↓':5s}"
    print(hdr + "\n" + "-" * len(hdr), flush=True)
    for name, res in summary["methods"].items():
        m = res["metrics"]
        fl = res.get("position_consistency", {}).get("winner_flip_rate")
        fl_s = f"{fl:5.3f}" if fl is not None else "  —  "
        print(
            f"{name:22s} | {m['valid_json_rate']:4.2f} | {m['top1_accuracy']:6.4f} | {m['majority_accuracy']:6.4f} | "
            f"{m['brier_individual']:6.4f} | {m['brier_empirical']:6.4f} | {m['jsd_empirical']:6.4f} | {m['ece']:6.4f} | {fl_s}",
            flush=True,
        )

    print("\n===PLURALJUDGE_GPU_JSON_START===", flush=True)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print("===PLURALJUDGE_GPU_JSON_END===", flush=True)
    print("===PLURALJUDGE_DONE===", flush=True)


if __name__ == "__main__":
    main()
