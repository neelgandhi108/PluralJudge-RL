"""GPU training pipeline for PluralJudge-RL (Distributional SFT + Distributional GRPO).

Implements Section 10 & 12 of the proposal using Hugging Face TRL + PEFT on
Qwen/Qwen3-4B-Instruct-2507 (or any causal LM backbone).

NOTE: This module requires a CUDA GPU with `torch`, `transformers`, `datasets`, `peft`,
and `trl` installed. The reward functions and prompt formatting are shared directly with
the OpenRouter pilot pipeline so zero-shot/prompted baselines and trained policies use
identical task formatting and reward math.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from .prompts import build_messages
from .rewards import LABELS, human_alignment_reward_trl, one_hot_dist


@dataclass
class PluralJudgeTrainConfig:
    model_name: str = "Qwen/Qwen3-4B-Instruct-2507"
    output_dir: str = "./outputs/pluraljudge-grpo"
    method: str = "grpo_dist"  # "sft_dist" | "grpo_binary" | "grpo_dist" | "grpo_composite"
    condition: str = "pluralistic_dist"
    learning_rate: float = 5e-6
    num_generations: int = 8
    max_completion_length: int = 512
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 1
    beta: float = 0.04
    temperature: float = 0.9
    lora_r: int = 32
    lora_alpha: int = 64
    logging_steps: int = 10
    bf16: bool = True


def build_trl_records(
    samples: Sequence[Dict[str, Any]],
    condition: str = "pluralistic_dist",
    include_sft_target: bool = False,
) -> List[Dict[str, Any]]:
    """Convert flattened/grouped samples into TRL-compatible dicts.

    Can run on CPU without GPU dependencies for data validation and testing.
    """
    records: List[Dict[str, Any]] = []
    for s in samples:
        msgs = build_messages(s, condition=condition)
        rec: Dict[str, Any] = {
            "prompt": msgs,
            "human_choice": s["human_choice"],
            "human_distribution": s.get("empirical_dist"),
            "language": s.get("language", "en"),
            "annotator_id": str(s.get("annotator_id", "")),
        }
        if include_sft_target:
            target_dist = s.get("empirical_dist") or one_hot_dist(s["human_choice"])
            winner = max(LABELS, key=lambda k: target_dist[k])
            ent = s.get("disagreement_bucket") or "moderate"
            target_json = json.dumps(
                {
                    "reasoning": (
                        s.get("human_feedback")
                        or f"Evaluated all four responses across clarity, helpfulness, and tone; {winner} is most preferred."
                    ),
                    "preference_distribution": {k: round(float(target_dist[k]), 4) for k in LABELS},
                    "preferred_response": winner,
                    "disagreement": ent,
                    "recommend_human_review": ent == "high",
                    "reason_categories": ["clarity", "practicality"],
                },
                ensure_ascii=False,
            )
            rec["messages"] = msgs + [{"role": "assistant", "content": target_json}]
        records.append(rec)
    return records


def train_pluraljudge(samples: Sequence[Dict[str, Any]], cfg: PluralJudgeTrainConfig) -> None:
    """Launch Distributional SFT or GRPO training via Hugging Face TRL + PEFT."""
    try:
        from datasets import Dataset
        from peft import LoraConfig
        from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    except ImportError as exc:
        raise RuntimeError(
            "GPU training requires `torch`, `transformers`, `datasets`, `peft`, and `trl`. "
            "Install them on a CUDA machine via: pip install torch transformers datasets peft trl"
        ) from exc

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    if cfg.method == "sft_dist":
        recs = build_trl_records(samples, condition=cfg.condition, include_sft_target=True)
        train_ds = Dataset.from_list(recs)
        sft_args = SFTConfig(
            output_dir=cfg.output_dir,
            learning_rate=cfg.learning_rate,
            per_device_train_batch_size=cfg.per_device_train_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            num_train_epochs=cfg.num_train_epochs,
            logging_steps=cfg.logging_steps,
            bf16=cfg.bf16,
        )
        trainer = SFTTrainer(
            model=cfg.model_name,
            args=sft_args,
            train_dataset=train_ds,
            peft_config=lora_config,
        )
        trainer.train()
        trainer.save_model(cfg.output_dir)
        return

    recs = build_trl_records(samples, condition=cfg.condition, include_sft_target=False)
    train_ds = Dataset.from_list(recs)

    reward_mode = {
        "grpo_binary": "binary",
        "grpo_dist": "distributional",
        "grpo_composite": "composite",
    }.get(cfg.method)
    if reward_mode is None:
        raise ValueError(f"Unsupported training method: {cfg.method}")

    def _reward_fn(completions: Sequence[Any], human_choice: Sequence[str], human_distribution: Sequence[Any], **kwargs: Any) -> List[float]:
        return human_alignment_reward_trl(
            completions=completions,
            human_choice=human_choice,
            human_distribution=human_distribution,
            mode=reward_mode,
            **kwargs,
        )

    grpo_args = GRPOConfig(
        output_dir=cfg.output_dir,
        learning_rate=cfg.learning_rate,
        num_generations=cfg.num_generations,
        max_completion_length=cfg.max_completion_length,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        num_train_epochs=cfg.num_train_epochs,
        beta=cfg.beta,
        temperature=cfg.temperature,
        logging_steps=cfg.logging_steps,
        bf16=cfg.bf16,
    )
    trainer = GRPOTrainer(
        model=cfg.model_name,
        reward_funcs=[_reward_fn],
        args=grpo_args,
        train_dataset=train_ds,
        peft_config=lora_config,
    )
    trainer.train()
    trainer.save_model(cfg.output_dir)
