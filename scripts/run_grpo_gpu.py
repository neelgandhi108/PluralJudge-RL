#!/usr/bin/env python3
"""GPU training entry point for Distributional SFT and Distributional GRPO (Section 10 & 12).

Example usage on a CUDA machine:
  # 1. Strong Distributional SFT baseline (critical control from Section 12)
  python3 scripts/run_grpo_gpu.py --method sft_dist --data data/processed/pilot_100.json \
      --model Qwen/Qwen3-4B-Instruct-2507 --output-dir outputs/sft-dist

  # 2. Binary-reward GRPO baseline
  python3 scripts/run_grpo_gpu.py --method grpo_binary --data data/processed/pilot_100.json \
      --model Qwen/Qwen3-4B-Instruct-2507 --output-dir outputs/grpo-binary

  # 3. Distributional-reward GRPO (PluralJudge-RL)
  python3 scripts/run_grpo_gpu.py --method grpo_dist --data data/processed/pilot_100.json \
      --model Qwen/Qwen3-4B-Instruct-2507 --output-dir outputs/grpo-dist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.grpo_trainer import PluralJudgeTrainConfig, train_pluraljudge


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PluralJudge-RL (SFT or GRPO) on GPU")
    parser.add_argument("--data", type=str, required=True, help="Path to processed JSON dataset")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument(
        "--method",
        type=str,
        default="grpo_dist",
        choices=["sft_dist", "grpo_binary", "grpo_dist", "grpo_composite"],
    )
    parser.add_argument(
        "--condition",
        type=str,
        default="pluralistic_dist",
        choices=["pluralistic_dist", "demographic_cond", "behavioral_cond", "hybrid_cond"],
    )
    parser.add_argument("--output-dir", type=str, default="./outputs/pluraljudge-grpo")
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.9)
    args = parser.parse_args()

    with open(args.data, "r", encoding="utf-8") as f:
        payload = json.load(f)
    samples = payload["samples"] if isinstance(payload, dict) and "samples" in payload else payload

    cfg = PluralJudgeTrainConfig(
        model_name=args.model,
        output_dir=args.output_dir,
        method=args.method,
        condition=args.condition,
        learning_rate=args.lr,
        num_generations=args.num_generations,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        beta=args.beta,
        temperature=args.temperature,
    )
    train_pluraljudge(samples, cfg)


if __name__ == "__main__":
    main()
