#!/usr/bin/env python3
"""Step 12: Complete GPU Baselines + Position-Consistency RL + Personalization RL Pipeline.

Runs on a single open-weight backbone (default: Qwen/Qwen3-4B-Instruct-2507) using strictly
leakage-free splits (`train_rich_400.json`, `val_rich_100.json`, `train_pers_400.json`) and
evaluates EVERY method on the exact same `eval_fast_200.json` (N=200, 40/lang, unseen prompts,
unseen candidate sets, unseen annotators) + N=100 position-swap audit (20/lang):

  Zero-shot Base Controls:
    - M0_base_majority        (deterministic majority prompt)
    - M0_base_plural          (anchor-free v2 pluralistic distributional prompt)
    - M0_base_demo            (anchor-free v2 demographic conditioning)
    - M0_base_behav           (anchor-free v2 k=3 behavioral history conditioning)
  Strong Non-GRPO Baselines:
    - B1_bt_rm_raw / tempcal  (Pairwise Bradley-Terry RM + val-set temperature calibration)
    - B2_soft_label_sft       (Direct Soft-Label KL/CE SFT over {A, B, C, D} token logits)
    - B3_dpo_judge            (Pairwise DPO on generative JSON judge outputs)
    - M1_sft_dist_fair        (Completion-only generative JSON SFT)
  On-Policy GRPO RL Policies:
    - M2_grpo_binary          (Binary accuracy reward R_ind in {0, 1})
    - M3_grpo_dist            (Proper-scoring distributional reward R_dist)
    - M5_grpo_dist_pos        (Joint R_dist + online paired-permutation consistency R_pos)
    - M6_grpo_personalize     (Contrastive single-vote proper-scoring personalization RL: R_brier + R_ctx)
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

from pluraljudge.rl_posttrain import (
    eval_generative_batched,
    free_gpu,
    summarize_predictions,
    train_and_eval_bt_rm,
    train_and_eval_dpo_judge,
    train_and_eval_grpo_fast,
    train_and_eval_json_sft,
    train_and_eval_soft_label_sft,
)


def _strip_preds(obj: Any) -> Any:
    """Return a lightweight metrics-only copy without compact per-item predictions."""
    if isinstance(obj, dict):
        return {k: _strip_preds(v) for k, v in obj.items() if k not in ("compact_preds", "compact_perm_preds")}
    if isinstance(obj, list):
        return [_strip_preds(x) for x in obj]
    return obj


def _print_table(methods: Dict[str, Any], title: str) -> None:
    print(f"\n=== {title} ===", flush=True)
    hdr = f"{'Method':28s} | {'Val':4s} | {'Top1↑':6s} | {'Maj↑':6s} | {'BrInd↓':6s} | {'BrEmp↓':6s} | {'JSD↓':6s} | {'ECE↓':6s} | {'Flip↓':5s} | {'Rpos↑':5s}"
    print(hdr + "\n" + "-" * len(hdr), flush=True)
    for name, res in methods.items():
        m = res.get("metrics") or {}
        if not m:
            continue
        pc = res.get("position_consistency") or {}
        fl = pc.get("winner_flip_rate")
        rp = pc.get("mean_r_pos")
        fl_s = f"{fl:5.3f}" if fl is not None else "  —  "
        rp_s = f"{rp:5.3f}" if rp is not None else "  —  "
        print(
            f"{name:28s} | {m.get('valid_json_rate', 0):4.2f} | {m.get('top1_accuracy', 0):6.4f} | "
            f"{m.get('majority_accuracy', 0):6.4f} | {m.get('brier_individual', 0):6.4f} | "
            f"{m.get('brier_empirical', 0):6.4f} | {m.get('jsd_empirical', 0):6.4f} | "
            f"{m.get('ece', 0):6.4f} | {fl_s} | {rp_s}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--train-rich", type=str, default="data/gpu_splits/train_rich_400.json")
    parser.add_argument("--val-rich", type=str, default="data/gpu_splits/val_rich_100.json")
    parser.add_argument("--train-pers", type=str, default="data/gpu_splits/train_pers_400.json")
    parser.add_argument("--eval-file", type=str, default="data/gpu_splits/eval_fast_200.json")
    parser.add_argument("--eval-limit", type=int, default=200)
    parser.add_argument("--steps-bin", type=int, default=40)
    parser.add_argument("--steps-dist", type=int, default=35)
    parser.add_argument("--steps-pos", type=int, default=40)
    parser.add_argument("--steps-pers", type=int, default=40)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-completion-tokens", type=int, default=192)
    parser.add_argument("--eval-batch-size", type=int, default=24)
    parser.add_argument("--resume-from", type=str, default="", help="Optional existing gpu_v2_results.json to resume from")
    parser.add_argument("--out-full", type=str, default="results/gpu_v2_results.json")
    parser.add_argument("--out-summary", type=str, default="results/gpu_v2_summary.json")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
    if vram_gb < 36.0 and args.eval_batch_size > 12:
        args.eval_batch_size = 12
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | eval_batch_size={args.eval_batch_size}", flush=True)

    train_rich = json.load(open(ROOT / args.train_rich, encoding="utf-8"))["samples"]
    val_rich = json.load(open(ROOT / args.val_rich, encoding="utf-8"))["samples"]
    train_pers = json.load(open(ROOT / args.train_pers, encoding="utf-8"))["samples"]
    all_eval = json.load(open(ROOT / args.eval_file, encoding="utf-8"))["samples"]

    if args.eval_limit < len(all_eval):
        per_l = max(1, args.eval_limit // 5)
        by_l: Dict[str, List[Dict[str, Any]]] = {}
        for s in all_eval:
            by_l.setdefault(s["language"], []).append(s)
        eval_samples = [x for l in sorted(by_l) for x in by_l[l][:per_l]]
    else:
        eval_samples = all_eval

    # Balanced 50% subset (N=100 = 20/lang) for position-swap audit
    by_lp: Dict[str, List[Dict[str, Any]]] = {}
    for s in eval_samples:
        by_lp.setdefault(s["language"], []).append(s)
    perm_per_l = max(1, (len(eval_samples) // 5) // 2)
    perm_samples = [x for l in sorted(by_lp) for x in by_lp[l][:perm_per_l]]

    t_global = time.time()
    out_full = ROOT / args.out_full
    out_summary = ROOT / args.out_summary
    out_full.parent.mkdir(parents=True, exist_ok=True)

    payload: Dict[str, Any] = {
        "model": args.model,
        "gpu_name": gpu_name,
        "vram_gb": round(vram_gb, 1),
        "n_train_rich": len(train_rich),
        "n_val_rich": len(val_rich),
        "n_train_pers": len(train_pers),
        "n_eval": len(eval_samples),
        "n_perm_eval": len(perm_samples),
        "grpo_steps": {
            "binary": args.steps_bin,
            "dist": args.steps_dist,
            "dist_pos": args.steps_pos,
            "personalize": args.steps_pers,
        },
        "num_generations": args.num_generations,
        "methods": {},
        "diagnostics": {},
    }

    if args.resume_from and (ROOT / args.resume_from).exists():
        prev = json.load(open(ROOT / args.resume_from, encoding="utf-8"))
        payload["methods"].update(prev.get("methods", {}))
        payload["diagnostics"].update(prev.get("diagnostics", {}))
        print(f"Resumed {len(payload['methods'])} methods from {args.resume_from}: {list(payload['methods'].keys())}", flush=True)

    def _save() -> None:
        payload["elapsed_seconds"] = round(time.time() - t_global, 1)
        with open(out_full, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        with open(out_summary, "w", encoding="utf-8") as f:
            json.dump(_strip_preds(payload), f, indent=2, ensure_ascii=False)

    # 1. Base Zero-Shot Controls (M0)
    if all(k in payload["methods"] for k in ("M0_base_majority", "M0_base_plural", "M0_base_demo", "M0_base_behav")):
        print("\n=== [1/9] Skipping M0 (loaded from resume) ===", flush=True)
    else:
        print("\n=== [1/9] Evaluating Zero-Shot Base Controls (M0) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        mdl = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        p_maj = eval_generative_batched(mdl, tok, eval_samples, "majority_binary", batch_size=args.eval_batch_size)
        payload["methods"]["M0_base_majority"] = summarize_predictions(p_maj)

        p_plu = eval_generative_batched(mdl, tok, eval_samples, "pluralistic_dist", batch_size=args.eval_batch_size)
        p_plu_perm = eval_generative_batched(mdl, tok, perm_samples, "permuted_dist", batch_size=args.eval_batch_size)
        payload["methods"]["M0_base_plural"] = summarize_predictions(p_plu, p_plu_perm, perm_samples)

        p_demo = eval_generative_batched(mdl, tok, eval_samples, "demographic_cond", batch_size=args.eval_batch_size)
        payload["methods"]["M0_base_demo"] = summarize_predictions(p_demo)

        p_behav = eval_generative_batched(mdl, tok, eval_samples, "behavioral_cond", batch_size=args.eval_batch_size)
        payload["methods"]["M0_base_behav"] = summarize_predictions(p_behav)

        del mdl, tok
        free_gpu()
        _save()
        _print_table(payload["methods"], f"Progress after 1/9 (N={len(eval_samples)})")

    # 2. Baseline B1: Bradley-Terry Reward Model (+ Val Temperature Scaling)
    if "B1_bt_rm_raw" in payload["methods"] and "B1_bt_rm_tempcal" in payload["methods"]:
        print("\n=== [2/9] Skipping B1_bt_rm (loaded from resume) ===", flush=True)
    else:
        print("\n=== [2/9] Baseline B1: Pairwise Bradley-Terry RM ===", flush=True)
        bt_res = train_and_eval_bt_rm(
            args.model, train_rich, val_rich, eval_samples, perm_samples, epochs=3, lr=5e-5, grad_accum=4
        )
        payload["methods"]["B1_bt_rm_raw"] = bt_res["B1_bt_rm_raw"]
        payload["methods"]["B1_bt_rm_tempcal"] = bt_res["B1_bt_rm_tempcal"]
        payload["diagnostics"]["B1_bt_rm"] = bt_res["diagnostics"]
        _save()

    # 3. Baseline B2: Direct Soft-Label KL/CE SFT on {A, B, C, D} Logits
    if "B2_soft_label_sft" in payload["methods"] and "B2_soft_label_sft_behav" in payload["methods"]:
        print("\n=== [3/9] Skipping B2_soft_label_sft (loaded from resume) ===", flush=True)
    else:
        print("\n=== [3/9] Baseline B2: Direct Soft-Label Logit SFT ===", flush=True)
        soft_res = train_and_eval_soft_label_sft(
            args.model, train_rich, eval_samples, perm_samples, epochs=3, lr=3e-5, batch_size=2, grad_accum=4
        )
        payload["methods"]["B2_soft_label_sft"] = soft_res["B2_soft_label_sft"]
        payload["methods"]["B2_soft_label_sft_behav"] = soft_res["B2_soft_label_sft_behav"]
        payload["diagnostics"]["B2_soft_label_sft"] = soft_res["diagnostics"]
        _save()

    # 4. Baseline B3: Pairwise DPO on Generative JSON Judge
    if "B3_dpo_judge" in payload["methods"]:
        print("\n=== [4/9] Skipping B3_dpo_judge (loaded from resume) ===", flush=True)
    else:
        print("\n=== [4/9] Baseline B3: Pairwise DPO Judge ===", flush=True)
        dpo_res = train_and_eval_dpo_judge(
            args.model,
            train_rich,
            eval_samples,
            perm_samples,
            epochs=2,
            lr=2e-5,
            beta=0.1,
            grad_accum=8,
            eval_batch_size=args.eval_batch_size,
        )
        payload["methods"]["B3_dpo_judge"] = dpo_res["B3_dpo_judge"]
        payload["diagnostics"]["B3_dpo_judge"] = dpo_res["diagnostics"]
        _save()

    # 5. Baseline M1: Completion-Only Generative JSON SFT
    if "M1_sft_dist_fair" in payload["methods"]:
        print("\n=== [5/9] Skipping M1_sft_dist_fair (loaded from resume) ===", flush=True)
    else:
        print("\n=== [5/9] Baseline M1: Completion-Only Generative JSON SFT ===", flush=True)
        sft_res = train_and_eval_json_sft(
            args.model,
            train_rich,
            eval_samples,
            perm_samples,
            epochs=2,
            lr=2e-5,
            grad_accum=8,
            eval_batch_size=args.eval_batch_size,
        )
        payload["methods"]["M1_sft_dist_fair"] = sft_res["M1_sft_dist_fair"]
        payload["diagnostics"]["M1_sft_dist_fair"] = sft_res["diagnostics"]
        _save()
        _print_table(payload["methods"], f"Progress after All Baselines 5/9 (N={len(eval_samples)})")

    # 6. RL M2: Binary-Reward GRPO (complete evaluation + live gradient diagnostics)
    if "M2_grpo_binary" in payload["methods"]:
        print("\n=== [6/9] Skipping M2_grpo_binary (loaded from resume) ===", flush=True)
    else:
        print("\n=== [6/9] RL M2: Binary-Reward GRPO (R_ind) ===", flush=True)
        m2_res = train_and_eval_grpo_fast(
            args.model,
            train_rich,
            eval_samples,
            perm_samples,
            mode="binary",
            run_name="M2_grpo_binary",
            max_steps=args.steps_bin,
            prompts_per_step=4,
            num_generations=args.num_generations,
            lr=2e-5,
            beta=0.02,
            max_completion_tokens=args.max_completion_tokens,
            eval_batch_size=args.eval_batch_size,
            eval_conditions=("pluralistic_dist",),
            run_perm_eval=True,
        )
        payload["methods"]["M2_grpo_binary"] = m2_res["eval"]["pluralistic_dist"]
        payload["diagnostics"]["M2_grpo_binary"] = m2_res["diagnostics"]
        _save()

    # 7. RL M3: Distributional-Reward GRPO (R_dist proper scoring rule)
    if "M3_grpo_dist" in payload["methods"]:
        print("\n=== [7/9] Skipping M3_grpo_dist (loaded from resume) ===", flush=True)
    else:
        print("\n=== [7/9] RL M3: Distributional-Reward GRPO (R_dist) ===", flush=True)
        m3_res = train_and_eval_grpo_fast(
            args.model,
            train_rich,
            eval_samples,
            perm_samples,
            mode="distributional",
            run_name="M3_grpo_dist",
            max_steps=args.steps_dist,
            prompts_per_step=4,
            num_generations=args.num_generations,
            lr=2.5e-5,
            beta=0.015,
            max_completion_tokens=args.max_completion_tokens,
            eval_batch_size=args.eval_batch_size,
            eval_conditions=("pluralistic_dist",),
            run_perm_eval=True,
        )
        payload["methods"]["M3_grpo_dist"] = m3_res["eval"]["pluralistic_dist"]
        payload["diagnostics"]["M3_grpo_dist"] = m3_res["diagnostics"]
        _save()

    # 8. RL M5: Joint Distributional + Online Paired-Permutation Consistency GRPO (R_dist + R_pos)
    if "M5_grpo_dist_pos" in payload["methods"]:
        print("\n=== [8/9] Skipping M5_grpo_dist_pos (loaded from resume) ===", flush=True)
    else:
        print("\n=== [8/9] RL M5: Distributional + Position-Consistency GRPO (R_dist + R_pos) ===", flush=True)
        m5_res = train_and_eval_grpo_fast(
            args.model,
            train_rich,
            eval_samples,
            perm_samples,
            mode="dist_pos",
            run_name="M5_grpo_dist_pos",
            max_steps=args.steps_pos,
            prompts_per_step=4,
            num_generations=args.num_generations,
            lr=2.5e-5,
            beta=0.015,
            max_completion_tokens=args.max_completion_tokens,
            eval_batch_size=args.eval_batch_size,
            eval_conditions=("pluralistic_dist",),
            run_perm_eval=True,
        )
        payload["methods"]["M5_grpo_dist_pos"] = m5_res["eval"]["pluralistic_dist"]
        payload["diagnostics"]["M5_grpo_dist_pos"] = m5_res["diagnostics"]
        _save()

    # 9. RL M6: Contrastive Behavioral Personalization GRPO (Single-Vote Proper Scoring: R_brier + R_ctx)
    if "M6_grpo_pers_behav" in payload["methods"]:
        print("\n=== [9/9] Skipping M6_grpo_personalize (loaded from resume) ===", flush=True)
    else:
        print("\n=== [9/9] RL M6: Contrastive Behavioral Personalization GRPO (R_brier + R_ctx) ===", flush=True)
        m6_res = train_and_eval_grpo_fast(
            args.model,
            train_pers,
            eval_samples,
            perm_samples,
            mode="personalize",
            run_name="M6_grpo_personalize",
            max_steps=args.steps_pers,
            prompts_per_step=4,
            num_generations=args.num_generations,
            lr=2.5e-5,
            beta=0.015,
            max_completion_tokens=args.max_completion_tokens,
            eval_batch_size=args.eval_batch_size,
            eval_conditions=("behavioral_cond", "pluralistic_dist", "demographic_cond"),
            run_perm_eval=False,
        )
        payload["methods"]["M6_grpo_pers_behav"] = m6_res["eval"]["behavioral_cond"]
        payload["methods"]["M6_grpo_pers_nocontext"] = m6_res["eval"]["pluralistic_dist"]
        payload["methods"]["M6_grpo_pers_demo"] = m6_res["eval"]["demographic_cond"]
        payload["diagnostics"]["M6_grpo_personalize"] = m6_res["diagnostics"]
        _save()

    _print_table(payload["methods"], f"FINAL GPU V2 ABLATION RESULTS (N={len(eval_samples)}, Perm N={len(perm_samples)})")
    print(f"\nElapsed total: {payload['elapsed_seconds']}s | Saved -> {out_full} & {out_summary}", flush=True)
    print("===PLURALJUDGE_V2_DONE===", flush=True)


if __name__ == "__main__":
    main()
