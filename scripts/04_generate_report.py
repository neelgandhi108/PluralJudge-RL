#!/usr/bin/env python3
"""Step 4: Generate a structured Markdown pilot research report from dataset_audit.json and pilot_summary.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]

SHORT_MODEL = {
    "google/gemini-2.5-flash-lite": "Gemini-2.5-Flash-Lite",
    "qwen/qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B",
    "meta-llama/llama-3.1-8b-instruct": "Llama-3.1-8B",
}


def fmt(v: Any, digits: int = 4) -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.{digits}f}"
    return str(v)


def generate_report(audit: Dict[str, Any], summary: Dict[str, Any]) -> str:
    lines = []
    lines.append("# PluralJudge-RL: 100-Sample Multilingual OpenRouter Pilot Report\n")

    stats = summary.get("client_stats", {})
    lines.append(
        f"**Pilot Scope:** {summary['n_samples']} leakage-free Turn-1 examples stratified equally across "
        f"5 languages (English, French, Hindi, Italian, Portuguese; 20 per language), each backed by "
        f"exact multi-annotator candidate-set distributions ($N \\ge 3$ unique annotators per identical 4-response set) "
        f"and $k=3$ non-overlapping historical support comparisons per target annotator.\n"
    )
    lines.append(
        f"**Total OpenRouter Pilot Spend:** `\\${summary.get('total_experiment_cost_usd', 0.0):.4f}` USD "
        f"across `{summary.get('total_experiment_inferences', 0):,}` LLM judge inferences "
        f"(plus ~`\\$0.015` for smoke tests & Devanagari length retries; `$2.61` of `$3.00` budget remaining).\n"
    )

    # Section 1: Dataset Audit
    lines.append("## 1. Full Community Alignment Dataset Audit (Section 9 Verification)\n")
    lines.append("| Metric | Audited Value |")
    lines.append("|---|---:|")
    lines.append(f"| Raw conversations | {audit['n_raw_conversations']:,} |")
    lines.append(f"| Flattened 4-choice turn comparisons | {audit['n_flattened_comparisons']:,} |")
    lines.append(f"| Unique annotators | {audit['n_unique_annotators']:,} |")
    lines.append(f"| Median conversations / comparisons per annotator | {audit['median_conversations_per_annotator']:.0f} / {audit['median_comparisons_per_annotator']:.0f} |")
    lines.append(f"| Non-English comparisons | {audit['pct_non_english']:.2f}% |")
    lines.append(f"| Comparisons with human feedback explanation | {audit['pct_with_feedback']:.2f}% |")
    rc = audit["repeated_prompt_candidate_consistency"]
    lines.append(
        f"| Repeated prompts ($N\\ge2$) with **different** candidate sets | "
        f"{rc['repeated_prompts_different_candidates']:,} / {rc['repeated_prompts_different_candidates'] + rc['repeated_prompts_identical_candidates']:,} "
        f"({100.0 * rc['repeated_prompts_different_candidates'] / max(1, rc['repeated_prompts_different_candidates'] + rc['repeated_prompts_identical_candidates']):.1f}%) |"
    )
    eco = audit["exact_candidate_set_overlap"]
    lines.append(f"| Exact candidate-set groups ($N\\ge3$ / $N\\ge10$ unique annotators) | {eco['groups_n_ge_3']:,} / {eco['groups_n_ge_10']:,} |")
    lines.append(f"| Total annotations in exact candidate-set groups ($N\\ge3$) | {eco['examples_in_n_ge_3']:,} |")
    ed = audit["empirical_disagreement_ge3"]
    lines.append(
        f"| Empirical normalized Shannon entropy ($N\\ge3$ groups) | "
        f"Mean `{ed['mean_norm_entropy']:.4f}`, Median `{ed['median_norm_entropy']:.4f}` |"
    )
    b = ed["buckets"]
    lines.append(
        f"| Disagreement regime breakdown ($N\\ge3$ groups) | "
        f"High: {b.get('high', 0):,} | Moderate: {b.get('moderate', 0):,} | Low: {b.get('low', 0):,} |"
    )
    lines.append("")

    # Section 2: Main Results Table
    lines.append("## 2. Main Pilot Results Table (All 100 Samples)\n")
    lines.append(
        "| Model / Condition | Valid JSON | Top-1 Acc ↑ | Maj Acc ↑ | Pairwise ↑ | "
        "Brier (Ind) ↓ | Brier (Emp) ↓ | JSD (Emp) ↓ | NLL (Emp) ↓ | ECE ↓ | Worst-Lang ↑ |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for bname, r in summary["baselines"].items():
        lines.append(
            f"| *Baseline: {bname}* | {fmt(r['valid_json_rate'], 2)} | {fmt(r['top1_accuracy'])} | "
            f"{fmt(r.get('majority_accuracy'))} | {fmt(r['pairwise_accuracy'])} | {fmt(r['brier_individual'])} | "
            f"{fmt(r.get('brier_empirical'))} | {fmt(r.get('jsd_empirical'))} | {fmt(r.get('nll_empirical'))} | "
            f"{fmt(r['ece'])} | {fmt(r['worst_group_lang_accuracy'])} |"
        )

    for model, cmap in summary["conditions"].items():
        sm = SHORT_MODEL.get(model, model)
        for cond, r in cmap.items():
            ci_acc = summary["bootstrap_cis"][model][cond]["top1_accuracy_95ci"]
            ci_be = summary["bootstrap_cis"][model][cond]["brier_empirical_95ci"]
            lines.append(
                f"| **{sm}** — `{cond}` | {fmt(r['valid_json_rate'], 2)} | "
                f"{fmt(r['top1_accuracy'])} [{ci_acc['ci_low']:.2f}, {ci_acc['ci_high']:.2f}] | "
                f"{fmt(r.get('majority_accuracy'))} | {fmt(r['pairwise_accuracy'])} | "
                f"{fmt(r['brier_individual'])} | "
                f"{fmt(r.get('brier_empirical'))} [{ci_be['ci_low']:.2f}, {ci_be['ci_high']:.2f}] | "
                f"{fmt(r.get('jsd_empirical'))} | {fmt(r.get('nll_empirical'))} | "
                f"{fmt(r['ece'])} | {fmt(r['worst_group_lang_accuracy'])} |"
            )

    for model, g in summary["grpo_rollouts"].items():
        sm = SHORT_MODEL.get(model, model)
        r = g["ensemble_metrics"]
        lines.append(
            f"| **{sm}** — `4-rollout_ensemble` | {fmt(r['valid_json_rate'], 2)} | "
            f"{fmt(r['top1_accuracy'])} | {fmt(r.get('majority_accuracy'))} | {fmt(r['pairwise_accuracy'])} | "
            f"{fmt(r['brier_individual'])} | {fmt(r.get('brier_empirical'))} | "
            f"{fmt(r.get('jsd_empirical'))} | {fmt(r.get('nll_empirical'))} | "
            f"{fmt(r['ece'])} | {fmt(r['worst_group_lang_accuracy'])} |"
        )
    lines.append("")

    # Section 3: Disagreement Regime Analysis (Exp 2)
    lines.append("## 3. Experiment 2: Performance Across Human Disagreement Regimes\n")
    lines.append("| Model / Condition | Low (n=30) Brier↓ / JSD↓ | Moderate (n=35) Brier↓ / JSD↓ | High (n=35) Brier↓ / JSD↓ |")
    lines.append("|---|---:|---:|---:|")
    for model, cmap in summary["conditions"].items():
        sm = SHORT_MODEL.get(model, model)
        for cond in ("majority_binary", "pluralistic_dist"):
            if cond not in cmap:
                continue
            bd = cmap[cond]["by_disagreement_bucket"]
            lines.append(
                f"| {sm} — `{cond}` | "
                f"{bd['low']['brier_empirical']:.4f} / {bd['low']['jsd_empirical']:.4f} | "
                f"{bd['moderate']['brier_empirical']:.4f} / {bd['moderate']['jsd_empirical']:.4f} | "
                f"{bd['high']['brier_empirical']:.4f} / {bd['high']['jsd_empirical']:.4f} |"
            )
    lines.append("")

    # Section 4: Position Bias Audit (Reward 4)
    lines.append("## 4. Position-Permutation Consistency Audit (Reward 4)\n")
    lines.append("| Model | Valid Pairs | Mean $R_{\\text{pos}}$ ↑ | Median $R_{\\text{pos}}$ ↑ | Winner Flip Rate ↓ | Orig Slot Dist (A/B/C/D) |")
    lines.append("|---|---:|---:|---:|---:|---|")
    for model, pc in summary["position_consistency"].items():
        sm = SHORT_MODEL.get(model, model)
        sd = pc["orig_slot_dist"]
        sd_str = f"{sd['A']:.2f} / {sd['B']:.2f} / {sd['C']:.2f} / {sd['D']:.2f}"
        lines.append(
            f"| {sm} | {pc['n_valid_pairs']} | {fmt(pc['mean_r_pos'])} | {fmt(pc['median_r_pos'])} | "
            f"{fmt(pc['winner_flip_rate'])} | {sd_str} |"
        )
    lines.append("")

    # Section 5: GRPO Rollout Diagnostics
    lines.append("## 5. GRPO Multi-Rollout Diagnostics ($K=4, T=0.9$)\n")
    lines.append(
        "| Model | Binary GRPO Active Groups ↑ | Dist GRPO (1-hot) Active ↑ | Dist GRPO (Emp) Active ↑ | "
        "Mean-of-4 Brier ↓ | Ensemble Brier ↓ | Best-of-4 Oracle Brier ↓ | RL Headroom (Δ Brier) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for model, g in summary["grpo_rollouts"].items():
        sm = SHORT_MODEL.get(model, model)
        lines.append(
            f"| {sm} | {100*g['binary_grpo_active_group_rate']:.1f}% | "
            f"{100*g['dist_ind_grpo_active_group_rate']:.1f}% | "
            f"{100*g['dist_emp_grpo_active_group_rate']:.1f}% | "
            f"{g['mean_of_k_brier_emp']:.4f} | {g['ensemble_metrics']['brier_empirical']:.4f} | "
            f"{g['best_of_k_oracle_brier_emp']:.4f} | **{g['brier_oracle_headroom']:.4f}** |"
        )
    lines.append("")

    # Section 6: Human-in-the-Loop Routing (Exp 5)
    lines.append("## 6. Experiment 5: Simulated Human-in-the-Loop Routing ($m=2$ Disjoint Human Votes)\n")
    qwen_key = "qwen/qwen3-30b-a3b-instruct-2507"
    if qwen_key in summary["human_routing"]:
        rt = summary["human_routing"][qwen_key]
        lines.append("Model: **Qwen3-30B-A3B** (Empirical Brier ↓ at 0%, 20%, 40%, 60%, 100% query budgets):\n")
        lines.append("| Routing Policy | 0% Queries | 20% Queries | 40% Queries | 60% Queries | 100% Queries | Peak Utility ($\\lambda=0.05$) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        idxs = [0, 2, 4, 6, 10]
        for pol, metrics in rt["policies"].items():
            be = metrics["brier_empirical"]
            ut = metrics["utility_lambda_005"]
            best_i = max(range(len(ut)), key=lambda i: ut[i])
            lines.append(
                f"| `{pol}` | {be[idxs[0]]:.4f} | {be[idxs[1]]:.4f} | {be[idxs[2]]:.4f} | "
                f"{be[idxs[3]]:.4f} | {be[idxs[4]]:.4f} | {ut[best_i]:.4f} (@ {int(rt['budgets'][best_i]*100)}%) |"
            )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    audit = json.load(open(ROOT / "results" / "dataset_audit.json", encoding="utf-8"))
    summary = json.load(open(ROOT / "results" / "pilot_summary.json", encoding="utf-8"))
    md = generate_report(audit, summary)
    out_path = ROOT / "results" / "pilot_report.md"
    out_path.write_text(md, encoding="utf-8")
    print(f"Generated report -> {out_path}")


if __name__ == "__main__":
    main()
