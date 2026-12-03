#!/usr/bin/env python3
"""Step 3: Comprehensive analysis, clustered bootstrap CIs, GRPO diagnostics,
human-in-the-loop routing simulation, and publication figures for PluralJudge-RL.
"""

from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.metrics import (
    brier_score,
    clustered_bootstrap_ci,
    evaluate_predictions,
    nll_score,
    shannon_entropy_norm,
)
from pluraljudge.rewards import (
    LABELS,
    compute_grpo_advantages,
    normalized_jsd,
    one_hot_dist,
    reward_distributional_brier,
    reward_individual,
    reward_position_consistency,
    unpermute_distribution,
)

SHORT_MODEL = {
    "google/gemini-2.5-flash-lite": "Gemini-2.5-Flash-Lite",
    "qwen/qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B",
    "meta-llama/llama-3.1-8b-instruct": "Llama-3.1-8B",
}


def merge_sample_and_pred(sample: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_idx": sample["sample_idx"],
        "example_id": sample["example_id"],
        "annotator_id": sample["annotator_id"],
        "prompt_group_id": sample["candidate_set_hash"],
        "language": sample["language"],
        "country": sample["country"],
        "human_choice": sample["human_choice"],
        "human_feedback": sample.get("human_feedback"),
        "empirical_dist": sample.get("empirical_dist"),
        "disagreement_bucket": sample.get("disagreement_bucket"),
        "disagreement_entropy": sample.get("disagreement_entropy"),
        "valid": pred["valid"],
        "pred_choice": pred["pred_choice"],
        "pred_dist": pred["pred_dist"],
        "reasoning": pred.get("reasoning", ""),
        "disagreement": pred.get("disagreement"),
        "recommend_human_review": pred.get("recommend_human_review"),
        "reason_categories": pred.get("reason_categories"),
    }


def evaluate_baselines(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Analytical reference baselines (Uniform 0.25 each; Empirical-Prior; Oracle)."""
    # Uniform baseline
    uni_recs = [
        {
            "sample_idx": s["sample_idx"],
            "annotator_id": s["annotator_id"],
            "prompt_group_id": s["candidate_set_hash"],
            "language": s["language"],
            "human_choice": s["human_choice"],
            "empirical_dist": s["empirical_dist"],
            "disagreement_bucket": s["disagreement_bucket"],
            "valid": True,
            "pred_choice": "A",
            "pred_dist": {k: 0.25 for k in LABELS},
        }
        for s in samples
    ]
    # Majority-of-empirical oracle (predicts one-hot of population majority winner)
    maj_oracle_recs = []
    for s in samples:
        emp = s["empirical_dist"]
        maj_lbl = max(LABELS, key=lambda k: emp[k])
        maj_oracle_recs.append(
            {
                "sample_idx": s["sample_idx"],
                "annotator_id": s["annotator_id"],
                "prompt_group_id": s["candidate_set_hash"],
                "language": s["language"],
                "human_choice": s["human_choice"],
                "empirical_dist": emp,
                "disagreement_bucket": s["disagreement_bucket"],
                "valid": True,
                "pred_choice": maj_lbl,
                "pred_dist": one_hot_dist(maj_lbl),
            }
        )
    # Full Population Distribution Oracle (predicts exact p_h)
    dist_oracle_recs = []
    for s in samples:
        emp = s["empirical_dist"]
        maj_lbl = max(LABELS, key=lambda k: emp[k])
        dist_oracle_recs.append(
            {
                "sample_idx": s["sample_idx"],
                "annotator_id": s["annotator_id"],
                "prompt_group_id": s["candidate_set_hash"],
                "language": s["language"],
                "human_choice": s["human_choice"],
                "empirical_dist": emp,
                "disagreement_bucket": s["disagreement_bucket"],
                "valid": True,
                "pred_choice": maj_lbl,
                "pred_dist": emp,
            }
        )
    return {
        "uniform_random": evaluate_predictions(uni_recs),
        "oracle_majority_one_hot": evaluate_predictions(maj_oracle_recs),
        "oracle_population_dist": evaluate_predictions(dist_oracle_recs),
    }


def analyze_position_consistency(
    samples: Sequence[Dict[str, Any]],
    orig_preds: Sequence[Dict[str, Any]],
    perm_preds: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    r_pos_vals = []
    flips = []
    orig_choices = Counter()
    perm_choices_displayed = Counter()

    for s, po, pp in zip(samples, orig_preds, perm_preds):
        if not (po["valid"] and pp["valid"] and po["pred_dist"] and pp["pred_dist"]):
            continue
        perm = s["perm_new_to_orig"]
        r_pos = reward_position_consistency(po["pred_dist"], pp["pred_dist"], perm)
        r_pos_vals.append(r_pos)

        orig_lbl_from_perm = perm.get(pp["pred_choice"])
        flips.append(0.0 if orig_lbl_from_perm == po["pred_choice"] else 1.0)
        orig_choices[po["pred_choice"]] += 1
        perm_choices_displayed[pp["pred_choice"]] += 1

    n = len(r_pos_vals)
    return {
        "n_valid_pairs": n,
        "mean_r_pos": round(float(np.mean(r_pos_vals)), 4) if n else None,
        "median_r_pos": round(float(np.median(r_pos_vals)), 4) if n else None,
        "winner_flip_rate": round(float(np.mean(flips)), 4) if n else None,
        "orig_slot_dist": {k: round(orig_choices[k] / max(1, n), 4) for k in LABELS},
        "perm_displayed_slot_dist": {k: round(perm_choices_displayed[k] / max(1, n), 4) for k in LABELS},
    }


def analyze_grpo_rollouts(
    samples: Sequence[Dict[str, Any]],
    rollout_records: Sequence[Dict[str, Any]],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[float]]:
    """Analyze GRPO group reward variance (Binary vs Distributional), Best-of-K headroom,
    and Self-Consistency Distributional Ensembling.

    Returns (summary_dict, ensemble_eval_records, epistemic_disagreement_per_sample).
    """
    bin_stds = []
    dist_emp_stds = []
    dist_ind_stds = []
    bin_live_groups = 0
    dist_emp_live_groups = 0
    dist_ind_live_groups = 0

    best_of_k_brier_emp = []
    mean_of_k_brier_emp = []
    best_of_k_acc_ind = []
    mean_of_k_acc_ind = []

    ensemble_records: List[Dict[str, Any]] = []
    epistemic_jsds: List[float] = []

    for s, rr in zip(samples, rollout_records):
        hc = s["human_choice"]
        emp = s["empirical_dist"]
        valid_dists = []
        r_bin_grp = []
        r_dist_emp_grp = []
        r_dist_ind_grp = []

        for ro in rr["rollouts"]:
            if not ro["valid"] or not ro["pred_dist"]:
                r_bin_grp.append(-1.0)
                r_dist_emp_grp.append(-1.0)
                r_dist_ind_grp.append(-1.0)
                continue
            p_dist = ro["pred_dist"]
            valid_dists.append(p_dist)
            r_bin_grp.append(reward_individual(ro["pred_choice"], hc))
            r_dist_emp_grp.append(reward_distributional_brier(p_dist, emp))
            r_dist_ind_grp.append(reward_distributional_brier(p_dist, one_hot_dist(hc)))

        std_bin = float(np.std(r_bin_grp))
        std_dist_emp = float(np.std(r_dist_emp_grp))
        std_dist_ind = float(np.std(r_dist_ind_grp))
        bin_stds.append(std_bin)
        dist_emp_stds.append(std_dist_emp)
        dist_ind_stds.append(std_dist_ind)

        if std_bin > 1e-6:
            bin_live_groups += 1
        if std_dist_emp > 1e-6:
            dist_emp_live_groups += 1
        if std_dist_ind > 1e-6:
            dist_ind_live_groups += 1

        if valid_dists:
            # Best-of-K vs Mean-of-K
            briers = [brier_score(d, emp) for d in valid_dists]
            accs = [1.0 if max(LABELS, key=lambda k: d[k]) == hc else 0.0 for d in valid_dists]
            best_of_k_brier_emp.append(min(briers))
            mean_of_k_brier_emp.append(float(np.mean(briers)))
            best_of_k_acc_ind.append(max(accs))
            mean_of_k_acc_ind.append(float(np.mean(accs)))

            # Distributional Ensemble (average probability across rollouts)
            avg_dist = {k: float(np.mean([d[k] for d in valid_dists])) for k in LABELS}
            s_sum = sum(avg_dist.values())
            avg_dist = {k: v / s_sum for k, v in avg_dist.items()}
            ens_choice = max(LABELS, key=lambda k: avg_dist[k])

            # Epistemic disagreement: mean JSD of each rollout from the ensemble mean
            ep_jsd = float(np.mean([normalized_jsd(d, avg_dist) for d in valid_dists]))
            epistemic_jsds.append(ep_jsd)

            ensemble_records.append(
                {
                    "sample_idx": s["sample_idx"],
                    "example_id": s["example_id"],
                    "annotator_id": s["annotator_id"],
                    "prompt_group_id": s["candidate_set_hash"],
                    "language": s["language"],
                    "human_choice": hc,
                    "human_feedback": s.get("human_feedback"),
                    "empirical_dist": emp,
                    "disagreement_bucket": s["disagreement_bucket"],
                    "valid": True,
                    "pred_choice": ens_choice,
                    "pred_dist": avg_dist,
                    "reasoning": rr["rollouts"][0].get("reasoning", ""),
                }
            )
        else:
            epistemic_jsds.append(1.0)
            ensemble_records.append(
                {
                    "sample_idx": s["sample_idx"],
                    "example_id": s["example_id"],
                    "annotator_id": s["annotator_id"],
                    "prompt_group_id": s["candidate_set_hash"],
                    "language": s["language"],
                    "human_choice": hc,
                    "human_feedback": s.get("human_feedback"),
                    "empirical_dist": emp,
                    "disagreement_bucket": s["disagreement_bucket"],
                    "valid": False,
                    "pred_choice": None,
                    "pred_dist": None,
                }
            )

    n = len(samples)
    ens_metrics = evaluate_predictions(ensemble_records)
    summary = {
        "n_groups": n,
        "k_rollouts": rollout_records[0]["k_rollouts"] if rollout_records else 0,
        "binary_grpo_active_group_rate": round(bin_live_groups / max(1, n), 4),
        "dist_emp_grpo_active_group_rate": round(dist_emp_live_groups / max(1, n), 4),
        "dist_ind_grpo_active_group_rate": round(dist_ind_live_groups / max(1, n), 4),
        "mean_within_group_std_binary": round(float(np.mean(bin_stds)), 4),
        "mean_within_group_std_dist_emp": round(float(np.mean(dist_emp_stds)), 4),
        "mean_within_group_std_dist_ind": round(float(np.mean(dist_ind_stds)), 4),
        "mean_of_k_brier_emp": round(float(np.mean(mean_of_k_brier_emp)), 4),
        "best_of_k_oracle_brier_emp": round(float(np.mean(best_of_k_brier_emp)), 4),
        "brier_oracle_headroom": round(
            float(np.mean(mean_of_k_brier_emp) - np.mean(best_of_k_brier_emp)), 4
        ),
        "mean_of_k_top1_acc": round(float(np.mean(mean_of_k_acc_ind)), 4),
        "best_of_k_oracle_top1_acc": round(float(np.mean(best_of_k_acc_ind)), 4),
        "ensemble_metrics": ens_metrics,
        "mean_epistemic_jsd": round(float(np.mean(epistemic_jsds)), 4),
    }
    return summary, ensemble_records, epistemic_jsds


def simulate_human_routing(
    samples: Sequence[Dict[str, Any]],
    preds: Sequence[Dict[str, Any]],
    epistemic_scores: Optional[Sequence[float]] = None,
    m_human_votes_per_query: int = 2,
    prior_strength: float = 2.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """Experiment 5: Offline Human-in-the-Loop Routing Simulation.

    When an item is routed to a human query, we reveal `m_human_votes_per_query` real votes
    from `other_annotator_votes` (strictly disjoint from the target annotator's `human_choice`),
    update the judge's predicted distribution via Bayesian pooling:
        p_post = (alpha * p_judge + m * p_queried) / (alpha + m)
    and evaluate against the UNREVEALED target annotator `human_choice` AND against the
    leave-query-out empirical distribution!

    Compares routing policies across query budgets q in {0%, 10%, ..., 100%}:
      - random (averaged over 50 random permutations)
      - judge_entropy: prioritize highest predictive entropy H(p_hat)
      - judge_self_flag: prioritize recommend_human_review=True + disagreement level
      - epistemic_disagreement: prioritize highest cross-rollout JSD (when rollouts available)
      - oracle_gain: upper bound prioritizing largest actual Brier reduction
    """
    rng = np.random.default_rng(seed)
    n = len(samples)

    # Precompute base & queried scores for every item
    base_briers_ind = []
    queried_briers_ind = []
    base_accs = []
    queried_accs = []
    base_briers_emp = []
    queried_briers_emp = []

    entropies = []
    self_flags = []

    for s, p in zip(samples, preds):
        hc = s["human_choice"]
        emp = s["empirical_dist"]
        if p["valid"] and p["pred_dist"]:
            p_dist = p["pred_dist"]
            p_choice = p["pred_choice"]
        else:
            p_dist = {k: 0.25 for k in LABELS}
            p_choice = "A"

        base_briers_ind.append(brier_score(p_dist, one_hot_dist(hc)))
        base_accs.append(1.0 if p_choice == hc else 0.0)
        base_briers_emp.append(brier_score(p_dist, emp))
        entropies.append(shannon_entropy_norm(p_dist))

        dis_map = {"high": 1.0, "moderate": 0.5, "low": 0.0}
        flag_val = (1.0 if p.get("recommend_human_review") else 0.0) + 0.5 * dis_map.get(
            str(p.get("disagreement") or "").lower(), 0.25
        )
        self_flags.append(flag_val + 0.01 * shannon_entropy_norm(p_dist))

        # Draw m real disjoint human votes from other_annotator_votes
        others = list(s.get("other_annotator_votes") or [])
        if others:
            k_draw = min(m_human_votes_per_query, len(others))
            drawn = list(rng.choice(others, size=k_draw, replace=False))
            q_counts = Counter(drawn)
            p_query = {k: q_counts[k] / k_draw for k in LABELS}
            p_post = {
                k: (prior_strength * p_dist[k] + k_draw * p_query[k]) / (prior_strength + k_draw)
                for k in LABELS
            }
            post_choice = max(LABELS, key=lambda k: p_post[k])
            queried_briers_ind.append(brier_score(p_post, one_hot_dist(hc)))
            queried_accs.append(1.0 if post_choice == hc else 0.0)
            queried_briers_emp.append(brier_score(p_post, emp))
        else:
            queried_briers_ind.append(base_briers_ind[-1])
            queried_accs.append(base_accs[-1])
            queried_briers_emp.append(base_briers_emp[-1])

    base_b_ind = np.array(base_briers_ind)
    q_b_ind = np.array(queried_briers_ind)
    base_b_emp = np.array(base_briers_emp)
    q_b_emp = np.array(queried_briers_emp)
    base_a = np.array(base_accs)
    q_a = np.array(queried_accs)

    budgets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

    def _eval_order(order: Sequence[int]) -> Dict[str, List[float]]:
        curve_b_ind, curve_b_emp, curve_acc, curve_util_005 = [], [], [], []
        for frac in budgets:
            k = int(round(frac * n))
            mask = np.zeros(n, dtype=bool)
            if k > 0:
                mask[list(order[:k])] = True
            bi = float(np.mean(np.where(mask, q_b_ind, base_b_ind)))
            be = float(np.mean(np.where(mask, q_b_emp, base_b_emp)))
            ac = float(np.mean(np.where(mask, q_a, base_a)))
            # Cost-sensitive utility R = (1 - Brier_emp/2) - lambda * frac (lambda=0.05)
            util = (1.0 - be / 2.0) - 0.05 * frac
            curve_b_ind.append(round(bi, 4))
            curve_b_emp.append(round(be, 4))
            curve_acc.append(round(ac, 4))
            curve_util_005.append(round(util, 4))
        return {
            "brier_individual": curve_b_ind,
            "brier_empirical": curve_b_emp,
            "top1_accuracy": curve_acc,
            "utility_lambda_005": curve_util_005,
        }

    # Random baseline averaged over 50 seeds
    rand_curves = [_eval_order(rng.permutation(n)) for _ in range(50)]
    random_avg = {
        metric: [round(float(np.mean([c[metric][i] for c in rand_curves])), 4) for i in range(len(budgets))]
        for metric in ("brier_individual", "brier_empirical", "top1_accuracy", "utility_lambda_005")
    }

    policies: Dict[str, Any] = {
        "random": random_avg,
        "predictive_entropy": _eval_order(np.argsort(-np.array(entropies))),
        "self_reported_review": _eval_order(np.argsort(-np.array(self_flags))),
        "oracle_brier_gain": _eval_order(np.argsort(-(base_b_emp - q_b_emp))),
    }
    if epistemic_scores is not None:
        policies["epistemic_rollout_jsd"] = _eval_order(np.argsort(-np.array(epistemic_scores)))

    return {
        "budgets": budgets,
        "m_human_votes_per_query": m_human_votes_per_query,
        "prior_strength": prior_strength,
        "policies": policies,
    }


def make_figures(
    summary: Dict[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 160,
        }
    )

    # Figure 1: Disagreement-Stratified Distributional Calibration (Majority vs Pluralistic vs Ensemble)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    buckets = ["low", "moderate", "high"]
    x = np.arange(len(buckets))
    width = 0.20

    qwen_key = "qwen/qwen3-30b-a3b-instruct-2507"
    gem_key = "google/gemini-2.5-flash-lite"
    series = [
        ("Majority Judge (Qwen3)", summary["conditions"][qwen_key]["majority_binary"]["by_disagreement_bucket"], "#d62728"),
        ("Pluralistic Judge (Qwen3)", summary["conditions"][qwen_key]["pluralistic_dist"]["by_disagreement_bucket"], "#1f77b4"),
        ("Pluralistic Judge (Gemini-Lite)", summary["conditions"][gem_key]["pluralistic_dist"]["by_disagreement_bucket"], "#2ca02c"),
        ("4-Rollout Ensemble (Qwen3)", summary["grpo_rollouts"][qwen_key]["ensemble_metrics"]["by_disagreement_bucket"], "#9467bd"),
    ]
    for ax, metric, title, ylabel in [
        (axes[0], "brier_empirical", "Empirical Brier Score by Disagreement (↓)", "Brier Score (lower is better)"),
        (axes[1], "jsd_empirical", "Empirical JSD by Disagreement (↓)", "Normalized JSD (lower is better)"),
    ]:
        for i, (label, bdict, color) in enumerate(series):
            vals = [bdict[b][metric] for b in buckets]
            ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=color, alpha=0.88)
        uni_vals = [summary["baselines"]["uniform_random"]["by_disagreement_bucket"][b][metric] for b in buckets]
        ax.plot(x, uni_vals, "k--o", linewidth=1.5, markersize=5, label="Uniform (0.25 each)")
        ax.set_xticks(x)
        ax.set_xticklabels(["Low\n(H < 0.35)", "Moderate\n(0.35–0.70)", "High\n(H ≥ 0.70)"])
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0, 0.78)
    axes[1].set_ylim(0, 0.58)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5, fontsize=8, frameon=True)
    fig.suptitle("Experiment 2: Distributional Judges Outperform Deterministic Judges Especially Under High Disagreement", fontsize=11, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.87])
    fig.savefig(fig_dir / "fig1_disagreement_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Personalization Conditioning Ablation (Zero-shot vs Demographic vs Behavioral vs Hybrid)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    cond_order = ["pluralistic_dist", "demographic_cond", "behavioral_cond", "hybrid_cond"]
    cond_labels = ["Zero-shot\nPluralistic", "Demographic\nConditioning", "Behavioral\n(k=3 History)", "Hybrid\n(Demo + Behav)"]
    x = np.arange(len(cond_order))
    w = 0.35

    for ax, metric, title, ylabel in [
        (axes[0], "top1_accuracy", "Individual Annotator Top-1 Accuracy (↑)", "Accuracy"),
        (axes[1], "brier_individual", "Individual Annotator Brier Score (↓)", "Brier Score"),
    ]:
        g_vals = [summary["conditions"][gem_key][c][metric] for c in cond_order]
        q_vals = [summary["conditions"][qwen_key][c][metric] for c in cond_order]
        b1 = ax.bar(x - w / 2, g_vals, w, label="Gemini-2.5-Flash-Lite", color="#2ca02c", alpha=0.88)
        b2 = ax.bar(x + w / 2, q_vals, w, label="Qwen3-30B-A3B", color="#1f77b4", alpha=0.88)
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(cond_labels)
        ax.set_title(title, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(g_vals + q_vals) * 1.18)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=8.5, loc="lower left")
    fig.suptitle("Experiment 3: Behavioral Preference History vs Demographic Conditioning (100 Held-Out Samples)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_personalization_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: GRPO Training Signal Diagnostics (Active Group Rate & Best-of-K Oracle Headroom)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    rmodels = list(summary["grpo_rollouts"].keys())
    rlabels = [SHORT_MODEL[m] for m in rmodels]
    x = np.arange(len(rmodels))
    w = 0.25

    bin_active = [summary["grpo_rollouts"][m]["binary_grpo_active_group_rate"] * 100 for m in rmodels]
    ind_active = [summary["grpo_rollouts"][m]["dist_ind_grpo_active_group_rate"] * 100 for m in rmodels]
    emp_active = [summary["grpo_rollouts"][m]["dist_emp_grpo_active_group_rate"] * 100 for m in rmodels]
    axes[0].bar(x - w, bin_active, w, label="Binary GRPO (R_ind)", color="#d62728", alpha=0.88)
    axes[0].bar(x, ind_active, w, label="Dist. GRPO (1-hot Brier)", color="#ff7f0e", alpha=0.88)
    axes[0].bar(x + w, emp_active, w, label="Dist. GRPO (Empirical Brier)", color="#1f77b4", alpha=0.88)
    for i in range(len(rmodels)):
        axes[0].text(x[i] - w, bin_active[i] + 1.5, f"{bin_active[i]:.0f}%", ha="center", fontsize=8)
        axes[0].text(x[i], ind_active[i] + 1.5, f"{ind_active[i]:.0f}%", ha="center", fontsize=8)
        axes[0].text(x[i] + w, emp_active[i] + 1.5, f"{emp_active[i]:.0f}%", ha="center", fontsize=8)
    axes[0].set_ylim(0, 128)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(rlabels)
    axes[0].set_ylabel("Non-Zero Advantage Groups (%)")
    axes[0].set_title("GRPO Active Gradient Groups (std(R) > 0, ↑)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(axis="y", alpha=0.25)

    mean_k = [summary["grpo_rollouts"][m]["mean_of_k_brier_emp"] for m in rmodels]
    ens_k = [summary["grpo_rollouts"][m]["ensemble_metrics"]["brier_empirical"] for m in rmodels]
    best_k = [summary["grpo_rollouts"][m]["best_of_k_oracle_brier_emp"] for m in rmodels]
    axes[1].bar(x - w, mean_k, w, label="Mean-of-4 Rollout", color="#7f7f7f", alpha=0.85)
    axes[1].bar(x, ens_k, w, label="4-Rollout Ensemble", color="#9467bd", alpha=0.88)
    axes[1].bar(x + w, best_k, w, label="Best-of-4 RL Headroom", color="#2ca02c", alpha=0.88)
    for i in range(len(rmodels)):
        axes[1].text(x[i] - w, mean_k[i] + 0.008, f"{mean_k[i]:.3f}", ha="center", fontsize=8)
        axes[1].text(x[i], ens_k[i] + 0.008, f"{ens_k[i]:.3f}", ha="center", fontsize=8)
        axes[1].text(x[i] + w, best_k[i] + 0.008, f"{best_k[i]:.3f}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 0.46)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(rlabels)
    axes[1].set_ylabel("Empirical Brier Score (↓)")
    axes[1].set_title("K=4 Rollout Calibration & RL Optimization Headroom", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("GRPO Feasibility Diagnostics: Distributional Rewards Eliminate Dead Gradient Groups", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_grpo_signal_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 4: Human-in-the-Loop Routing Efficiency (Experiment 5)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    rt = summary["human_routing"][qwen_key]
    budgets = [b * 100 for b in rt["budgets"]]
    style_map = {
        "random": ("Random Query", "#7f7f7f", "--"),
        "self_reported_review": ("Judge Self-Review Flag", "#ff7f0e", "-."),
        "predictive_entropy": ("Predictive Entropy H(p)", "#1f77b4", "-"),
        "epistemic_rollout_jsd": ("Epistemic Rollout JSD", "#9467bd", "-"),
        "oracle_brier_gain": ("Oracle Query Routing", "#2ca02c", ":"),
    }
    for pol, (lbl, col, ls) in style_map.items():
        if pol not in rt["policies"]:
            continue
        axes[0].plot(budgets, rt["policies"][pol]["brier_empirical"], label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8)
        axes[1].plot(budgets, rt["policies"][pol]["utility_lambda_005"], label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8)
    axes[0].set_xlabel("Human Query Budget (% of examples queried)")
    axes[0].set_ylabel("Empirical Brier Score (↓)")
    axes[0].set_title("Distributional Error vs Human Query Cost (Qwen3)", fontweight="bold")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_xlabel("Human Query Budget (% of examples queried)")
    axes[1].set_ylabel("Cost-Sensitive Utility R = (1 - Brier/2) - 0.05·q (↑)")
    axes[1].set_title("Net Human-in-the-Loop Utility (λ = 0.05)", fontweight="bold")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.suptitle("Experiment 5: Simulated Human-in-the-Loop Routing (m=2 Disjoint Human Votes per Query)", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_human_routing_curves.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 5: Multilingual Accuracy & Position Consistency Audit
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    langs = ["en", "fr", "hi", "it", "pt"]
    lang_lbls = ["English", "French", "Hindi", "Italian", "Portuguese"]
    models_all = list(summary["position_consistency"].keys())
    x = np.arange(len(langs))
    w = 0.25
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e"]
    for i, m in enumerate(models_all):
        per_l = summary["conditions"][m]["pluralistic_dist"]["per_language_accuracy"]
        vals = [per_l.get(l, 0.0) for l in langs]
        axes[0].bar(x + (i - 1) * w, vals, w, label=SHORT_MODEL[m], color=colors[i], alpha=0.88)
    axes[0].axhline(0.25, color="k", linestyle="--", linewidth=1, label="Random (0.25)")
    axes[0].set_ylim(0, 0.98)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(lang_lbls)
    axes[0].set_ylabel("Individual Top-1 Accuracy (↑)")
    axes[0].set_title("Multilingual Accuracy (Pluralistic Zero-Shot)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="upper right", ncol=2)
    axes[0].grid(axis="y", alpha=0.25)

    xm = np.arange(len(models_all))
    r_pos_vals = [summary["position_consistency"][m]["mean_r_pos"] for m in models_all]
    flip_vals = [summary["position_consistency"][m]["winner_flip_rate"] for m in models_all]
    axes[1].bar(xm - 0.18, r_pos_vals, 0.34, label="Position Consistency R_pos (↑)", color="#1f77b4", alpha=0.88)
    axes[1].bar(xm + 0.18, flip_vals, 0.34, label="Winner Flip Rate (↓)", color="#d62728", alpha=0.85)
    for i in range(len(models_all)):
        axes[1].text(xm[i] - 0.18, r_pos_vals[i] + 0.015, f"{r_pos_vals[i]:.3f}", ha="center", fontsize=8)
        axes[1].text(xm[i] + 0.18, flip_vals[i] + 0.015, f"{flip_vals[i]:.3f}", ha="center", fontsize=8)
    axes[1].set_ylim(0, 1.18)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels([SHORT_MODEL[m] for m in models_all])
    axes[1].set_title("Position-Permutation Stability Audit (Reward 4)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper left", ncol=2)
    axes[1].grid(axis="y", alpha=0.25)

    fig.suptitle("Multilingual Performance & Position-Bias Audit Across Cheap OpenRouter Models", fontsize=11, fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_multilingual_position_audit.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pilot_path = ROOT / "data" / "processed" / "pilot_100.json"
    pred_path = ROOT / "data" / "processed" / "pilot_predictions.json"
    out_summary_path = ROOT / "results" / "pilot_summary.json"
    fig_dir = ROOT / "results" / "figures"

    with open(pilot_path, "r", encoding="utf-8") as f:
        pilot = json.load(f)
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)

    samples = pilot["samples"][: preds["n_samples"]]
    total_pred_cost = sum(
        float(x.get("cost_usd", 0.0))
        for cmap in preds["conditions"].values()
        for plist in cmap.values()
        for x in plist
    ) + sum(
        float(r.get("cost_usd", 0.0))
        for rlist in preds.get("grpo_rollouts", {}).values()
        for rr in rlist
        for r in rr["rollouts"]
    )
    total_pred_calls = sum(
        len(plist) for cmap in preds["conditions"].values() for plist in cmap.values()
    ) + sum(
        len(rr["rollouts"]) for rlist in preds.get("grpo_rollouts", {}).values() for rr in rlist
    )
    summary: Dict[str, Any] = {
        "n_samples": len(samples),
        "total_experiment_cost_usd": round(total_pred_cost, 4),
        "total_experiment_inferences": total_pred_calls,
        "client_stats": preds.get("client_stats", {}),
        "baselines": evaluate_baselines(samples),
        "conditions": {},
        "bootstrap_cis": {},
        "position_consistency": {},
        "grpo_rollouts": {},
        "human_routing": {},
    }

    # 1. Evaluate all model x condition metrics + annotator-clustered bootstrap CIs
    for model, cond_map in preds["conditions"].items():
        summary["conditions"][model] = {}
        summary["bootstrap_cis"][model] = {}
        for cond, pred_list in cond_map.items():
            if cond == "permuted_dist":
                continue
            merged = [merge_sample_and_pred(s, p) for s, p in zip(samples, pred_list)]
            summary["conditions"][model][cond] = evaluate_predictions(merged)

            # Clustered bootstrap CIs (clustered by annotator_id, 1000 resamples)
            ci_acc = clustered_bootstrap_ci(
                merged,
                lambda rs: float(np.mean([1.0 if (r["valid"] and r["pred_choice"] == r["human_choice"]) else 0.0 for r in rs])),
                cluster_key="annotator_id",
            )
            ci_brier_emp = clustered_bootstrap_ci(
                merged,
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
            )
            summary["bootstrap_cis"][model][cond] = {
                "top1_accuracy_95ci": {k: round(v, 4) for k, v in ci_acc.items()},
                "brier_empirical_95ci": {k: round(v, 4) for k, v in ci_brier_emp.items()},
            }

        if "pluralistic_dist" in cond_map and "permuted_dist" in cond_map:
            summary["position_consistency"][model] = analyze_position_consistency(
                samples, cond_map["pluralistic_dist"], cond_map["permuted_dist"]
            )

    # 2. GRPO rollout diagnostics & ensemble calibration
    epistemic_map: Dict[str, List[float]] = {}
    for model, r_recs in preds.get("grpo_rollouts", {}).items():
        r_sum, _ens_recs, ep_jsds = analyze_grpo_rollouts(samples, r_recs)
        summary["grpo_rollouts"][model] = r_sum
        epistemic_map[model] = ep_jsds

    # 3. Human-in-the-loop routing simulation
    for model, cond_map in preds["conditions"].items():
        if "pluralistic_dist" in cond_map:
            summary["human_routing"][model] = simulate_human_routing(
                samples,
                cond_map["pluralistic_dist"],
                epistemic_scores=epistemic_map.get(model),
                m_human_votes_per_query=2,
                prior_strength=2.0,
            )

    out_summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Saved pilot summary -> {out_summary_path}")

    # 4. Generate figures
    if len(samples) >= 20:
        make_figures(summary, fig_dir)
        print(f"Saved publication figures -> {fig_dir}")

    # 5. Print concise executive table
    print("\n=== MAIN EXPERIMENTAL RESULTS TABLE (100-Sample Multilingual Pilot) ===")
    header = f"{'Model / Method':46s} | {'Top1↑':6s} | {'Maj↑':6s} | {'BrierInd↓':9s} | {'BrierEmp↓':9s} | {'JSD↓':6s} | {'ECE↓':6s} | {'WorstL↑':7s}"
    print(header)
    print("-" * len(header))
    for bname, bres in summary["baselines"].items():
        print(
            f"{'[Baseline] ' + bname:46s} | "
            f"{bres['top1_accuracy']:6.4f} | {bres['majority_accuracy']:6.4f} | "
            f"{bres['brier_individual']:9.4f} | {bres['brier_empirical']:9.4f} | "
            f"{bres['jsd_empirical']:6.4f} | {bres['ece']:6.4f} | {bres['worst_group_lang_accuracy']:7.4f}"
        )
    for model, cmap in summary["conditions"].items():
        sm = SHORT_MODEL.get(model, model)
        for cond, res in cmap.items():
            label = f"{sm} :: {cond}"
            print(
                f"{label:46s} | "
                f"{res['top1_accuracy']:6.4f} | {res['majority_accuracy']:6.4f} | "
                f"{res['brier_individual']:9.4f} | {res['brier_empirical']:9.4f} | "
                f"{res['jsd_empirical']:6.4f} | {res['ece']:6.4f} | {res['worst_group_lang_accuracy']:7.4f}"
            )
    for model, gres in summary["grpo_rollouts"].items():
        sm = SHORT_MODEL.get(model, model)
        res = gres["ensemble_metrics"]
        label = f"{sm} :: 4-rollout_ensemble"
        print(
            f"{label:46s} | "
            f"{res['top1_accuracy']:6.4f} | {res['majority_accuracy']:6.4f} | "
            f"{res['brier_individual']:9.4f} | {res['brier_empirical']:9.4f} | "
            f"{res['jsd_empirical']:6.4f} | {res['ece']:6.4f} | {res['worst_group_lang_accuracy']:7.4f}"
        )


if __name__ == "__main__":
    main()
