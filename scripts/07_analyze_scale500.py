#!/usr/bin/env python3
"""Step 7: Statistical analysis, paired clustered bootstrap tests, figures, and report for Scale-500."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.metrics import brier_score, clustered_bootstrap_ci, evaluate_predictions, shannon_entropy_norm
from pluraljudge.rewards import LABELS, one_hot_dist, reward_position_consistency

# Reuse helper functions from 03_analyze_results via clean import-free definitions
SHORT_M = {
    "google/gemini-2.5-flash-lite": "Gemini-2.5-Flash-Lite",
    "openai/gpt-4.1-nano": "GPT-4.1-Nano",
    "qwen/qwen3-30b-a3b-instruct-2507": "Qwen3-30B-A3B",
    "mistralai/mistral-small-24b-instruct-2501": "Mistral-Small-24B",
}


def merge(sample: Dict[str, Any], pred: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "sample_idx": sample["sample_idx"],
        "annotator_id": sample["annotator_id"],
        "language": sample["language"],
        "human_choice": sample["human_choice"],
        "human_feedback": sample.get("human_feedback"),
        "empirical_dist": sample["empirical_dist"],
        "disagreement_bucket": sample["disagreement_bucket"],
        "valid": pred["valid"],
        "pred_choice": pred["pred_choice"],
        "pred_dist": pred["pred_dist"],
        "reasoning": pred.get("reasoning", ""),
        "disagreement": pred.get("disagreement"),
        "recommend_human_review": pred.get("recommend_human_review"),
        "reason_categories": pred.get("reason_categories"),
    }


def paired_cluster_bootstrap_delta(
    recs_a: Sequence[Dict[str, Any]],
    recs_b: Sequence[Dict[str, Any]],
    item_score_fn,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired annotator-clustered bootstrap for delta = score(A) - score(B) and two-sided p-value."""
    clusters = defaultdict(list)
    for ra, rb in zip(recs_a, recs_b):
        clusters[ra["annotator_id"]].append(item_score_fn(ra) - item_score_fn(rb))
    clist = list(clusters.values())
    m = len(clist)
    point = float(np.mean([d for grp in clist for d in grp]))
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        idxs = rng.integers(0, m, size=m)
        vals = [d for i in idxs for d in clist[i]]
        deltas.append(float(np.mean(vals)))
    arr = np.array(deltas)
    p_val = float(2.0 * min(np.mean(arr <= 0), np.mean(arr >= 0)))
    return {
        "delta": round(point, 4),
        "ci_low": round(float(np.percentile(arr, 2.5)), 4),
        "ci_high": round(float(np.percentile(arr, 97.5)), 4),
        "p_value": round(p_val, 4),
    }


def simulate_routing(samples: Sequence[Dict[str, Any]], preds: Sequence[Dict[str, Any]], m_votes: int = 2, alpha: float = 2.0) -> Dict[str, Any]:
    rng = np.random.default_rng(2026)
    n = len(samples)
    base_be, q_be, base_ac, q_ac, ents, flags = [], [], [], [], [], []
    for s, p in zip(samples, preds):
        hc, emp = s["human_choice"], s["empirical_dist"]
        pd = p["pred_dist"] if (p["valid"] and p["pred_dist"]) else {k: 0.25 for k in LABELS}
        pc = p["pred_choice"] if p["valid"] else "A"
        base_be.append(brier_score(pd, emp))
        base_ac.append(1.0 if pc == hc else 0.0)
        ents.append(shannon_entropy_norm(pd))
        dmap = {"high": 1.0, "moderate": 0.5, "low": 0.0}
        flags.append((1.0 if p.get("recommend_human_review") else 0.0) + 0.5 * dmap.get(str(p.get("disagreement") or "").lower(), 0.25) + 0.01 * ents[-1])

        others = list(s.get("other_annotator_votes") or [])
        k = min(m_votes, len(others))
        drawn = list(rng.choice(others, size=k, replace=False))
        qc = Counter(drawn)
        pq = {lbl: qc[lbl] / k for lbl in LABELS}
        post = {lbl: (alpha * pd[lbl] + k * pq[lbl]) / (alpha + k) for lbl in LABELS}
        q_be.append(brier_score(post, emp))
        q_ac.append(1.0 if max(LABELS, key=lambda lbl: post[lbl]) == hc else 0.0)

    base_be, q_be = np.array(base_be), np.array(q_be)
    base_ac, q_ac = np.array(base_ac), np.array(q_ac)
    budgets = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]

    def _eval(order):
        be_c, ac_c = [], []
        for f in budgets:
            k = int(round(f * n))
            mask = np.zeros(n, dtype=bool)
            if k > 0:
                mask[list(order[:k])] = True
            be_c.append(round(float(np.mean(np.where(mask, q_be, base_be))), 4))
            ac_c.append(round(float(np.mean(np.where(mask, q_ac, base_ac))), 4))
        return {"brier_empirical": be_c, "top1_accuracy": ac_c}

    rand_runs = [_eval(rng.permutation(n)) for _ in range(40)]
    rand_avg = {
        k: [round(float(np.mean([r[k][i] for r in rand_runs])), 4) for i in range(len(budgets))]
        for k in ("brier_empirical", "top1_accuracy")
    }
    return {
        "budgets": budgets,
        "policies": {
            "random": rand_avg,
            "predictive_entropy": _eval(np.argsort(-np.array(ents))),
            "self_reported_review": _eval(np.argsort(-np.array(flags))),
            "oracle_brier_gain": _eval(np.argsort(-(base_be - q_be))),
        },
    }


def make_figures(summary: Dict[str, Any], fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 160})
    models = list(summary["conditions"].keys())
    colors = ["#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]

    # Fig 1: Majority vs Pluralistic across all 4 models (Empirical Brier + JSD + ECE)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    x = np.arange(len(models))
    w = 0.34
    for ax, metric, title in [
        (axes[0], "brier_empirical", "Empirical Brier Score (↓)"),
        (axes[1], "jsd_empirical", "Normalized JSD (↓)"),
        (axes[2], "ece", "Expected Calibration Error (↓)"),
    ]:
        v_maj = [summary["conditions"][m]["majority_binary"][metric] for m in models]
        v_plu = [summary["conditions"][m]["pluralistic_dist"][metric] for m in models]
        b1 = ax.bar(x - w / 2, v_maj, w, label="Majority Binary Judge", color="#d62728", alpha=0.85)
        b2 = ax.bar(x + w / 2, v_plu, w, label="Pluralistic Dist Judge (v2)", color="#1f77b4", alpha=0.88)
        if metric in summary["baselines"]["oracle_majority_one_hot"]:
            ov = summary["baselines"]["oracle_majority_one_hot"][metric]
            ax.axhline(ov, color="k", linestyle="--", linewidth=1.2, label=f"100%-Acc Majority Oracle ({ov:.3f})")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.3f}", ha="center", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_M[m] for m in models], rotation=12, ha="right")
        ax.set_title(title, fontweight="bold")
        ax.set_ylim(0, max(v_maj + v_plu) * 1.24)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle("Scale-500 (Position-Debiased): Pluralistic Distributional Judges Beat Deterministic Majority Oracle Across All 4 Models", fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "scale500_fig1_main_calibration.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Disagreement regimes across all 4 models (Pluralistic vs Majority)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    buckets = ["low", "moderate", "high"]
    xb = np.arange(3)
    w = 0.18
    for i, m in enumerate(models):
        b_plu = [summary["conditions"][m]["pluralistic_dist"]["by_disagreement_bucket"][b]["brier_empirical"] for b in buckets]
        j_plu = [summary["conditions"][m]["pluralistic_dist"]["by_disagreement_bucket"][b]["jsd_empirical"] for b in buckets]
        axes[0].bar(xb + (i - 1.5) * w, b_plu, w, label=f"{SHORT_M[m]} (Plural)", color=colors[i], alpha=0.88)
        axes[1].bar(xb + (i - 1.5) * w, j_plu, w, label=f"{SHORT_M[m]} (Plural)", color=colors[i], alpha=0.88)
    # Overlay mean Majority Binary line
    maj_b = [float(np.mean([summary["conditions"][m]["majority_binary"]["by_disagreement_bucket"][b]["brier_empirical"] for m in models])) for b in buckets]
    maj_j = [float(np.mean([summary["conditions"][m]["majority_binary"]["by_disagreement_bucket"][b]["jsd_empirical"] for m in models])) for b in buckets]
    axes[0].plot(xb, maj_b, "r--o", linewidth=2, label="Mean Majority Binary (4 models)")
    axes[1].plot(xb, maj_j, "r--o", linewidth=2, label="Mean Majority Binary (4 models)")
    for ax, ttl, yl in [
        (axes[0], "Empirical Brier by Disagreement Regime (↓)", "Brier Score"),
        (axes[1], "Normalized JSD by Disagreement Regime (↓)", "JSD"),
    ]:
        ax.set_xticks(xb)
        ax.set_xticklabels(["Low (n=144)\nH < 0.35", "Moderate (n=176)\n0.35–0.70", "High (n=180)\nH ≥ 0.70"])
        ax.set_title(ttl, fontweight="bold")
        ax.set_ylabel(yl)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylim(0, max(maj_b) * 1.18)
    axes[1].set_ylim(0, max(maj_j) * 1.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=5, fontsize=7.8)
    fig.suptitle("Scale-500 Experiment 2: Distributional Gain Scales Dramatically With Human Disagreement", fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(fig_dir / "scale500_fig2_disagreement_regimes.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 3: Multilingual Accuracy (100/lang) & Position-Swap Audit (N=200)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    langs = ["en", "fr", "hi", "it", "pt"]
    xl = np.arange(5)
    w = 0.19
    for i, m in enumerate(models):
        vals = [summary["conditions"][m]["pluralistic_dist"]["per_language_accuracy"][l] for l in langs]
        axes[0].bar(xl + (i - 1.5) * w, vals, w, label=SHORT_M[m], color=colors[i], alpha=0.88)
    axes[0].axhline(0.25, color="k", linestyle="--", linewidth=1, label="Random (0.25)")
    axes[0].set_xticks(xl)
    axes[0].set_xticklabels(["English\n(n=100)", "French\n(n=100)", "Hindi\n(n=100)", "Italian\n(n=100)", "Portuguese\n(n=100)"])
    axes[0].set_ylim(0, 0.92)
    axes[0].set_ylabel("Individual Top-1 Accuracy (↑)")
    axes[0].set_title("Multilingual Accuracy (Position-Debiased, N=500)", fontweight="bold")
    axes[0].legend(fontsize=7.5, ncol=2, loc="upper right")
    axes[0].grid(axis="y", alpha=0.25)

    if summary["position_consistency"]:
        xm = np.arange(len(models))
        rp = [summary["position_consistency"][m]["mean_r_pos"] for m in models]
        fl = [summary["position_consistency"][m]["winner_flip_rate"] for m in models]
        axes[1].bar(xm - 0.18, rp, 0.34, label="Position Consistency R_pos (↑)", color="#1f77b4", alpha=0.88)
        axes[1].bar(xm + 0.18, fl, 0.34, label="Winner Flip Rate (↓)", color="#d62728", alpha=0.85)
        for i in range(len(models)):
            axes[1].text(xm[i] - 0.18, rp[i] + 0.015, f"{rp[i]:.3f}", ha="center", fontsize=8)
            axes[1].text(xm[i] + 0.18, fl[i] + 0.015, f"{fl[i]:.3f}", ha="center", fontsize=8)
        axes[1].set_ylim(0, 1.15)
        axes[1].set_xticks(xm)
        axes[1].set_xticklabels([SHORT_M[m] for m in models], rotation=12, ha="right")
        axes[1].set_title("Position-Swap Stability Audit (N=200)", fontweight="bold")
        axes[1].legend(fontsize=8, loc="upper left", ncol=2)
        axes[1].grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "scale500_fig3_multilingual_position.png", bbox_inches="tight")
    plt.close(fig)

    # Fig 4: Personalization (N=500) + Human-in-the-Loop Routing (N=500)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3))
    pers_models = [m for m in models if "behavioral_cond" in summary["conditions"][m]]
    if pers_models:
        conds = ["pluralistic_dist", "demographic_cond", "behavioral_cond"]
        clbls = ["Zero-Shot\nPluralistic", "Demographic\nConditioning", "Behavioral\n(k=3 History)"]
        xp = np.arange(3)
        w = 0.34
        for i, m in enumerate(pers_models):
            vals = [summary["conditions"][m][c]["top1_accuracy"] for c in conds]
            bars = axes[0].bar(xp + (i - 0.5) * w, vals, w, label=SHORT_M[m], color=colors[i], alpha=0.88)
            for bar in bars:
                h = bar.get_height()
                axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.006, f"{h:.3f}", ha="center", fontsize=8)
        axes[0].set_xticks(xp)
        axes[0].set_xticklabels(clbls)
        axes[0].set_ylim(0, 0.80)
        axes[0].set_ylabel("Individual Top-1 Accuracy (↑)")
        axes[0].set_title("Experiment 3: Personalization Ablation (N=500)", fontweight="bold")
        axes[0].legend(fontsize=8, loc="lower left")
        axes[0].grid(axis="y", alpha=0.25)

    best_m = "google/gemini-2.5-flash-lite"
    rt = summary["human_routing"][best_m]
    buds = [b * 100 for b in rt["budgets"]]
    for pol, lbl, col, ls in [
        ("random", "Random Query", "#7f7f7f", "--"),
        ("self_reported_review", "Judge Self-Review Flag", "#ff7f0e", "-."),
        ("predictive_entropy", "Predictive Entropy H(p)", "#1f77b4", "-"),
        ("oracle_brier_gain", "Oracle Query Routing", "#2ca02c", ":"),
    ]:
        axes[1].plot(buds, rt["policies"][pol]["brier_empirical"], label=lbl, color=col, linestyle=ls, marker="o", markersize=4, linewidth=1.8)
    axes[1].set_xlabel("Human Query Budget (% of 500 items queried)")
    axes[1].set_ylabel("Empirical Brier Score (↓)")
    axes[1].set_title(f"Experiment 5: Human Routing ({SHORT_M[best_m]}, N=500)", fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    plt.tight_layout()
    fig.savefig(fig_dir / "scale500_fig4_personalization_routing.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data = json.load(open(ROOT / "data" / "processed" / "scale_500.json", encoding="utf-8"))
    preds = json.load(open(ROOT / "data" / "processed" / "scale500_predictions.json", encoding="utf-8"))
    samples = data["samples"]
    perm_samples = [s for i, s in enumerate(samples) if (i % 100) < 40]
    perm_idx_set = {s["sample_idx"] for s in perm_samples}

    tot_cost = sum(
        float(x.get("cost_usd", 0.0))
        for cmap in preds["conditions"].values()
        for plist in cmap.values()
        for x in plist
    )
    tot_calls = sum(len(plist) for cmap in preds["conditions"].values() for plist in cmap.values())

    # Baselines
    uni_recs = [{**s, "valid": True, "pred_choice": "A", "pred_dist": {k: 0.25 for k in LABELS}} for s in samples]
    maj_or = []
    dist_or = []
    for s in samples:
        ml = max(LABELS, key=lambda k: s["empirical_dist"][k])
        maj_or.append({**s, "valid": True, "pred_choice": ml, "pred_dist": one_hot_dist(ml)})
        dist_or.append({**s, "valid": True, "pred_choice": ml, "pred_dist": s["empirical_dist"]})

    summary: Dict[str, Any] = {
        "n_samples": len(samples),
        "total_scale500_cost_usd": round(tot_cost, 4),
        "total_scale500_inferences": tot_calls,
        "dataset_summary": data["summary"],
        "baselines": {
            "uniform_random": evaluate_predictions(uni_recs),
            "oracle_majority_one_hot": evaluate_predictions(maj_or),
            "oracle_population_dist": evaluate_predictions(dist_or),
        },
        "conditions": {},
        "bootstrap_cis": {},
        "paired_tests": {},
        "position_consistency": {},
        "human_routing": {},
    }

    merged_cache: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    for m, cmap in preds["conditions"].items():
        summary["conditions"][m] = {}
        summary["bootstrap_cis"][m] = {}
        merged_cache[m] = {}
        for cond, plist in cmap.items():
            if cond == "permuted_dist":
                continue
            merged = [merge(s, p) for s, p in zip(samples, plist)]
            merged_cache[m][cond] = merged
            summary["conditions"][m][cond] = evaluate_predictions(merged)
            ci_acc = clustered_bootstrap_ci(
                merged,
                lambda rs: float(np.mean([1.0 if (r["valid"] and r["pred_choice"] == r["human_choice"]) else 0.0 for r in rs])),
                cluster_key="annotator_id",
            )
            ci_be = clustered_bootstrap_ci(
                merged,
                lambda rs: float(np.mean([
                    brier_score((r["pred_dist"] or one_hot_dist(r["pred_choice"])) if r["valid"] else {k: 0.25 for k in LABELS}, r["empirical_dist"])
                    for r in rs
                ])),
                cluster_key="annotator_id",
            )
            summary["bootstrap_cis"][m][cond] = {
                "top1_accuracy_95ci": {k: round(v, 4) for k, v in ci_acc.items()},
                "brier_empirical_95ci": {k: round(v, 4) for k, v in ci_be.items()},
            }

        # Paired test: pluralistic_dist vs majority_binary on Empirical Brier & Individual Brier
        if "pluralistic_dist" in merged_cache[m] and "majority_binary" in merged_cache[m]:
            def _be(r):
                pd = (r["pred_dist"] or one_hot_dist(r["pred_choice"])) if r["valid"] else {k: 0.25 for k in LABELS}
                return brier_score(pd, r["empirical_dist"])
            def _bi(r):
                pd = (r["pred_dist"] or one_hot_dist(r["pred_choice"])) if r["valid"] else {k: 0.25 for k in LABELS}
                return brier_score(pd, one_hot_dist(r["human_choice"]))
            summary["paired_tests"][m] = {
                "plural_minus_majority_brier_emp": paired_cluster_bootstrap_delta(merged_cache[m]["pluralistic_dist"], merged_cache[m]["majority_binary"], _be),
                "plural_minus_majority_brier_ind": paired_cluster_bootstrap_delta(merged_cache[m]["pluralistic_dist"], merged_cache[m]["majority_binary"], _bi),
            }
            if "behavioral_cond" in merged_cache[m] and "demographic_cond" in merged_cache[m]:
                def _acc(r):
                    return 1.0 if (r["valid"] and r["pred_choice"] == r["human_choice"]) else 0.0
                summary["paired_tests"][m]["behavioral_minus_demographic_acc"] = paired_cluster_bootstrap_delta(
                    merged_cache[m]["behavioral_cond"], merged_cache[m]["demographic_cond"], _acc
                )
                summary["paired_tests"][m]["behavioral_minus_zeroshot_acc"] = paired_cluster_bootstrap_delta(
                    merged_cache[m]["behavioral_cond"], merged_cache[m]["pluralistic_dist"], _acc
                )

        # Position consistency audit on the N=200 subset
        if "permuted_dist" in cmap and "pluralistic_dist" in cmap:
            orig_sub = [p for p in cmap["pluralistic_dist"] if p["sample_idx"] in perm_idx_set]
            perm_sub = cmap["permuted_dist"]
            rpos, flips = [], []
            for s, po, pp in zip(perm_samples, orig_sub, perm_sub):
                if not (po["valid"] and pp["valid"] and po["pred_dist"] and pp["pred_dist"]):
                    continue
                rpos.append(reward_position_consistency(po["pred_dist"], pp["pred_dist"], s["perm_new_to_orig"]))
                flips.append(0.0 if s["perm_new_to_orig"].get(pp["pred_choice"]) == po["pred_choice"] else 1.0)
            summary["position_consistency"][m] = {
                "n_valid_pairs": len(rpos),
                "mean_r_pos": round(float(np.mean(rpos)), 4),
                "winner_flip_rate": round(float(np.mean(flips)), 4),
            }

        if "pluralistic_dist" in cmap:
            summary["human_routing"][m] = simulate_routing(samples, cmap["pluralistic_dist"])

    out_json = ROOT / "results" / "scale500_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    make_figures(summary, ROOT / "results" / "figures")

    # Print executive table
    print(f"Scale-500 Cost: ${tot_cost:.4f} across {tot_calls:,} inferences -> {out_json}")
    hdr = f"{'Model / Condition':44s} | {'Val':4s} | {'Top1↑':6s} | {'Maj↑':6s} | {'BrInd↓':6s} | {'BrEmp↓':6s} | {'JSD↓':6s} | {'ECE↓':6s} | {'WrstL↑':6s}"
    print("\n" + hdr + "\n" + "-" * len(hdr))
    for bn, r in summary["baselines"].items():
        print(f"{'[Base] ' + bn:44s} | {r['valid_json_rate']:4.2f} | {r['top1_accuracy']:6.4f} | {r['majority_accuracy']:6.4f} | {r['brier_individual']:6.4f} | {r['brier_empirical']:6.4f} | {r['jsd_empirical']:6.4f} | {r['ece']:6.4f} | {r['worst_group_lang_accuracy']:6.4f}")
    for m, cmap in summary["conditions"].items():
        sm = SHORT_M[m]
        for c, r in cmap.items():
            print(f"{sm + ' :: ' + c:44s} | {r['valid_json_rate']:4.2f} | {r['top1_accuracy']:6.4f} | {r['majority_accuracy']:6.4f} | {r['brier_individual']:6.4f} | {r['brier_empirical']:6.4f} | {r['jsd_empirical']:6.4f} | {r['ece']:6.4f} | {r['worst_group_lang_accuracy']:6.4f}")

    print("\n=== PAIRED BOOTSTRAP TESTS ===")
    print(json.dumps(summary["paired_tests"], indent=2))
    print("\n=== POSITION CONSISTENCY (N=200) ===")
    print(json.dumps(summary["position_consistency"], indent=2))


if __name__ == "__main__":
    main()
