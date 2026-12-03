"""Evaluation metrics and clustered bootstrap confidence intervals for PluralJudge-RL.

Implements Section 11 metrics:
  - Top-1 individual preference accuracy
  - Majority-vote accuracy (on multi-annotator items)
  - Pairwise preference accuracy (induced from 4-way scores vs observed winner)
  - Brier score (against both individual one-hot and empirical human distribution)
  - Negative log-likelihood (NLL)
  - Normalized Jensen-Shannon divergence (JSD)
  - Expected Calibration Error (ECE)
  - Worst-group accuracy (across languages / countries / disagreement buckets)
  - Macro-average language accuracy
  - Position bias (flip rate + mean L1 shift + mean R_pos)
  - Risk-coverage AUC & cost-sensitive human-routing utility
  - Rationale criterion F1
  - Clustered bootstrap confidence intervals (clustering by annotator_id or prompt_group)
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .rewards import (
    EPS,
    LABELS,
    dist_to_vec,
    normalized_jsd,
    one_hot_dist,
    reward_rationale_alignment,
)


def shannon_entropy_norm(dist: Dict[str, float]) -> float:
    """Normalized Shannon entropy in [0, 1] over 4 choices (base-4 log)."""
    probs = [max(0.0, float(dist[k])) for k in LABELS]
    s = sum(probs)
    if s <= 0:
        return 1.0
    probs = [p / s for p in probs]
    h = -sum(p * math.log(p) for p in probs if p > 1e-12)
    return h / math.log(len(LABELS))


def brier_score(pred_dist: Dict[str, float], target_dist: Dict[str, float]) -> float:
    """Multi-class Brier score in [0, 2]: sum_i (p_i - q_i)^2 (lower is better)."""
    p = dist_to_vec(pred_dist)
    q = dist_to_vec(target_dist)
    return float(sum((a - b) ** 2 for a, b in zip(p, q)))


def nll_score(pred_dist: Dict[str, float], target_dist: Dict[str, float], eps: float = EPS) -> float:
    """Cross-entropy / NLL: -sum_i q_i log(p_i) (lower is better)."""
    p = [max(eps, min(1.0, float(pred_dist[k]))) for k in LABELS]
    s = sum(p)
    p = [v / s for v in p]
    q = dist_to_vec(target_dist)
    return float(-sum(qi * math.log(pi) for pi, qi in zip(p, q)))


def pairwise_accuracy_for_item(pred_dist: Dict[str, float], human_choice: str) -> float:
    """Fraction of the 3 non-selected alternatives ranked strictly below human_choice (ties=0.5)."""
    p_win = float(pred_dist[human_choice])
    wins = 0.0
    for k in LABELS:
        if k == human_choice:
            continue
        p_other = float(pred_dist[k])
        if p_win > p_other + 1e-9:
            wins += 1.0
        elif abs(p_win - p_other) <= 1e-9:
            wins += 0.5
    return wins / (len(LABELS) - 1)


def expected_calibration_error(
    confidences: Sequence[float],
    correctness: Sequence[float],
    n_bins: int = 10,
) -> float:
    """Top-label Expected Calibration Error (ECE)."""
    if not confidences:
        return float("nan")
    conf = np.asarray(confidences, dtype=float)
    corr = np.asarray(correctness, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(corr[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def risk_coverage_auc(
    uncertainties: Sequence[float],
    losses: Sequence[float],
) -> float:
    """Area Under Risk-Coverage Curve (AURC; lower is better).

    Sorts examples from lowest uncertainty (most confident, kept first) to highest uncertainty,
    computing cumulative mean loss at each coverage level c in (0, 1].
    """
    n = len(uncertainties)
    if n == 0:
        return float("nan")
    order = np.argsort(np.asarray(uncertainties, dtype=float))
    sorted_losses = np.asarray(losses, dtype=float)[order]
    cum_risk = np.cumsum(sorted_losses) / np.arange(1, n + 1)
    return float(np.mean(cum_risk))


def clustered_bootstrap_ci(
    records: Sequence[Dict[str, Any]],
    metric_fn: Callable[[Sequence[Dict[str, Any]]], float],
    cluster_key: str = "annotator_id",
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Non-parametric cluster bootstrap CI accounting for repeated annotators/prompts."""
    point = float(metric_fn(records))
    clusters: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        clusters[rec.get(cluster_key, id(rec))].append(rec)
    cluster_list = list(clusters.values())
    m = len(cluster_list)
    if m < 2:
        return {"mean": point, "ci_low": point, "ci_high": point, "n_clusters": m}

    rng = np.random.default_rng(seed)
    vals: List[float] = []
    for _ in range(n_bootstrap):
        idxs = rng.integers(0, m, size=m)
        sample: List[Dict[str, Any]] = []
        for idx in idxs:
            sample.extend(cluster_list[idx])
        v = float(metric_fn(sample))
        if math.isfinite(v):
            vals.append(v)

    if not vals:
        return {"mean": point, "ci_low": float("nan"), "ci_high": float("nan"), "n_clusters": m}
    lo = float(np.percentile(vals, 100 * (alpha / 2)))
    hi = float(np.percentile(vals, 100 * (1 - alpha / 2)))
    return {"mean": point, "ci_low": lo, "ci_high": hi, "n_clusters": m}


def evaluate_predictions(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute the full PluralJudge-RL metric suite over a list of evaluated items.

    Each record should contain:
      - valid: bool
      - pred_choice: Optional[str]
      - pred_dist: Optional[Dict[str, float]]  (if None, falls back to one-hot of pred_choice)
      - human_choice: str
      - empirical_dist: Optional[Dict[str, float]]  (for multi-annotator items)
      - language: str
      - disagreement_bucket: Optional[str]
      - reasoning: Optional[str]
      - human_feedback: Optional[str]
      - annotator_id: Any
      - prompt_group_id: Any
    """
    n_total = len(records)
    if n_total == 0:
        return {}

    valid_recs = [r for r in records if r.get("valid", False)]
    valid_rate = len(valid_recs) / n_total

    # For invalid predictions, assign uniform distribution (0.25 each) and wrong choice so
    # models cannot game accuracy by outputting invalid JSON on hard examples.
    top1_hits: List[float] = []
    maj_hits: List[float] = []
    pw_accs: List[float] = []
    briers_ind: List[float] = []
    nlls_ind: List[float] = []
    briers_emp: List[float] = []
    nlls_emp: List[float] = []
    jsds_emp: List[float] = []
    confs: List[float] = []
    uncerts: List[float] = []
    rationale_f1s: List[float] = []

    by_lang: Dict[str, List[float]] = defaultdict(list)
    by_disagree_brier: Dict[str, List[float]] = defaultdict(list)
    by_disagree_jsd: Dict[str, List[float]] = defaultdict(list)
    by_disagree_acc: Dict[str, List[float]] = defaultdict(list)

    for r in records:
        hc = r["human_choice"]
        emp = r.get("empirical_dist")
        if r.get("valid", False):
            p_choice = r["pred_choice"]
            p_dist = r.get("pred_dist") or one_hot_dist(p_choice)
        else:
            p_choice = None
            p_dist = {k: 0.25 for k in LABELS}

        hit = 1.0 if p_choice == hc else 0.0
        top1_hits.append(hit)
        pw_accs.append(pairwise_accuracy_for_item(p_dist, hc))
        b_ind = brier_score(p_dist, one_hot_dist(hc))
        n_ind = nll_score(p_dist, one_hot_dist(hc))
        briers_ind.append(b_ind)
        nlls_ind.append(n_ind)

        conf = max(p_dist.values())
        confs.append(conf)
        uncerts.append(shannon_entropy_norm(p_dist))

        lang = r.get("language", "unknown")
        by_lang[lang].append(hit)

        if emp is not None:
            maj_lbl = max(LABELS, key=lambda k: emp[k])
            maj_hits.append(1.0 if p_choice == maj_lbl else 0.0)
            b_emp = brier_score(p_dist, emp)
            n_emp = nll_score(p_dist, emp)
            j_emp = normalized_jsd(p_dist, emp)
            briers_emp.append(b_emp)
            nlls_emp.append(n_emp)
            jsds_emp.append(j_emp)

            bucket = r.get("disagreement_bucket")
            if bucket:
                by_disagree_brier[bucket].append(b_emp)
                by_disagree_jsd[bucket].append(j_emp)
                by_disagree_acc[bucket].append(hit)

        f1 = reward_rationale_alignment(
            r.get("reasoning", ""),
            r.get("human_feedback"),
            r.get("reason_categories"),
        )
        if f1 is not None:
            rationale_f1s.append(f1)

    lang_accs = {k: float(np.mean(v)) for k, v in sorted(by_lang.items())}
    macro_lang_acc = float(np.mean(list(lang_accs.values()))) if lang_accs else float("nan")
    worst_lang_acc = float(min(lang_accs.values())) if lang_accs else float("nan")

    # Risk-coverage AUC using 1 - hit (0-1 error) and individual Brier as losses
    aurc_error = risk_coverage_auc(uncerts, [1.0 - h for h in top1_hits])
    aurc_brier = risk_coverage_auc(uncerts, briers_ind)

    out: Dict[str, Any] = {
        "n_samples": n_total,
        "valid_json_rate": round(valid_rate, 4),
        "top1_accuracy": round(float(np.mean(top1_hits)), 4),
        "pairwise_accuracy": round(float(np.mean(pw_accs)), 4),
        "brier_individual": round(float(np.mean(briers_ind)), 4),
        "nll_individual": round(float(np.mean(nlls_ind)), 4),
        "ece": round(expected_calibration_error(confs, top1_hits), 4),
        "macro_lang_accuracy": round(macro_lang_acc, 4),
        "worst_group_lang_accuracy": round(worst_lang_acc, 4),
        "per_language_accuracy": {k: round(v, 4) for k, v in lang_accs.items()},
        "aurc_error": round(aurc_error, 4),
        "aurc_brier": round(aurc_brier, 4),
        "mean_pred_entropy": round(float(np.mean(uncerts)), 4),
    }

    if briers_emp:
        out.update(
            {
                "n_distributional_items": len(briers_emp),
                "majority_accuracy": round(float(np.mean(maj_hits)), 4),
                "brier_empirical": round(float(np.mean(briers_emp)), 4),
                "nll_empirical": round(float(np.mean(nlls_emp)), 4),
                "jsd_empirical": round(float(np.mean(jsds_emp)), 4),
                "by_disagreement_bucket": {
                    b: {
                        "n": len(by_disagree_brier[b]),
                        "brier_empirical": round(float(np.mean(by_disagree_brier[b])), 4),
                        "jsd_empirical": round(float(np.mean(by_disagree_jsd[b])), 4),
                        "top1_accuracy": round(float(np.mean(by_disagree_acc[b])), 4),
                    }
                    for b in sorted(by_disagree_brier.keys())
                },
            }
        )

    if rationale_f1s:
        out["rationale_f1"] = round(float(np.mean(rationale_f1s)), 4)
        out["n_rationale_items"] = len(rationale_f1s)

    return out
