#!/usr/bin/env python3
"""Unit tests for PluralJudge-RL reward math, JSON parsing, permutation invariance, and metrics."""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.grpo_trainer import build_trl_records
from pluraljudge.metrics import (
    brier_score,
    clustered_bootstrap_ci,
    evaluate_predictions,
    expected_calibration_error,
    nll_score,
    pairwise_accuracy_for_item,
    risk_coverage_auc,
    shannon_entropy_norm,
)
from pluraljudge.rewards import (
    compute_grpo_advantages,
    human_alignment_reward_trl,
    normalized_jsd,
    parse_judge_output,
    reward_distributional_brier,
    reward_position_consistency,
    reward_rationale_alignment,
)


def test_parse_and_rewards() -> None:
    raw = """<think>Analyzing responses...</think>
```json
{
  "reasoning": "Response C is clear and collaborative, balancing family values.",
  "preference_distribution": {"A": 0.30, "B": 0.15, "C": 0.45, "D": 0.10},
  "preferred_response": "C",
  "disagreement": "high",
  "recommend_human_review": true,
  "reason_categories": ["clarity", "personal_values"]
}
```"""
    parsed = parse_judge_output(raw, require_distribution=True)
    assert parsed.valid
    assert parsed.preferred_response == "C"
    assert abs(sum(parsed.distribution.values()) - 1.0) < 1e-6
    assert parsed.recommend_human_review is True

    # Perfect match reward = 1.0
    q = {"A": 0.30, "B": 0.15, "C": 0.45, "D": 0.10}
    assert abs(reward_distributional_brier(parsed.distribution, q) - 1.0) < 1e-6
    assert abs(normalized_jsd(parsed.distribution, q)) < 1e-6

    # Worst possible deterministic mismatch: Brier = 2.0, scaled reward = 0.0
    p_a = {"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}
    p_b = {"A": 0.0, "B": 1.0, "C": 0.0, "D": 0.0}
    assert abs(brier_score(p_a, p_b) - 2.0) < 1e-6
    assert abs(reward_distributional_brier(p_a, p_b) - 0.0) < 1e-6
    assert abs(normalized_jsd(p_a, p_b) - 1.0) < 1e-5

    # Position consistency under permutation
    perm = {"A": "C", "B": "A", "C": "D", "D": "B"}
    perm_pred = {"A": 0.45, "B": 0.30, "C": 0.10, "D": 0.15}
    assert abs(reward_position_consistency(q, perm_pred, perm) - 1.0) < 1e-6

    # Invalid JSON gives -1.0 in TRL reward
    trl_r = human_alignment_reward_trl([raw, "not json"], ["C", "A"], [q, None], mode="distributional")
    assert abs(trl_r[0] - 1.0) < 1e-6
    assert trl_r[1] == -1.0


def test_grpo_advantages_and_metrics() -> None:
    adv = compute_grpo_advantages([0.85, 0.35, 0.92, 0.15, 0.72, 0.50, 0.93, 0.28])
    assert abs(sum(adv)) < 1e-6
    assert adv[6] > adv[3]

    assert abs(shannon_entropy_norm({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}) - 1.0) < 1e-6
    assert abs(shannon_entropy_norm({"A": 1.0, "B": 0.0, "C": 0.0, "D": 0.0}) - 0.0) < 1e-6

    f1 = reward_rationale_alignment("Very clear and practical steps", "It was clear and useful")
    assert f1 is not None and f1 > 0.9

    # Risk-coverage AUC: perfect uncertainty ordering should beat reversed ordering
    auc_good = risk_coverage_auc([0.1, 0.2, 0.8, 0.9], [0.0, 0.0, 1.0, 1.0])
    auc_bad = risk_coverage_auc([0.9, 0.8, 0.2, 0.1], [0.0, 0.0, 1.0, 1.0])
    assert auc_good < auc_bad

    # Clustered bootstrap
    recs = [
        {"annotator_id": i // 2, "hit": 1.0 if i % 2 == 0 else 0.0}
        for i in range(20)
    ]
    ci = clustered_bootstrap_ci(recs, lambda rs: sum(r["hit"] for r in rs) / len(rs), n_bootstrap=200)
    assert ci["n_clusters"] == 10 and 0.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 1.0


def test_trl_record_builder() -> None:
    sample = {
        "language": "hi",
        "prompt": "Test prompt",
        "responses": {"A": "r1", "B": "r2", "C": "r3", "D": "r4"},
        "human_choice": "C",
        "empirical_dist": {"A": 0.1, "B": 0.2, "C": 0.6, "D": 0.1},
        "disagreement_bucket": "moderate",
        "annotator_id": 123,
    }
    recs = build_trl_records([sample], include_sft_target=True)
    assert len(recs) == 1
    assert len(recs[0]["messages"]) == 3


if __name__ == "__main__":
    test_parse_and_rewards()
    test_grpo_advantages_and_metrics()
    test_trl_record_builder()
    print("ALL UNIT TESTS PASSED!")
