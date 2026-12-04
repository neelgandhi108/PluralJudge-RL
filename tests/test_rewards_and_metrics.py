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


def test_rl_posttrain_suite() -> None:
    import json
    from pluraljudge.rl_posttrain import (
        build_bt_messages,
        build_v2_messages,
        compute_grpo_batch_rewards_and_advantages,
        make_dpo_pair_json,
        permute_target_dist,
        reward_personalize_single_vote,
    )

    sample = {
        "language": "hi",
        "prompt": "Career advice prompt",
        "responses": {"A": "Resp A", "B": "Resp B", "C": "Resp C", "D": "Resp D"},
        "human_choice": "C",
        "human_feedback": "Clear and balanced",
        "empirical_dist": {"A": 0.10, "B": 0.20, "C": 0.60, "D": 0.10},
        "disagreement_bucket": "moderate",
        "perm_new_to_orig": {"A": "C", "B": "A", "C": "D", "D": "B"},
        "demographics": {"annotator_country": "IN", "annotator_age": "25-34"},
        "support_examples": [
            {
                "prompt": "Old Q",
                "chosen_response": "Short answer",
                "rejected_response_sample": "Long rambling answer",
                "human_feedback": "Prefers concise replies",
            }
        ],
    }

    # 1. All v2 prompts must be strictly anchor-free (no literal "0.25")
    for cond in (
        "majority_binary",
        "pluralistic_dist",
        "permuted_dist",
        "demographic_cond",
        "behavioral_cond",
        "soft_logit",
        "soft_logit_permuted",
        "soft_logit_behavioral",
    ):
        msgs = build_v2_messages(sample, cond)
        assert len(msgs) == 2
        assert '"0.25"' not in msgs[0]["content"] and "0.25" not in msgs[0]["content"]

    # 2. BT messages permutation consistency
    bt_orig_c = build_bt_messages(sample, "C", permuted=False)
    bt_perm_a = build_bt_messages(sample, "A", permuted=True)  # perm maps A -> C
    assert bt_orig_c[2]["content"] == bt_perm_a[2]["content"] == "Resp C"

    # 3. DPO length-matched pair parses cleanly
    ch_s, rj_s = make_dpo_pair_json(sample)
    pch = parse_judge_output(ch_s, require_distribution=True)
    prj = parse_judge_output(rj_s, require_distribution=True)
    assert pch.valid and prj.valid
    assert pch.preferred_response == "C"
    assert prj.preferred_response != "C"
    assert pch.reasoning == prj.reasoning

    # 4. Empirical check of Proposition 1: single-vote proper scoring rule maximized at true p*
    p_star = {"A": 0.15, "B": 0.25, "C": 0.50, "D": 0.10}
    p_sharp = {"A": 0.05, "B": 0.05, "C": 0.85, "D": 0.05}
    p_flat = {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25}
    ev_star = sum(p_star[y] * reward_personalize_single_vote(p_star, y) for y in p_star)
    ev_sharp = sum(p_star[y] * reward_personalize_single_vote(p_sharp, y) for y in p_star)
    ev_flat = sum(p_star[y] * reward_personalize_single_vote(p_flat, y) for y in p_star)
    assert ev_star > ev_sharp and ev_star > ev_flat

    # 5. Binary dead group vs Distributional active group (Proposition 2)
    j1 = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.1, "B": 0.2, "C": 0.6, "D": 0.1}, "preferred_response": "C"})
    j2 = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.15, "B": 0.15, "C": 0.55, "D": 0.15}, "preferred_response": "C"})
    j3 = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.05, "B": 0.05, "C": 0.85, "D": 0.05}, "preferred_response": "C"})
    j4 = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.2, "B": 0.2, "C": 0.4, "D": 0.2}, "preferred_response": "C"})
    meta = [{"human_choice": "C", "target_dist": sample["empirical_dist"]}]

    _, adv_bin, st_bin = compute_grpo_batch_rewards_and_advantages([j1, j2, j3, j4], meta, "binary", 4)
    _, adv_dist, st_dist = compute_grpo_batch_rewards_and_advantages([j1, j2, j3, j4], meta, "distributional", 4)
    assert st_bin["active_group_rate"] == 0.0 and all(a == 0.0 for a in adv_bin)
    assert st_dist["active_group_rate"] == 1.0 and adv_dist[0] > adv_dist[2]  # j1 matches p_h better than overconfident j3!

    # 6. Paired dist_pos reward: consistent permuted prediction gets higher reward than slot-biased prediction
    perm = sample["perm_new_to_orig"]  # A->C, B->A, C->D, D->B
    perm_target = permute_target_dist(sample["empirical_dist"], perm)
    assert abs(perm_target["A"] - 0.60) < 1e-6 and abs(perm_target["D"] - 0.20) < 1e-6
    j_perm_good = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.60, "B": 0.10, "C": 0.10, "D": 0.20}, "preferred_response": "A"})
    j_perm_bad = json.dumps({"reasoning": "ok", "preference_distribution": {"A": 0.10, "B": 0.10, "C": 0.70, "D": 0.10}, "preferred_response": "C"})
    metas_pos = [
        {"human_choice": "C", "target_dist": sample["empirical_dist"], "perm_new_to_orig": perm, "is_perm": False},
        {"human_choice": "C", "target_dist": perm_target, "perm_new_to_orig": perm, "is_perm": True},
    ]
    r_pos_list, adv_pos, st_pos = compute_grpo_batch_rewards_and_advantages(
        [j1, j3, j_perm_good, j_perm_bad], metas_pos, "dist_pos", 2
    )
    assert r_pos_list[2] > r_pos_list[3]  # good consistent perm > bad inconsistent perm
    assert st_pos["active_group_rate"] == 1.0 and st_pos["mean_r_pos"] > 0.5

    # 7. Personalize mode rewards
    r_pers, adv_pers, st_pers = compute_grpo_batch_rewards_and_advantages([j1, j4, "bad json", j3], meta, "personalize", 4)
    assert r_pers[2] == -1.0 and r_pers[3] > r_pers[0] > r_pers[1]
    assert st_pers["active_group_rate"] == 1.0


if __name__ == "__main__":
    test_parse_and_rewards()
    test_grpo_advantages_and_metrics()
    test_trl_record_builder()
    test_rl_posttrain_suite()
    print("ALL UNIT TESTS PASSED!")
