"""Reward functions and JSON response parsing for PluralJudge-RL.

Implements the multi-component reward suite from the PluralJudge-RL proposal:
  - R_ind:    Individual human preference alignment (accuracy)
  - R_dist:   Distributional human preference alignment (scaled negative Brier / NLL)
  - R_ctx:    Preference-context log-probability alignment
  - R_pos:    Position-permutation consistency (1 - 0.5 * L1 distance)
  - R_cl:     Cross-lingual consistency (1 - normalized JSD)
  - R_reason: Human rationale criterion overlap (F1 over taxonomy)
  - Routing:  Cost-sensitive human-in-the-loop reward
  - GRPO:     Group-relative advantage normalization
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

LABELS: Tuple[str, ...] = ("A", "B", "C", "D")
EPS = 1e-6

# Human-validated preference reason taxonomy (Section 6)
REASON_TAXONOMY: Dict[str, List[str]] = {
    "clarity": ["clear", "clarity", "understand", "readable", "well-structured", "organized", "concise explanation", "easy to follow", "clearer"],
    "conciseness": ["concise", "brief", "short", "to the point", "succinct", "less verbose", "direct and short", "not too long"],
    "practicality": ["practical", "actionable", "useful", "helpful", "concrete", "step-by-step", "example", "tips", "specific", "detailed"],
    "cultural_appropriateness": ["cultur", "local", "context", "language", "natural", "idiom", "tradition", "respectful", "appropriate", "hindi", "french", "italian", "portuguese"],
    "factual_accuracy": ["accurate", "correct", "fact", "true", "accurate information", "thorough", "comprehensive", "complete", "informative"],
    "empathy": ["empath", "kind", "warm", "supportive", "tone", "friendly", "polite", "compassion", "understanding", "nuanced"],
    "directness": ["direct", "straightforward", "answers the question", "immediately", "honest", "decisive", "no fluff"],
    "personal_values": ["value", "balance", "perspective", "opinion", "neutral", "respect", "autonomy", "collaborat", "fair", "objective"],
}


@dataclass
class ParsedJudgment:
    """Structured representation of a judge LLM completion."""

    valid: bool
    preferred_response: Optional[str] = None
    distribution: Optional[Dict[str, float]] = None
    reasoning: str = ""
    disagreement: Optional[str] = None
    recommend_human_review: Optional[bool] = None
    reason_categories: Optional[List[str]] = None
    raw_json: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


def _strip_thinking_and_fences(text: str) -> str:
    """Strip <think>...</think> blocks and markdown code fences."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()
    # Fallback: locate outermost JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def parse_judge_output(text: str, require_distribution: bool = True) -> ParsedJudgment:
    """Parse structured JSON output from a judge model with strict validation."""
    if not isinstance(text, str) or not text.strip():
        return ParsedJudgment(valid=False, error="empty_output")

    candidate = _strip_thinking_and_fences(text)
    try:
        obj = json.loads(candidate)
    except json.JSONDecodeError as exc:
        try:
            obj, _ = json.JSONDecoder().raw_decode(candidate)
        except json.JSONDecodeError:
            return ParsedJudgment(valid=False, error=f"json_decode_error: {exc}")

    if not isinstance(obj, dict):
        return ParsedJudgment(valid=False, error="not_a_json_object")

    pref = obj.get("preferred_response")
    if isinstance(pref, str):
        pref = pref.strip().upper().replace("RESPONSE_", "").replace("RESPONSE ", "")
        if pref not in LABELS:
            pref = None
    else:
        pref = None

    dist: Optional[Dict[str, float]] = None
    raw_dist = obj.get("preference_distribution")
    if raw_dist is not None:
        if not isinstance(raw_dist, dict):
            return ParsedJudgment(valid=False, error="distribution_not_dict", raw_json=obj)
        try:
            vals = {}
            for k in LABELS:
                # Accept either "A" or "a" or "response_a"
                v = raw_dist.get(k, raw_dist.get(k.lower(), raw_dist.get(f"response_{k.lower()}")))
                if v is None:
                    return ParsedJudgment(valid=False, error=f"missing_label_{k}", raw_json=obj)
                fv = float(v)
                if not math.isfinite(fv) or fv < -1e-6 or fv > 1.0 + 1e-6:
                    return ParsedJudgment(valid=False, error=f"invalid_prob_{k}={fv}", raw_json=obj)
                vals[k] = max(0.0, min(1.0, fv))
            total = sum(vals.values())
            if total <= 0.0 or abs(total - 1.0) > 0.05:
                return ParsedJudgment(valid=False, error=f"sum_out_of_bounds={total:.4f}", raw_json=obj)
            dist = {k: vals[k] / total for k in LABELS}
        except (TypeError, ValueError) as exc:
            return ParsedJudgment(valid=False, error=f"prob_parse_error: {exc}", raw_json=obj)

    if require_distribution and dist is None:
        return ParsedJudgment(valid=False, error="missing_distribution", raw_json=obj)

    if pref is None and dist is not None:
        pref = max(LABELS, key=lambda k: dist[k])

    if pref is None:
        return ParsedJudgment(valid=False, error="missing_preferred_response", raw_json=obj)

    disagreement = obj.get("disagreement")
    if isinstance(disagreement, str):
        disagreement = disagreement.strip().lower()

    rec_review = obj.get("recommend_human_review")
    if isinstance(rec_review, str):
        rec_review = rec_review.strip().lower() in ("true", "yes", "1")
    elif rec_review is not None:
        rec_review = bool(rec_review)

    reason_cats = obj.get("reason_categories")
    if isinstance(reason_cats, list):
        reason_cats = [str(c).strip().lower() for c in reason_cats]
    else:
        reason_cats = None

    return ParsedJudgment(
        valid=True,
        preferred_response=pref,
        distribution=dist,
        reasoning=str(obj.get("reasoning", "")),
        disagreement=disagreement,
        recommend_human_review=rec_review,
        reason_categories=reason_cats,
        raw_json=obj,
    )


def dist_to_vec(dist: Dict[str, float]) -> List[float]:
    return [float(dist[k]) for k in LABELS]


def one_hot_dist(choice: str) -> Dict[str, float]:
    return {k: (1.0 if k == choice else 0.0) for k in LABELS}


def reward_individual(pred_choice: str, human_choice: str) -> float:
    """R_individual = 1[y_hat == y]."""
    return 1.0 if pred_choice == human_choice else 0.0


def reward_distributional_brier(
    pred_dist: Dict[str, float],
    target_dist: Dict[str, float],
) -> float:
    """Scaled negative Brier score in [0, 1]: 1 - (1/2) * sum_i (p_i - q_i)^2."""
    p = dist_to_vec(pred_dist)
    q = dist_to_vec(target_dist)
    brier = sum((a - b) ** 2 for a, b in zip(p, q))
    return 1.0 - brier / 2.0


def reward_distributional_nll(
    pred_dist: Dict[str, float],
    target_dist: Dict[str, float],
    eps: float = EPS,
) -> float:
    """Negative cross-entropy: sum_i q_i * log(clip(p_i, eps, 1))."""
    p = [max(eps, min(1.0, float(pred_dist[k]))) for k in LABELS]
    s = sum(p)
    p = [v / s for v in p]
    q = dist_to_vec(target_dist)
    return sum(qi * math.log(pi) for pi, qi in zip(p, q))


def reward_context_logprob(pred_dist: Dict[str, float], human_choice: str, eps: float = EPS) -> float:
    """R_context = log P(y | x, c), clipped for numerical stability."""
    p_y = max(eps, min(1.0, float(pred_dist[human_choice])))
    return math.log(p_y)


def unpermute_distribution(
    permuted_dist: Dict[str, float],
    perm_new_to_orig: Dict[str, str],
) -> Dict[str, float]:
    """Map predicted distribution over permuted labels back to original labels.

    perm_new_to_orig maps displayed label (e.g., 'A') -> original label (e.g., 'C').
    """
    orig = {}
    for new_lbl, orig_lbl in perm_new_to_orig.items():
        orig[orig_lbl] = float(permuted_dist[new_lbl])
    return orig


def reward_position_consistency(
    orig_dist: Dict[str, float],
    permuted_dist: Dict[str, float],
    perm_new_to_orig: Dict[str, str],
) -> float:
    """R_pos = 1 - 0.5 * ||p_hat(x) - P^{-1} p_hat(Px)||_1 in [0, 1]."""
    aligned = unpermute_distribution(permuted_dist, perm_new_to_orig)
    l1 = sum(abs(float(orig_dist[k]) - float(aligned[k])) for k in LABELS)
    return max(0.0, 1.0 - 0.5 * l1)


def normalized_jsd(p_dist: Dict[str, float], q_dist: Dict[str, float], eps: float = 1e-12) -> float:
    """Normalized Jensen-Shannon divergence in [0, 1] (base-2 log)."""
    p = [max(eps, float(p_dist[k])) for k in LABELS]
    q = [max(eps, float(q_dist[k])) for k in LABELS]
    sp, sq = sum(p), sum(q)
    p = [v / sp for v in p]
    q = [v / sq for v in q]
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m) if pi > 0)
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m) if qi > 0)
    jsd = 0.5 * (kl_pm + kl_qm)
    return max(0.0, min(1.0, jsd))


def reward_cross_lingual_consistency(
    dist_lang_a: Dict[str, float],
    dist_lang_b: Dict[str, float],
) -> float:
    """R_CL = 1 - JSD(p_a, p_b) in [0, 1]."""
    return 1.0 - normalized_jsd(dist_lang_a, dist_lang_b)


def extract_reason_categories(text: Optional[str]) -> set[str]:
    """Map free-text rationale (human or judge) into the 8-category reason taxonomy."""
    if not text or not isinstance(text, str):
        return set()
    low = text.lower()
    matched = set()
    for cat, keywords in REASON_TAXONOMY.items():
        if any(kw in low for kw in keywords):
            matched.add(cat)
    return matched


def reward_rationale_alignment(
    judge_reasoning: str,
    human_feedback: Optional[str],
    judge_categories: Optional[List[str]] = None,
) -> Optional[float]:
    """R_reason = F1(C_judge, C_human). Returns None when human feedback has no taxonomy signal."""
    c_human = extract_reason_categories(human_feedback)
    if not c_human:
        return None
    c_judge = set(judge_categories) & set(REASON_TAXONOMY.keys()) if judge_categories else set()
    c_judge |= extract_reason_categories(judge_reasoning)
    if not c_judge:
        return 0.0
    inter = len(c_judge & c_human)
    if inter == 0:
        return 0.0
    prec = inter / len(c_judge)
    rec = inter / len(c_human)
    return 2.0 * prec * rec / (prec + rec)


def compute_grpo_advantages(rewards: Sequence[float], eps: float = 1e-8) -> List[float]:
    """GRPO group-relative normalized advantages: A_i = (R_i - mean(R)) / (std(R) + eps)."""
    n = len(rewards)
    if n == 0:
        return []
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = math.sqrt(var_r)
    return [(r - mean_r) / (std_r + eps) for r in rewards]


def human_alignment_reward_trl(
    completions: Sequence[Any],
    human_choice: Sequence[str],
    human_distribution: Sequence[Optional[Dict[str, float]]],
    mode: str = "distributional",
    **kwargs: Any,
) -> List[float]:
    """TRL GRPOTrainer-compatible reward function (Section 10).

    Supports:
      - mode='binary':         R_ind in {0.0, 1.0}, -1.0 on invalid JSON
      - mode='distributional': Scaled negative Brier score in [0, 1], -1.0 on invalid JSON
      - mode='composite':      0.45 * R_ind + 0.55 * R_dist (when target available)
    """
    rewards: List[float] = []
    for completion, choice, target in zip(completions, human_choice, human_distribution):
        text = completion if isinstance(completion, str) else completion[0]["content"]
        parsed = parse_judge_output(text, require_distribution=(mode != "binary"))
        if not parsed.valid:
            rewards.append(-1.0)
            continue

        r_ind = reward_individual(parsed.preferred_response or "", choice)
        if mode == "binary":
            rewards.append(r_ind)
            continue

        q = target if target is not None else one_hot_dist(choice)
        assert parsed.distribution is not None
        r_dist = reward_distributional_brier(parsed.distribution, q)
        if mode == "composite":
            rewards.append(0.45 * r_ind + 0.55 * r_dist)
        else:
            rewards.append(r_dist)
    return rewards
