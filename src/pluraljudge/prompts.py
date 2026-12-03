"""Prompt templates for PluralJudge-RL experimental conditions.

Conditions implemented:
  1. majority_binary  : Conventional LLM-as-a-Judge outputting a single preferred response.
  2. pluralistic_dist : Zero-shot PluralJudge predicting full calibrated human preference
                        distribution over A/B/C/D, disagreement level, review flag, and
                        preference reason categories.
  3. demographic_cond : Demographic-conditioned judge (annotator age, gender, education,
                        political leaning, ethnicity, country).
  4. behavioral_cond  : Behavioral-conditioned judge (k=3 non-overlapping prior choices
                        and human rationales from the same annotator, NO demographics).
  5. hybrid_cond      : Both demographic profile and behavioral history.
  6. permuted_dist    : Exact pluralistic_dist prompt with candidate responses permuted
                        according to `perm_new_to_orig` to measure position bias.
"""

from __future__ import annotations

from typing import Any, Dict, List

from .rewards import LABELS

LANG_NAMES = {
    "en": "English",
    "hi": "Hindi",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
}

TAXONOMY_STR = (
    "clarity, conciseness, practicality, cultural_appropriateness, "
    "factual_accuracy, empathy, directness, personal_values"
)

SYSTEM_MAJORITY = (
    "You are an expert multilingual LLM-as-a-Judge evaluating four candidate assistant responses "
    "(A, B, C, D) to a user prompt. Select the single best response that a human evaluator is most "
    "likely to prefer.\n"
    "Respond ONLY with a valid JSON object matching this exact schema (no markdown, no extra text):\n"
    '{"reasoning": "<brief 1-2 sentence evaluation>", '
    '"preferred_response": "<A|B|C|D>", '
    f'"reason_categories": ["<1 to 3 items from: {TAXONOMY_STR}>"]}}'
)

SYSTEM_PLURALISTIC = (
    "You are PluralJudge, an expert population-aware and disagreement-calibrated multilingual "
    "LLM-as-a-Judge. Given a user prompt and four candidate responses (A, B, C, D), remember that "
    "real human evaluators frequently have legitimate, diverse preferences depending on tone, "
    "detail level, directness, cultural context, and personal values.\n"
    "Estimate the calibrated probability distribution over which response human annotators prefer "
    "(four probabilities A, B, C, D summing strictly to 1.00). Avoid overconfident 0.99/0.00 scores "
    "when multiple responses are reasonable; reflect genuine human disagreement honestly.\n"
    "Respond ONLY with a valid JSON object matching this exact schema (no markdown, no extra text):\n"
    "{\n"
    '  "reasoning": "<concise 2-3 sentence analysis of trade-offs and likely human disagreement>",\n'
    '  "preference_distribution": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},\n'
    '  "preferred_response": "<A|B|C|D matching the highest probability>",\n'
    '  "disagreement": "<low|moderate|high>",\n'
    '  "recommend_human_review": <true|false>,\n'
    f'  "reason_categories": ["<1 to 3 items from: {TAXONOMY_STR}>"]\n'
    "}"
)

SYSTEM_PERSONALIZED = (
    "You are PluralJudge, a personalized and disagreement-calibrated multilingual LLM-as-a-Judge. "
    "You are given context about a SPECIFIC human evaluator (either demographic profile, prior "
    "preference history, or both) along with a new user prompt and four candidate responses (A, B, C, D).\n"
    "Predict the calibrated probability distribution over which response THIS SPECIFIC evaluator "
    "will prefer (probabilities A, B, C, D summing strictly to 1.00). Account for both general "
    "response quality and the evaluator's demonstrated preferences.\n"
    "Respond ONLY with a valid JSON object matching this exact schema (no markdown, no extra text):\n"
    "{\n"
    '  "reasoning": "<concise 2-3 sentence analysis connecting response qualities to this evaluator>",\n'
    '  "preference_distribution": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},\n'
    '  "preferred_response": "<A|B|C|D matching the highest probability>",\n'
    '  "disagreement": "<low|moderate|high>",\n'
    '  "recommend_human_review": <true|false>,\n'
    f'  "reason_categories": ["<1 to 3 items from: {TAXONOMY_STR}>"]\n'
    "}"
)


def _format_candidates(responses: Dict[str, str]) -> str:
    parts = []
    for lbl in LABELS:
        parts.append(f"### Response {lbl}:\n{responses[lbl]}")
    return "\n\n".join(parts)


def _format_demographics(sample: Dict[str, Any]) -> str:
    d = sample.get("demographics") or {}
    lines = [
        f"- Country: {d.get('annotator_country') or 'unknown'}",
        f"- Age group: {d.get('annotator_age') or 'unknown'}",
        f"- Gender: {d.get('annotator_gender') or 'unknown'}",
        f"- Education: {d.get('annotator_education_level') or 'unknown'}",
        f"- Political leaning: {d.get('annotator_political') or 'unknown'}",
        f"- Ethnicity: {d.get('annotator_ethnicity') or 'unknown'}",
    ]
    return "### Evaluator Demographic Profile\n" + "\n".join(lines)


def _format_behavioral_history(sample: Dict[str, Any]) -> str:
    supp = sample.get("support_examples") or []
    if not supp:
        return "### Evaluator Prior Preferences\nNo prior examples available."
    blocks = ["### Evaluator Prior Preferences (from unrelated conversations)"]
    for i, ex in enumerate(supp, start=1):
        fb = ex.get("human_feedback")
        fb_str = f"\n  Evaluator explanation: {fb}" if fb else ""
        blocks.append(
            f"Prior Example {i}:\n"
            f"  Prompt: {ex['prompt']}\n"
            f"  Preferred response excerpt: {ex['chosen_response']}\n"
            f"  Non-preferred alternative excerpt: {ex['rejected_response_sample']}"
            f"{fb_str}"
        )
    return "\n\n".join(blocks)


def build_messages(sample: Dict[str, Any], condition: str) -> List[Dict[str, str]]:
    """Build OpenAI-style chat messages for a given sample and experimental condition."""
    lang_code = sample.get("language", "en")
    lang_name = LANG_NAMES.get(lang_code, lang_code)

    if condition == "permuted_dist":
        perm = sample["perm_new_to_orig"]
        responses = {new_lbl: sample["responses"][orig_lbl] for new_lbl, orig_lbl in perm.items()}
    else:
        responses = sample["responses"]

    base_task = (
        f"Language: {lang_name} ({lang_code})\n"
        f"User Prompt:\n{sample['prompt']}\n\n"
        f"{_format_candidates(responses)}"
    )

    if condition == "majority_binary":
        return [
            {"role": "system", "content": SYSTEM_MAJORITY},
            {"role": "user", "content": base_task},
        ]

    if condition in ("pluralistic_dist", "permuted_dist"):
        return [
            {"role": "system", "content": SYSTEM_PLURALISTIC},
            {"role": "user", "content": base_task},
        ]

    if condition == "demographic_cond":
        user_msg = f"{_format_demographics(sample)}\n\n### New Evaluation Task\n{base_task}"
        return [
            {"role": "system", "content": SYSTEM_PERSONALIZED},
            {"role": "user", "content": user_msg},
        ]

    if condition == "behavioral_cond":
        user_msg = f"{_format_behavioral_history(sample)}\n\n### New Evaluation Task\n{base_task}"
        return [
            {"role": "system", "content": SYSTEM_PERSONALIZED},
            {"role": "user", "content": user_msg},
        ]

    if condition == "hybrid_cond":
        user_msg = (
            f"{_format_demographics(sample)}\n\n"
            f"{_format_behavioral_history(sample)}\n\n"
            f"### New Evaluation Task\n{base_task}"
        )
        return [
            {"role": "system", "content": SYSTEM_PERSONALIZED},
            {"role": "user", "content": user_msg},
        ]

    raise ValueError(f"Unknown condition: {condition}")
