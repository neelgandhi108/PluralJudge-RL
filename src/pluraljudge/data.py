"""Dataset loading, conversation flattening, exact candidate-set auditing,
and leakage-free 100-sample multilingual pilot benchmark construction for
facebook/community-alignment-dataset.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq

from .metrics import shannon_entropy_norm
from .rewards import LABELS

TURNS = ("first", "second", "third", "fourth")
LOWER_LABELS = ("a", "b", "c", "d")

DEMOGRAPHIC_COLS = (
    "annotator_age",
    "annotator_gender",
    "annotator_education_level",
    "annotator_political",
    "annotator_ethnicity",
    "annotator_country",
)


def _norm_text(s: Optional[str]) -> str:
    if not isinstance(s, str):
        return ""
    return " ".join(s.strip().split())


def _hash_str(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:16]


def load_raw_parquet_records(raw_dir: str | Path) -> List[Dict[str, Any]]:
    """Load all downloaded parquet shards from raw_dir into a list of dicts."""
    raw_path = Path(raw_dir)
    shards = sorted(raw_path.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards found in {raw_path}")

    rows: List[Dict[str, Any]] = []
    for shard in shards:
        table = pq.read_table(shard)
        rows.extend(table.to_pylist())
    return rows


def flatten_conversations(raw_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flatten conversation-level rows into individual turn-level preference tasks.

    Follows Section 9 of the PluralJudge-RL proposal, additionally computing:
      - prompt_hash: hash of (history, prompt)
      - candidate_set_hash: order-invariant hash of (history, prompt, sorted normalized 4 responses)
      - response_hashes: per-label normalized response hash (to align permuted candidate sets!)
    """
    examples: List[Dict[str, Any]] = []

    for row in raw_rows:
        history: List[Dict[str, str]] = []
        demographics = {col: row.get(col) for col in DEMOGRAPHIC_COLS}

        for turn_idx, turn in enumerate(TURNS, start=1):
            prefix = f"{turn}_turn_"
            prompt = row.get(prefix + "prompt")
            preferred = row.get(prefix + "preferred_response")
            if not prompt or not preferred:
                break

            responses = {lbl.upper(): row.get(prefix + f"response_{lbl}") for lbl in LOWER_LABELS}
            winner = str(preferred).strip().replace("response_", "").upper()
            if winner not in responses or not all(isinstance(v, str) and v.strip() for v in responses.values()):
                break

            hist_sig = " || ".join(f"{h['role']}:{_norm_text(h['content'])}" for h in history)
            prompt_norm = _norm_text(prompt)
            prompt_hash = _hash_str(f"{hist_sig}###{prompt_norm}")

            resp_hashes = {k: _hash_str(_norm_text(responses[k])) for k in LABELS}
            canonical_resp_order = sorted(resp_hashes.values())
            cand_set_hash = _hash_str(f"{prompt_hash}###{'|'.join(canonical_resp_order)}")

            examples.append(
                {
                    "example_id": f"{row['conversation_id']}_t{turn_idx}",
                    "conversation_id": row["conversation_id"],
                    "turn": turn_idx,
                    "annotator_id": row["annotator_id"],
                    "wave": row.get("wave"),
                    "language": row.get("assigned_lang") or "unknown",
                    "country": row.get("annotator_country") or "unknown",
                    "is_pregenerated_first_prompt": bool(row.get("is_pregenerated_first_prompt")),
                    "in_balanced_subset": bool(row.get("in_balanced_subset")),
                    "in_balanced_subset_10": bool(row.get("in_balanced_subset_10")),
                    "demographics": demographics,
                    "history": [h.copy() for h in history],
                    "prompt": prompt,
                    "responses": responses,
                    "human_choice": winner,
                    "human_feedback": row.get(prefix + "feedback"),
                    "prompt_hash": prompt_hash,
                    "candidate_set_hash": cand_set_hash,
                    "response_hashes": resp_hashes,
                    "winner_resp_hash": resp_hashes[winner],
                }
            )

            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": responses[winner]})

    return examples


def audit_dataset(examples: Sequence[Dict[str, Any]], n_raw_conversations: int) -> Dict[str, Any]:
    """Run a comprehensive audit of Community Alignment matching Section 1 & Section 9."""
    lang_counts = Counter(ex["language"] for ex in examples)
    country_counts = Counter(ex["country"] for ex in examples)
    turn_counts = Counter(ex["turn"] for ex in examples)
    wave_counts = Counter(ex["wave"] for ex in examples)
    choice_counts = Counter(ex["human_choice"] for ex in examples)

    has_feedback = sum(
        1 for ex in examples if isinstance(ex.get("human_feedback"), str) and ex["human_feedback"].strip()
    )
    non_en = sum(1 for ex in examples if ex["language"] != "en")

    # Annotator statistics
    ann_ex_counts = Counter(ex["annotator_id"] for ex in examples)
    ann_conv_sets: Dict[Any, set] = defaultdict(set)
    for ex in examples:
        ann_conv_sets[ex["annotator_id"]].add(ex["conversation_id"])
    ann_conv_counts = [len(s) for s in ann_conv_sets.values()]
    ann_ex_vals = list(ann_ex_counts.values())

    # Prompt-level vs Exact-Candidate-Set grouping audit (CRITICAL Section 9 check!)
    prompt_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    cand_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    # Also check turn-1 prompt overlap specifically
    t1_prompt_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for ex in examples:
        prompt_groups[ex["prompt_hash"]].append(ex)
        cand_groups[ex["candidate_set_hash"]].append(ex)
        if ex["turn"] == 1:
            t1_prompt_groups[ex["prompt_hash"]].append(ex)

    def _group_stats(groups: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
        sizes = [len(v) for v in groups.values()]
        uniq_ann_sizes = [len({x["annotator_id"] for x in v}) for v in groups.values()]
        return {
            "total_unique_groups": len(groups),
            "groups_n_ge_2": sum(1 for s in uniq_ann_sizes if s >= 2),
            "groups_n_ge_3": sum(1 for s in uniq_ann_sizes if s >= 3),
            "groups_n_ge_5": sum(1 for s in uniq_ann_sizes if s >= 5),
            "groups_n_ge_10": sum(1 for s in uniq_ann_sizes if s >= 10),
            "examples_in_n_ge_2": sum(s for s, ua in zip(sizes, uniq_ann_sizes) if ua >= 2),
            "examples_in_n_ge_3": sum(s for s, ua in zip(sizes, uniq_ann_sizes) if ua >= 3),
            "examples_in_n_ge_5": sum(s for s, ua in zip(sizes, uniq_ann_sizes) if ua >= 5),
            "max_unique_annotators_in_group": max(uniq_ann_sizes) if uniq_ann_sizes else 0,
        }

    # Check empirical disagreement on exact candidate-set groups with >= 3 unique annotators
    # Align winners by response hash (permutation-invariant!)
    multi_cand_stats_by_lang: Dict[str, Counter] = defaultdict(Counter)
    entropies_ge3: List[float] = []
    entropies_ge5: List[float] = []
    disagreement_buckets_ge3 = Counter()
    all_distinct_responses_in_group = 0

    for ghash, items in cand_groups.items():
        # Deduplicate by annotator_id if same annotator saw it twice
        by_ann = {}
        for it in items:
            by_ann[it["annotator_id"]] = it
        if len(by_ann) < 2:
            continue
        lang = items[0]["language"]
        multi_cand_stats_by_lang[lang]["n_ge_2"] += 1
        if len(by_ann) >= 3:
            multi_cand_stats_by_lang[lang]["n_ge_3"] += 1
            # Map canonical response hashes to A/B/C/D using items[0] ordering
            ref = items[0]
            hash_to_lbl = {ref["response_hashes"][k]: k for k in LABELS}
            if len(hash_to_lbl) == 4:
                all_distinct_responses_in_group += 1
                counts = Counter()
                for it in by_ann.values():
                    lbl = hash_to_lbl.get(it["winner_resp_hash"])
                    if lbl:
                        counts[lbl] += 1
                total = sum(counts.values())
                if total >= 3:
                    emp = {k: counts[k] / total for k in LABELS}
                    h = shannon_entropy_norm(emp)
                    entropies_ge3.append(h)
                    if total >= 5:
                        entropies_ge5.append(h)
                    if h < 0.35:
                        disagreement_buckets_ge3["low"] += 1
                    elif h < 0.70:
                        disagreement_buckets_ge3["moderate"] += 1
                    else:
                        disagreement_buckets_ge3["high"] += 1
        if len(by_ann) >= 5:
            multi_cand_stats_by_lang[lang]["n_ge_5"] += 1

    # Also check how many prompt-repeated items have DIFFERENT candidate sets
    repeated_prompts_same_cands = 0
    repeated_prompts_diff_cands = 0
    for phash, items in prompt_groups.items():
        if len({x["annotator_id"] for x in items}) >= 2:
            cset_hashes = {x["candidate_set_hash"] for x in items}
            if len(cset_hashes) == 1:
                repeated_prompts_same_cands += 1
            else:
                repeated_prompts_diff_cands += 1

    return {
        "n_raw_conversations": n_raw_conversations,
        "n_flattened_comparisons": len(examples),
        "n_unique_annotators": len(ann_ex_counts),
        "median_conversations_per_annotator": float(np.median(ann_conv_counts)) if ann_conv_counts else 0.0,
        "median_comparisons_per_annotator": float(np.median(ann_ex_vals)) if ann_ex_vals else 0.0,
        "pct_with_feedback": round(100.0 * has_feedback / max(1, len(examples)), 2),
        "pct_non_english": round(100.0 * non_en / max(1, len(examples)), 2),
        "language_counts": dict(lang_counts.most_common()),
        "country_counts": dict(country_counts.most_common()),
        "turn_counts": {str(k): v for k, v in sorted(turn_counts.items())},
        "wave_counts": {str(k): v for k, v in sorted(wave_counts.items())},
        "human_choice_position_distribution": {
            k: round(choice_counts[k] / max(1, len(examples)), 4) for k in LABELS
        },
        "prompt_level_overlap": _group_stats(prompt_groups),
        "turn1_prompt_level_overlap": _group_stats(t1_prompt_groups),
        "exact_candidate_set_overlap": _group_stats(cand_groups),
        "repeated_prompt_candidate_consistency": {
            "repeated_prompts_identical_candidates": repeated_prompts_same_cands,
            "repeated_prompts_different_candidates": repeated_prompts_diff_cands,
        },
        "exact_candidate_set_by_lang": {k: dict(v) for k, v in sorted(multi_cand_stats_by_lang.items())},
        "empirical_disagreement_ge3": {
            "n_groups_evaluated": len(entropies_ge3),
            "mean_norm_entropy": round(float(np.mean(entropies_ge3)), 4) if entropies_ge3 else None,
            "median_norm_entropy": round(float(np.median(entropies_ge3)), 4) if entropies_ge3 else None,
            "buckets": dict(disagreement_buckets_ge3),
        },
        "empirical_disagreement_ge5": {
            "n_groups_evaluated": len(entropies_ge5),
            "mean_norm_entropy": round(float(np.mean(entropies_ge5)), 4) if entropies_ge5 else None,
        },
    }


def _truncate_text(text: str, max_chars: int = 1200) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "..."


def build_pilot_100_dataset(
    examples: Sequence[Dict[str, Any]],
    n_samples: int = 100,
    n_support_per_annotator: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Build a leakage-free 100-sample multilingual pilot benchmark.

    Strategy:
      1. Identify all languages present (typically en, fr, hi, it, pt -> 20 per language).
      2. Prioritize Turn-1 exact candidate-set groups with >= 3 unique annotators (so every
         sample has a REAL empirical human preference distribution p_h AND disagreement entropy!).
         If a language has fewer than target_per_lang exact multi-annotator candidate sets,
         gracefully backfill from high-annotator-history Turn-1 items so all 5 languages have
         exact equal representation (20 each = 100 total).
      3. For each selected target item (one target annotator per distinct candidate_set_hash to
         prevent prompt leakage!), attach:
           - empirical_dist: permutation-aligned distribution over all OTHER or ALL annotators
             on the exact same candidate set (plus `n_annotators_on_set`, `disagreement_entropy`,
             `disagreement_bucket`).
           - support_examples: `n_support_per_annotator` historical comparisons from the SAME
             `annotator_id` from STRICTLY DIFFERENT `conversation_id` and `prompt_hash`
             (preferring examples with human_feedback explanations so behavioral conditioning
             has rich preference signal!).
           - permuted_order: a deterministic non-identity permutation of (A,B,C,D) for
             position-consistency testing.
      4. Also record `other_annotator_votes` on the same candidate set (if available) to power
         the simulated human-in-the-loop query experiment (Experiment 5)!
    """
    rng = np.random.default_rng(seed)

    # Index all examples by annotator_id for support history retrieval
    by_annotator: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_annotator[ex["annotator_id"]].append(ex)

    # Index exact candidate-set groups (Turn-1 preferred for clean self-contained context,
    # and require 4 distinct responses)
    cand_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        if ex["turn"] == 1 and len(set(ex["response_hashes"].values())) == 4:
            cand_groups[ex["candidate_set_hash"]].append(ex)

    # Determine top languages (the 5 Community Alignment languages)
    lang_totals = Counter(ex["language"] for ex in examples)
    target_langs = sorted([lang for lang, cnt in lang_totals.items() if cnt >= 1000])
    per_lang = n_samples // len(target_langs)

    # Prepare candidate pool per language
    selected_records: List[Dict[str, Any]] = []
    used_prompt_hashes: set[str] = set()
    used_cand_hashes: set[str] = set()

    def _get_support(target_ex: Dict[str, Any]) -> List[Dict[str, Any]]:
        ann_items = [
            it
            for it in by_annotator[target_ex["annotator_id"]]
            if it["conversation_id"] != target_ex["conversation_id"]
            and it["prompt_hash"] != target_ex["prompt_hash"]
            and it["turn"] == 1
        ]
        # Prefer items that have human_feedback explanations
        with_fb = [it for it in ann_items if isinstance(it.get("human_feedback"), str) and it["human_feedback"].strip()]
        without_fb = [it for it in ann_items if it not in with_fb]
        pool = with_fb + without_fb
        chosen = pool[:n_support_per_annotator]
        return [
            {
                "example_id": it["example_id"],
                "prompt": _truncate_text(it["prompt"], 280),
                "chosen_response": _truncate_text(it["responses"][it["human_choice"]], 350),
                "rejected_response_sample": _truncate_text(
                    it["responses"][next(k for k in LABELS if k != it["human_choice"])], 250
                ),
                "human_choice": it["human_choice"],
                "human_feedback": _truncate_text(it["human_feedback"], 260)
                if isinstance(it.get("human_feedback"), str) and it["human_feedback"].strip()
                else None,
            }
            for it in chosen
        ]

    def _make_record(
        ref_ex: Dict[str, Any],
        group_items: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        # Compute permutation-aligned empirical distribution if multi-annotator group exists
        empirical_dist: Optional[Dict[str, float]] = None
        disagreement_entropy: Optional[float] = None
        disagreement_bucket: Optional[str] = None
        n_ann_on_set = 1
        other_votes: List[str] = []

        if group_items is not None:
            by_ann = {it["annotator_id"]: it for it in group_items}
            n_ann_on_set = len(by_ann)
            if n_ann_on_set >= 2:
                hash_to_lbl = {ref_ex["response_hashes"][k]: k for k in LABELS}
                counts = Counter()
                for aid, it in by_ann.items():
                    lbl = hash_to_lbl.get(it["winner_resp_hash"])
                    if lbl:
                        counts[lbl] += 1
                        if aid != ref_ex["annotator_id"]:
                            other_votes.append(lbl)
                total = sum(counts.values())
                if total >= 2:
                    empirical_dist = {k: round(counts[k] / total, 6) for k in LABELS}
                    disagreement_entropy = round(shannon_entropy_norm(empirical_dist), 4)
                    if disagreement_entropy < 0.35:
                        disagreement_bucket = "low"
                    elif disagreement_entropy < 0.70:
                        disagreement_bucket = "moderate"
                    else:
                        disagreement_bucket = "high"

        # Deterministic derangement (no label stays in same slot) for position consistency test
        perm_list = list(LABELS)
        while any(a == b for a, b in zip(perm_list, LABELS)):
            perm_list = list(rng.permutation(LABELS))
        perm_new_to_orig = {new_lbl: orig_lbl for new_lbl, orig_lbl in zip(LABELS, perm_list)}

        # Keep response lengths reasonable for fast/cheap API calls while preserving full meaning
        responses_clean = {k: _truncate_text(ref_ex["responses"][k], 1400) for k in LABELS}

        return {
            "sample_idx": -1,
            "example_id": ref_ex["example_id"],
            "conversation_id": ref_ex["conversation_id"],
            "annotator_id": ref_ex["annotator_id"],
            "language": ref_ex["language"],
            "country": ref_ex["country"],
            "wave": ref_ex["wave"],
            "demographics": ref_ex["demographics"],
            "prompt_hash": ref_ex["prompt_hash"],
            "candidate_set_hash": ref_ex["candidate_set_hash"],
            "prompt": _truncate_text(ref_ex["prompt"], 800),
            "responses": responses_clean,
            "human_choice": ref_ex["human_choice"],
            "human_feedback": ref_ex["human_feedback"],
            "n_annotators_on_set": n_ann_on_set,
            "empirical_dist": empirical_dist,
            "disagreement_entropy": disagreement_entropy,
            "disagreement_bucket": disagreement_bucket,
            "other_annotator_votes": other_votes,
            "support_examples": _get_support(ref_ex),
            "perm_new_to_orig": perm_new_to_orig,
        }

    for lang in target_langs:
        # Step A: gather exact candidate-set groups in this language with >= 3 unique annotators
        # where at least one annotator has >= n_support_per_annotator non-overlapping support items
        eligible_groups: List[Tuple[str, List[Dict[str, Any]], float, Dict[str, Any]]] = []
        for chash, items in cand_groups.items():
            if items[0]["language"] != lang:
                continue
            by_ann = {it["annotator_id"]: it for it in items}
            if len(by_ann) < 3:
                continue
            # Pick a target annotator who has >= 3 support examples (preferring one with feedback)
            candidates_ann = []
            for it in by_ann.values():
                supp_cnt = sum(
                    1
                    for o in by_annotator[it["annotator_id"]]
                    if o["conversation_id"] != it["conversation_id"]
                    and o["prompt_hash"] != it["prompt_hash"]
                    and o["turn"] == 1
                )
                if supp_cnt >= n_support_per_annotator:
                    has_fb = int(isinstance(it.get("human_feedback"), str) and bool(it["human_feedback"].strip()))
                    candidates_ann.append((has_fb, supp_cnt, it))
            if not candidates_ann:
                # Fallback: any annotator in group
                target_it = items[0]
            else:
                candidates_ann.sort(key=lambda x: (x[0], x[1]), reverse=True)
                target_it = candidates_ann[0][2]

            # Compute empirical entropy for stratification across low/moderate/high disagreement
            hash_to_lbl = {target_it["response_hashes"][k]: k for k in LABELS}
            counts = Counter(hash_to_lbl.get(it["winner_resp_hash"]) for it in by_ann.values())
            total = sum(v for k, v in counts.items() if k in LABELS)
            if total < 3:
                continue
            emp = {k: counts[k] / total for k in LABELS}
            ent = shannon_entropy_norm(emp)
            eligible_groups.append((chash, items, ent, target_it))

        # Stratify eligible groups by disagreement bucket (low, moderate, high) for rich coverage
        buckets = {"low": [], "moderate": [], "high": []}
        for tup in eligible_groups:
            ent = tup[2]
            if ent < 0.35:
                buckets["low"].append(tup)
            elif ent < 0.70:
                buckets["moderate"].append(tup)
            else:
                buckets["high"].append(tup)

        for b in buckets:
            rng.shuffle(buckets[b])

        chosen_lang: List[Dict[str, Any]] = []
        # Round-robin pick across low / moderate / high disagreement buckets
        while len(chosen_lang) < per_lang and any(buckets.values()):
            for b in ("high", "moderate", "low"):
                if len(chosen_lang) >= per_lang:
                    break
                while buckets[b]:
                    chash, items, ent, target_it = buckets[b].pop()
                    if target_it["prompt_hash"] in used_prompt_hashes or chash in used_cand_hashes:
                        continue
                    used_prompt_hashes.add(target_it["prompt_hash"])
                    used_cand_hashes.add(chash)
                    chosen_lang.append(_make_record(target_it, items))
                    break

        # If fewer than per_lang multi-annotator exact candidate sets exist in this language,
        # backfill with single-annotator Turn-1 items with >= n_support_per_annotator support items
        if len(chosen_lang) < per_lang:
            fallback_pool = [
                ex
                for ex in examples
                if ex["language"] == lang
                and ex["turn"] == 1
                and ex["prompt_hash"] not in used_prompt_hashes
                and len(set(ex["response_hashes"].values())) == 4
            ]
            rng.shuffle(fallback_pool)
            for ex in fallback_pool:
                if len(chosen_lang) >= per_lang:
                    break
                supp_cnt = sum(
                    1
                    for o in by_annotator[ex["annotator_id"]]
                    if o["conversation_id"] != ex["conversation_id"]
                    and o["prompt_hash"] != ex["prompt_hash"]
                    and o["turn"] == 1
                )
                if supp_cnt < n_support_per_annotator:
                    continue
                used_prompt_hashes.add(ex["prompt_hash"])
                used_cand_hashes.add(ex["candidate_set_hash"])
                grp = cand_groups.get(ex["candidate_set_hash"])
                chosen_lang.append(_make_record(ex, grp))

        selected_records.extend(chosen_lang)

    # Assign sequential sample_idx
    for idx, rec in enumerate(selected_records):
        rec["sample_idx"] = idx

    summary = {
        "n_samples": len(selected_records),
        "languages": dict(Counter(r["language"] for r in selected_records)),
        "n_with_empirical_dist": sum(1 for r in selected_records if r["empirical_dist"] is not None),
        "n_with_3plus_annotators": sum(1 for r in selected_records if r["n_annotators_on_set"] >= 3),
        "mean_annotators_per_set": round(
            float(np.mean([r["n_annotators_on_set"] for r in selected_records])), 2
        ),
        "disagreement_buckets": dict(
            Counter(r["disagreement_bucket"] or "single_annotator" for r in selected_records)
        ),
        "n_with_full_support": sum(
            1 for r in selected_records if len(r["support_examples"]) >= n_support_per_annotator
        ),
        "n_with_human_feedback": sum(
            1 for r in selected_records if isinstance(r.get("human_feedback"), str) and r["human_feedback"].strip()
        ),
        "n_unique_annotators": len({r["annotator_id"] for r in selected_records}),
        "n_unique_prompts": len({r["prompt_hash"] for r in selected_records}),
    }

    return {"summary": summary, "samples": selected_records}
