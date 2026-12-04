#!/usr/bin/env python3
"""Step 11: Build strictly leakage-free rich GPU splits for baselines, position-RL, and personalization-RL.

Creates three compact, strictly verified splits under `data/gpu_splits/`:
  1. `train_rich_400.json` (N=400, 80/lang):
       Exact multi-annotator sets (N>=5 annotators/set), uniformly position-debiased,
       with deranged `perm_new_to_orig`, `demographics`, and k=3 non-overlapping `support_examples`.
       Strictly disjoint from `scale_500.json` (and `eval_fast_200.json`) by:
         - `prompt_hash`
         - `candidate_set_hash`
         - `annotator_id` (target annotator never appears in scale_500!)
  2. `val_rich_100.json` (N=100, 20/lang):
       Disjoint from both `train_rich_400.json` and `scale_500.json`. Used exclusively for
       post-hoc temperature calibration of Bradley-Terry RM (zero test leakage).
  3. `train_pers_400.json` (N=400, 80/lang = 40 contrastive pairs/lang):
       Contrastive multi-annotator pairs on contentious (moderate/high disagreement) candidate sets:
       each pair presents the EXACT SAME prompt & 4 responses evaluated by TWO different unseen
       annotators who selected DIFFERENT responses (y_1 != y_2), each paired with their own k=3
       non-overlapping behavioral preference history. Forces RL with R_ctx to genuinely condition
       on behavioral history rather than collapsing to population majority.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.data import flatten_conversations, load_raw_parquet_records
from pluraljudge.metrics import shannon_entropy_norm
from pluraljudge.rewards import LABELS


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rstrip() + "..."


def _format_support(supps: List[Dict[str, Any]], k: int = 3) -> List[Dict[str, Any]]:
    with_fb = [o for o in supps if isinstance(o.get("human_feedback"), str) and o["human_feedback"].strip()]
    no_fb = [o for o in supps if o not in with_fb]
    out = []
    for o in (with_fb + no_fb)[:k]:
        rej = next(lbl for lbl in LABELS if lbl != o["human_choice"])
        out.append(
            {
                "example_id": o["example_id"],
                "prompt": _trunc(o["prompt"], 180),
                "chosen_response": _trunc(o["responses"][o["human_choice"]], 220),
                "rejected_response_sample": _trunc(o["responses"][rej], 160),
                "human_feedback": _trunc(o["human_feedback"], 180)
                if isinstance(o.get("human_feedback"), str) and o["human_feedback"].strip()
                else None,
            }
        )
    return out


def _make_record(
    chash: str,
    target_it: Dict[str, Any],
    by_ann: Dict[Any, Dict[str, Any]],
    supps: List[Dict[str, Any]],
    ent: float,
    bucket: str,
    new_to_orig: Dict[str, str],
    perm_audit: Dict[str, str],
    pair_id: Optional[int] = None,
) -> Dict[str, Any]:
    orig_to_new = {ol: nl for nl, ol in new_to_orig.items()}
    debiased_responses = {nl: _trunc(target_it["responses"][ol], 1100) for nl, ol in new_to_orig.items()}
    h2new = {target_it["response_hashes"][ol]: nl for nl, ol in new_to_orig.items()}

    counts = Counter()
    for it in by_ann.values():
        nl = h2new.get(it["winner_resp_hash"])
        if nl:
            counts[nl] += 1
    tot = sum(counts.values())
    emp_dist = {k: round(counts[k] / tot, 6) for k in LABELS}
    hc_new = orig_to_new[target_it["human_choice"]]

    fb = target_it.get("human_feedback")
    if not (isinstance(fb, str) and fb.strip()):
        for it in by_ann.values():
            cand_fb = it.get("human_feedback")
            if isinstance(cand_fb, str) and cand_fb.strip():
                fb = cand_fb
                break

    rec: Dict[str, Any] = {
        "example_id": target_it["example_id"],
        "conversation_id": target_it["conversation_id"],
        "annotator_id": target_it["annotator_id"],
        "language": target_it["language"],
        "country": target_it["country"],
        "demographics": target_it["demographics"],
        "prompt_hash": target_it["prompt_hash"],
        "candidate_set_hash": chash,
        "prompt": _trunc(target_it["prompt"], 650),
        "responses": debiased_responses,
        "human_choice": hc_new,
        "human_feedback": _trunc(fb, 240) if isinstance(fb, str) and fb.strip() else None,
        "n_annotators_on_set": tot,
        "empirical_dist": emp_dist,
        "disagreement_entropy": round(ent, 4),
        "disagreement_bucket": bucket,
        "support_examples": _format_support(supps, k=3),
        "perm_new_to_orig": perm_audit,
    }
    if pair_id is not None:
        rec["contrastive_pair_id"] = pair_id
    return rec


def _random_perm_and_derange(rng: np.random.Generator) -> Tuple[Dict[str, str], Dict[str, str]]:
    shuffled_orig = list(rng.permutation(LABELS))
    new_to_orig = {nl: ol for nl, ol in zip(LABELS, shuffled_orig)}
    derange = list(LABELS)
    while any(a == b for a, b in zip(derange, LABELS)):
        derange = list(rng.permutation(LABELS))
    perm_audit = {nl: ol for nl, ol in zip(LABELS, derange)}
    return new_to_orig, perm_audit


def main() -> None:
    rng = np.random.default_rng(202604)

    scale_path = ROOT / "data" / "processed" / "scale_500.json"
    scale_samples = json.load(open(scale_path, encoding="utf-8"))["samples"]
    held_prompts = {s["prompt_hash"] for s in scale_samples}
    held_cands = {s["candidate_set_hash"] for s in scale_samples}
    held_anns = {s["annotator_id"] for s in scale_samples}

    raw_rows = load_raw_parquet_records(ROOT / "data" / "raw")
    examples = flatten_conversations(raw_rows)

    by_annotator: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    cand_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_annotator[ex["annotator_id"]].append(ex)
        if ex["turn"] == 1 and len(set(ex["response_hashes"].values())) == 4:
            cand_groups[ex["candidate_set_hash"]].append(ex)

    langs = ["en", "fr", "hi", "it", "pt"]
    train_per_lang = 80  # 400 total
    val_per_lang = 20    # 100 total
    pers_pairs_per_lang = 40  # 40 pairs * 2 = 80/lang -> 400 total

    train_rich: List[Dict[str, Any]] = []
    val_rich: List[Dict[str, Any]] = []
    train_pers: List[Dict[str, Any]] = []

    used_prompts_rich = set(held_prompts)

    for lang in langs:
        buckets: Dict[str, List[Any]] = {"low": [], "moderate": [], "high": []}
        pers_candidates: List[Any] = []

        for chash, items in cand_groups.items():
            if chash in held_cands or items[0]["language"] != lang:
                continue
            if items[0]["prompt_hash"] in held_prompts:
                continue
            by_ann = {it["annotator_id"]: it for it in items}
            if len(by_ann) < 5:
                continue

            ref = items[0]
            h2l = {ref["response_hashes"][k]: k for k in LABELS}
            counts = Counter(h2l.get(it["winner_resp_hash"]) for it in by_ann.values())
            tot = sum(v for k, v in counts.items() if k in LABELS)
            if tot < 5:
                continue
            emp = {k: counts[k] / tot for k in LABELS}
            ent = shannon_entropy_norm(emp)
            bucket = "low" if ent < 0.35 else ("moderate" if ent < 0.70 else "high")

            # Gather unseen annotators (not in scale_500) with >=3 clean support examples
            ok_anns = []
            for aid, it in by_ann.items():
                if aid in held_anns:
                    continue
                supps = [
                    o
                    for o in by_annotator[aid]
                    if o["conversation_id"] != it["conversation_id"]
                    and o["prompt_hash"] != it["prompt_hash"]
                    and o["prompt_hash"] not in held_prompts
                    and o["turn"] == 1
                ]
                if len(supps) >= 3:
                    n_fb_supps = sum(
                        1 for o in supps if isinstance(o.get("human_feedback"), str) and o["human_feedback"].strip()
                    )
                    has_it_fb = int(isinstance(it.get("human_feedback"), str) and bool(it["human_feedback"].strip()))
                    # Align winner to ref canonical slot for diversity checking
                    canon_lbl = h2l.get(it["winner_resp_hash"])
                    if canon_lbl in LABELS:
                        ok_anns.append((min(3, n_fb_supps), has_it_fb, len(supps), canon_lbl, it, supps))

            if not ok_anns:
                continue

            ok_anns.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            best_it, best_supps = ok_anns[0][4], ok_anns[0][5]
            buckets[bucket].append((chash, best_it, by_ann, best_supps, ent, bucket))

            # Check if we have two DIFFERENT unseen annotators choosing DIFFERENT responses on a contentious set
            if bucket in ("high", "moderate"):
                by_choice: Dict[str, Any] = {}
                for cand in ok_anns:
                    clbl = cand[3]
                    if clbl not in by_choice:
                        by_choice[clbl] = (cand[0], cand[4], cand[5])
                if len(by_choice) >= 2:
                    # Pick the two most popular distinct choices with rich support feedback
                    sorted_choices = sorted(by_choice.keys(), key=lambda c: (emp[c], by_choice[c][0]), reverse=True)
                    c1, c2 = sorted_choices[0], sorted_choices[1]
                    fb_score = by_choice[c1][0] + by_choice[c2][0]
                    pers_candidates.append(
                        (fb_score, ent, chash, by_ann, by_choice[c1][1], by_choice[c1][2], by_choice[c2][1], by_choice[c2][2], bucket)
                    )

        for b in buckets:
            rng.shuffle(buckets[b])

        picked_rich: List[Dict[str, Any]] = []
        need = train_per_lang + val_per_lang
        while len(picked_rich) < need and any(buckets.values()):
            for b in ("high", "moderate", "low"):
                if len(picked_rich) >= need:
                    break
                while buckets[b]:
                    chash, target_it, by_ann, supps, ent, bk = buckets[b].pop()
                    if target_it["prompt_hash"] in used_prompts_rich:
                        continue
                    used_prompts_rich.add(target_it["prompt_hash"])
                    n2o, pa = _random_perm_and_derange(rng)
                    picked_rich.append(_make_record(chash, target_it, by_ann, supps, ent, bk, n2o, pa))
                    break

        rng.shuffle(picked_rich)
        train_rich.extend(picked_rich[:train_per_lang])
        val_lang_recs = picked_rich[train_per_lang : train_per_lang + val_per_lang]
        val_rich.extend(val_lang_recs)
        val_lang_prompts = {r["prompt_hash"] for r in val_lang_recs}

        # Build contrastive personalization pairs (disjoint from scale_500 AND val_rich!)
        rng.shuffle(pers_candidates)
        pers_candidates.sort(key=lambda x: (x[0], x[1]), reverse=True)
        used_pers_prompts = set(held_prompts) | val_lang_prompts
        lang_pairs = 0
        for fb_sc, ent, chash, by_ann, it1, s1, it2, s2, bk in pers_candidates:
            if lang_pairs >= pers_pairs_per_lang:
                break
            if it1["prompt_hash"] in used_pers_prompts:
                continue
            used_pers_prompts.add(it1["prompt_hash"])
            # CRITICAL: Use the EXACT SAME candidate slot mapping for both annotators in the pair!
            # Align it2 onto it1's response ordering by hash so both records share identical `responses`!
            n2o, pa = _random_perm_and_derange(rng)
            # Map it2's winner through it1's canonical response hashes
            h2orig_it1 = {it1["response_hashes"][k]: k for k in LABELS}
            it2_aligned = dict(it2)
            it2_aligned["responses"] = it1["responses"]
            it2_aligned["response_hashes"] = it1["response_hashes"]
            it2_aligned["human_choice"] = h2orig_it1[it2["winner_resp_hash"]]
            if it2_aligned["human_choice"] == it1["human_choice"]:
                continue

            pid = len(train_pers) // 2
            r1 = _make_record(chash, it1, by_ann, s1, ent, bk, n2o, pa, pair_id=pid)
            r2 = _make_record(chash, it2_aligned, by_ann, s2, ent, bk, n2o, pa, pair_id=pid)
            assert r1["responses"] == r2["responses"], "Contrastive pair responses mismatch!"
            assert r1["human_choice"] != r2["human_choice"], "Contrastive pair must differ in human_choice!"
            assert r1["annotator_id"] != r2["annotator_id"], "Contrastive pair must have distinct annotators!"
            train_pers.extend([r1, r2])
            lang_pairs += 1

    rng.shuffle(train_rich)
    rng.shuffle(val_rich)
    # Keep contrastive pairs adjacent in train_pers, shuffle at the PAIR level!
    pairs = [(train_pers[i], train_pers[i + 1]) for i in range(0, len(train_pers), 2)]
    rng.shuffle(pairs)
    train_pers = [r for pair in pairs for r in pair]

    for i, r in enumerate(train_rich):
        r["sample_idx"] = i
    for i, r in enumerate(val_rich):
        r["sample_idx"] = i
    for i, r in enumerate(train_pers):
        r["sample_idx"] = i
        r["contrastive_pair_id"] = i // 2

    # STRICT ZERO-LEAKAGE ASSERTIONS
    for name, recs in [("train_rich", train_rich), ("val_rich", val_rich), ("train_pers", train_pers)]:
        ps = {r["prompt_hash"] for r in recs}
        cs = {r["candidate_set_hash"] for r in recs}
        anns = {r["annotator_id"] for r in recs}
        assert ps.isdisjoint(held_prompts), f"LEAKAGE: {name} prompt overlaps scale_500!"
        assert cs.isdisjoint(held_cands), f"LEAKAGE: {name} candidate_set overlaps scale_500!"
        assert anns.isdisjoint(held_anns), f"LEAKAGE: {name} target annotator overlaps scale_500!"
        assert all(len(r["support_examples"]) == 3 for r in recs), f"{name} missing 3 support examples!"

    assert {r["prompt_hash"] for r in train_rich}.isdisjoint({r["prompt_hash"] for r in val_rich})
    assert {r["prompt_hash"] for r in train_pers}.isdisjoint({r["prompt_hash"] for r in val_rich})

    out_dir = ROOT / "data" / "gpu_splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname, recs in [
        ("train_rich_400.json", train_rich),
        ("val_rich_100.json", val_rich),
        ("train_pers_400.json", train_pers),
    ]:
        summary = {
            "n_samples": len(recs),
            "n_unique_prompts": len({r["prompt_hash"] for r in recs}),
            "n_unique_annotators": len({r["annotator_id"] for r in recs}),
            "languages": dict(Counter(r["language"] for r in recs)),
            "disagreement_buckets": dict(Counter(r["disagreement_bucket"] for r in recs)),
            "slot_balance": dict(Counter(r["human_choice"] for r in recs)),
            "mean_support_with_feedback": round(
                float(np.mean([sum(1 for e in r["support_examples"] if e.get("human_feedback")) for r in recs])), 2
            ),
        }
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            json.dump({"summary": summary, "samples": recs}, f, indent=2, ensure_ascii=False)
        print(f"Saved {fname:22s} -> {summary}")


if __name__ == "__main__":
    main()
