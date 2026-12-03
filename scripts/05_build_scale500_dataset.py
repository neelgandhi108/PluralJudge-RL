#!/usr/bin/env python3
"""Build a position-debiased N=500 multilingual benchmark (100 per language) from Community Alignment."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.data import flatten_conversations, load_raw_parquet_records
from pluraljudge.metrics import shannon_entropy_norm
from pluraljudge.rewards import LABELS


def _trunc(s: str, n: int) -> str:
    return s if len(s) <= n else s[:n].rstrip() + "..."


def main() -> None:
    rng = np.random.default_rng(2026)
    raw_rows = load_raw_parquet_records(ROOT / "data" / "raw")
    examples = flatten_conversations(raw_rows)

    by_annotator: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    cand_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for ex in examples:
        by_annotator[ex["annotator_id"]].append(ex)
        if ex["turn"] == 1 and len(set(ex["response_hashes"].values())) == 4:
            cand_groups[ex["candidate_set_hash"]].append(ex)

    langs = ["en", "fr", "hi", "it", "pt"]
    per_lang = 100
    selected: List[Dict[str, Any]] = []
    used_prompts: set[str] = set()

    for lang in langs:
        buckets: Dict[str, List[Any]] = {"low": [], "moderate": [], "high": []}
        for chash, items in cand_groups.items():
            if items[0]["language"] != lang:
                continue
            by_ann = {it["annotator_id"]: it for it in items}
            if len(by_ann) < 5:
                continue

            cand_anns = []
            for it in by_ann.values():
                supps = [
                    o for o in by_annotator[it["annotator_id"]]
                    if o["conversation_id"] != it["conversation_id"]
                    and o["prompt_hash"] != it["prompt_hash"]
                    and o["turn"] == 1
                ]
                if len(supps) >= 3:
                    has_fb = int(isinstance(it.get("human_feedback"), str) and bool(it["human_feedback"].strip()))
                    cand_anns.append((has_fb, len(supps), it, supps))
            if not cand_anns:
                continue
            cand_anns.sort(key=lambda x: (x[0], x[1]), reverse=True)
            _, _, target_it, supps = cand_anns[0]

            h2l = {target_it["response_hashes"][k]: k for k in LABELS}
            counts = Counter(h2l.get(it["winner_resp_hash"]) for it in by_ann.values())
            total = sum(v for k, v in counts.items() if k in LABELS)
            if total < 5:
                continue
            emp_orig = {k: counts[k] / total for k in LABELS}
            ent = shannon_entropy_norm(emp_orig)
            b = "low" if ent < 0.35 else ("moderate" if ent < 0.70 else "high")
            buckets[b].append((chash, target_it, by_ann, supps, ent))

        for b in buckets:
            rng.shuffle(buckets[b])

        chosen_lang = []
        while len(chosen_lang) < per_lang and any(buckets.values()):
            for b in ("high", "moderate", "low"):
                if len(chosen_lang) >= per_lang:
                    break
                while buckets[b]:
                    chash, target_it, by_ann, supps, ent = buckets[b].pop()
                    if target_it["prompt_hash"] in used_prompts:
                        continue
                    used_prompts.add(target_it["prompt_hash"])

                    # Position-debiasing: uniformly shuffle A/B/C/D slots!
                    shuffled_orig = list(rng.permutation(LABELS))
                    new_to_orig = {nl: ol for nl, ol in zip(LABELS, shuffled_orig)}
                    orig_to_new = {ol: nl for nl, ol in new_to_orig.items()}

                    debiased_responses = {
                        nl: _trunc(target_it["responses"][ol], 1300) for nl, ol in new_to_orig.items()
                    }
                    h2new = {target_it["response_hashes"][ol]: nl for nl, ol in new_to_orig.items()}
                    new_counts = Counter()
                    other_votes = []
                    for aid, it in by_ann.items():
                        nl = h2new.get(it["winner_resp_hash"])
                        if nl:
                            new_counts[nl] += 1
                            if aid != target_it["annotator_id"]:
                                other_votes.append(nl)
                    tot = sum(new_counts.values())
                    emp_dist = {k: round(new_counts[k] / tot, 6) for k in LABELS}
                    hc_new = orig_to_new[target_it["human_choice"]]

                    derange = list(LABELS)
                    while any(a == b for a, b in zip(derange, LABELS)):
                        derange = list(rng.permutation(LABELS))
                    perm_audit = {nl: ol for nl, ol in zip(LABELS, derange)}

                    with_fb = [o for o in supps if isinstance(o.get("human_feedback"), str) and o["human_feedback"].strip()]
                    no_fb = [o for o in supps if o not in with_fb]
                    supp_out = []
                    for o in (with_fb + no_fb)[:3]:
                        rej = next(k for k in LABELS if k != o["human_choice"])
                        supp_out.append({
                            "example_id": o["example_id"],
                            "prompt": _trunc(o["prompt"], 260),
                            "chosen_response": _trunc(o["responses"][o["human_choice"]], 320),
                            "rejected_response_sample": _trunc(o["responses"][rej], 240),
                            "human_feedback": _trunc(o["human_feedback"], 240)
                            if isinstance(o.get("human_feedback"), str) and o["human_feedback"].strip() else None,
                        })

                    chosen_lang.append({
                        "sample_idx": -1,
                        "example_id": target_it["example_id"],
                        "conversation_id": target_it["conversation_id"],
                        "annotator_id": target_it["annotator_id"],
                        "language": lang,
                        "country": target_it["country"],
                        "demographics": target_it["demographics"],
                        "prompt_hash": target_it["prompt_hash"],
                        "candidate_set_hash": chash,
                        "prompt": _trunc(target_it["prompt"], 750),
                        "responses": debiased_responses,
                        "human_choice": hc_new,
                        "human_feedback": target_it.get("human_feedback"),
                        "n_annotators_on_set": tot,
                        "empirical_dist": emp_dist,
                        "disagreement_entropy": round(ent, 4),
                        "disagreement_bucket": b,
                        "other_annotator_votes": other_votes,
                        "support_examples": supp_out,
                        "perm_new_to_orig": perm_audit,
                    })
                    break
        selected.extend(chosen_lang)

    for i, rec in enumerate(selected):
        rec["sample_idx"] = i

    hc_dist = Counter(r["human_choice"] for r in selected)
    maj_dist = Counter(max(LABELS, key=lambda k: r["empirical_dist"][k]) for r in selected)
    summary = {
        "n_samples": len(selected),
        "languages": dict(Counter(r["language"] for r in selected)),
        "disagreement_buckets": dict(Counter(r["disagreement_bucket"] for r in selected)),
        "mean_annotators_per_set": round(float(np.mean([r["n_annotators_on_set"] for r in selected])), 2),
        "min_annotators_per_set": min(r["n_annotators_on_set"] for r in selected),
        "debiased_human_choice_slots": dict(hc_dist),
        "debiased_majority_winner_slots": dict(maj_dist),
        "n_unique_annotators": len({r["annotator_id"] for r in selected}),
        "n_unique_prompts": len({r["prompt_hash"] for r in selected}),
        "n_with_human_feedback": sum(1 for r in selected if isinstance(r.get("human_feedback"), str) and r["human_feedback"].strip()),
    }

    out_path = ROOT / "data" / "processed" / "scale_500.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "samples": selected}, f, indent=2, ensure_ascii=False)
    print(f"Saved -> {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
