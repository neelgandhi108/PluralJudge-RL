#!/usr/bin/env python3
"""Step 1: Audit facebook/community-alignment-dataset and build the 100-sample pilot benchmark."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pluraljudge.data import audit_dataset, build_pilot_100_dataset, flatten_conversations, load_raw_parquet_records


def main() -> None:
    raw_dir = ROOT / "data" / "raw"
    out_data_dir = ROOT / "data" / "processed"
    results_dir = ROOT / "results"
    out_data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading raw parquet shards from {raw_dir}...")
    raw_rows = load_raw_parquet_records(raw_dir)
    print(f"Loaded {len(raw_rows):,} raw conversations. Flattening turns...")

    examples = flatten_conversations(raw_rows)
    print(f"Flattened to {len(examples):,} turn-level preference comparisons.")

    print("Running full dataset audit (including exact candidate-set overlap check)...")
    audit = audit_dataset(examples, n_raw_conversations=len(raw_rows))
    audit_path = results_dir / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"Saved dataset audit -> {audit_path}")
    print(json.dumps(audit, indent=2, ensure_ascii=False))

    print("\nBuilding leakage-free 100-sample multilingual pilot benchmark...")
    pilot = build_pilot_100_dataset(examples, n_samples=100, n_support_per_annotator=3, seed=42)
    pilot_path = out_data_dir / "pilot_100.json"
    with open(pilot_path, "w", encoding="utf-8") as f:
        json.dump(pilot, f, indent=2, ensure_ascii=False)
    print(f"Saved 100-sample pilot dataset -> {pilot_path}")
    print("\nPilot 100 Summary:")
    print(json.dumps(pilot["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
