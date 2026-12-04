#!/usr/bin/env python3
"""Step 13: Budget-safe HTTPS Vast.ai orchestrator for the GPU v2 pipeline.

Always retrieves untruncated `gpu_v2_summary.json` and `gpu_v2_results.json` (via gzip+base64
over Vast.ai's official `stop -> command/{id}` HTTPS endpoint) and ALWAYS permanently destroys
the Vast.ai instance + all storage in a `finally:` block once completed or failed.
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# Reuse battle-tested VastClient from Step 10
import importlib.util

_spec = importlib.util.spec_from_file_location("vast10", str(ROOT / "scripts" / "10_vast_orchestrator.py"))
assert _spec and _spec.loader
_vast10 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_vast10)
VastClient = _vast10.VastClient
stop_and_cat_file = _vast10.stop_and_cat_file


def fetch_v2_artifacts(vc: VastClient, inst_id: int) -> bool:
    """Stop instance, download untruncated summary & full compressed results, verify JSON."""
    raw_sum = stop_and_cat_file(vc, inst_id, "/workspace/gpu_v2_summary.json")
    if not raw_sum or "{" not in raw_sum:
        raw_sum = vc.exec_command(inst_id, "cat /workspace/PluralJudge-RL/results/gpu_v2_summary.json", wait_s=4.0)

    got_any = False
    if raw_sum and "{" in raw_sum:
        try:
            summary_obj = json.loads(raw_sum[raw_sum.find("{") :])
            out_sum = ROOT / "results" / "gpu_v2_summary.json"
            out_sum.parent.mkdir(parents=True, exist_ok=True)
            with open(out_sum, "w", encoding="utf-8") as f:
                json.dump(summary_obj, f, indent=2, ensure_ascii=False)
            print(f"SAVED UNTRUNCATED SUMMARY -> {out_sum} ({len(summary_obj.get('methods', {}))} methods)", flush=True)
            got_any = True
        except Exception as exc:
            print(f"WARNING: failed parsing gpu_v2_summary.json: {exc}", flush=True)

    raw_b64 = vc.exec_command(inst_id, "cat /workspace/gpu_v2_results.json.gz.b64", wait_s=5.0)
    if raw_b64 and len(raw_b64.strip()) >= 100 and not raw_b64.lstrip().startswith("{"):
        try:
            cleaned = "".join(raw_b64.strip().split())
            decompressed = gzip.decompress(base64.b64decode(cleaned)).decode("utf-8")
            full_obj = json.loads(decompressed)
            out_full = ROOT / "results" / "gpu_v2_results.json"
            with open(out_full, "w", encoding="utf-8") as f:
                json.dump(full_obj, f, indent=2, ensure_ascii=False)
            print(f"SAVED UNTRUNCATED FULL RESULTS -> {out_full} ({len(decompressed)/1024:.1f} KB)", flush=True)
            got_any = True
            return got_any
        except Exception as exc:
            print(f"WARNING: failed decoding gpu_v2_results.json.gz.b64: {exc}", flush=True)

    raw_full = vc.exec_command(inst_id, "cat /workspace/PluralJudge-RL/results/gpu_v2_results.json", wait_s=5.0)
    if raw_full and "{" in raw_full:
        try:
            full_obj = json.loads(raw_full[raw_full.find("{") :])
            out_full = ROOT / "results" / "gpu_v2_results.json"
            with open(out_full, "w", encoding="utf-8") as f:
                json.dump(full_obj, f, indent=2, ensure_ascii=False)
            print(f"SAVED UNTRUNCATED FULL RESULTS (direct cat) -> {out_full} ({len(raw_full)/1024:.1f} KB)", flush=True)
            got_any = True
        except Exception as exc:
            print(f"WARNING: failed parsing direct-cat gpu_v2_results.json: {exc}", flush=True)

    return got_any


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attach-id", type=int, default=0)
    parser.add_argument("--offer-id", type=int, default=0)
    parser.add_argument("--destroy-only-on-finish", action="store_true")
    parser.add_argument("--max-dph", type=float, default=0.46)
    parser.add_argument("--disk-gb", type=int, default=45)
    parser.add_argument("--max-minutes", type=int, default=8)
    parser.add_argument("--min-balance", type=float, default=4.15)
    parser.add_argument("--eval-limit", type=int, default=200)
    parser.add_argument("--steps-bin", type=int, default=40)
    parser.add_argument("--steps-dist", type=int, default=35)
    parser.add_argument("--steps-pos", type=int, default=40)
    parser.add_argument("--steps-pers", type=int, default=40)
    parser.add_argument("--max-completion-tokens", type=int, default=192)
    parser.add_argument("--resume-from", type=str, default="")
    args = parser.parse_args()

    vc = VastClient()
    start_credit = vc.user_credit()
    print(f"Vast.ai starting credit: ${start_credit:.4f}", flush=True)

    inst_id: Optional[int] = args.attach_id if args.attach_id > 0 else None
    should_destroy = False
    t0 = time.time()

    try:
        if inst_id is None:
            if args.offer_id > 0:
                chosen_offer_id = args.offer_id
                print(f"Using explicit offer id={chosen_offer_id}", flush=True)
            else:
                offer = vc.search_best_offer(max_dph=args.max_dph, prefer_40gb=True)
                chosen_offer_id = int(offer["id"])
                print(
                    f"Selected offer id={chosen_offer_id}: {offer['gpu_name']} ({offer['gpu_ram']/1024:.0f}GB VRAM) "
                    f"@ ${offer['dph_total']:.3f}/hr | disk=${offer.get('storage_cost',0):.2f}/GB/mo | "
                    f"down={offer.get('inet_down',0):.0f}Mbps | rel={offer.get('reliability2',0):.3f}",
                    flush=True,
                )
            onstart = (
                "mkdir -p /workspace; "
                f"export PJ_EVAL_LIMIT={args.eval_limit} "
                f"PJ_STEPS_BIN={args.steps_bin} "
                f"PJ_STEPS_DIST={args.steps_dist} "
                f"PJ_STEPS_POS={args.steps_pos} "
                f"PJ_STEPS_PERS={args.steps_pers} "
                f"PJ_MAX_COMP_TOKENS={args.max_completion_tokens} "
                f"PJ_RESUME_FROM='{args.resume_from}' "
                f"PJ_NUM_GEN=4 PJ_EVAL_BS=24; "
                "nohup bash -lc 'curl -fsSL https://raw.githubusercontent.com/neelgandhi108/PluralJudge-RL/main/scripts/vast_run_v2.sh | bash' "
                "> /workspace/pj_v2.log 2>&1 &"
            )
            inst_id = vc.create_instance(
                chosen_offer_id, disk_gb=args.disk_gb, onstart=onstart, label="pluraljudge-rl-v2"
            )
            print(f"Created Vast.ai instance id={inst_id} (disk={args.disk_gb}GB).", flush=True)
        else:
            print(f"Attached to existing Vast.ai instance id={inst_id}.", flush=True)

        deadline = t0 + args.max_minutes * 60
        seen_clean: set[str] = set()
        idle_after_active_polls = 0
        saw_gpu_active = False

        while time.time() < deadline:
            info = vc.get_instance(inst_id)
            st = info.get("actual_status") or "unknown"
            gpu_u = float(info.get("gpu_util") or 0.0)
            disk_u = float(info.get("disk_usage") or 0.0)
            elapsed_m = (time.time() - t0) / 60.0
            if gpu_u >= 15.0 and disk_u >= 7.0:
                saw_gpu_active = True
                idle_after_active_polls = 0
            elif saw_gpu_active and gpu_u < 2.0:
                idle_after_active_polls += 1

            logs_txt = vc.fetch_logs(inst_id, tail=200) or ""
            clean_lines = [
                l.strip()
                for l in logs_txt.splitlines()
                if l.strip()
                and not any(
                    noise in l
                    for noise in (
                        "ssh6.vast.ai",
                        "ssh9.vast.ai",
                        "ssh: connect to host",
                        "archive.ubuntu.com",
                        "security.ubuntu.com",
                        "developer.download.nvidia",
                        "is already the newest version",
                        "Fetching 3 files:",
                        "Loading checkpoint shards:",
                        "Reading package lists",
                        "Building dependency tree",
                        "Reading state information",
                        "0 upgraded, 0 newly",
                        "NVIDIA-SMI",
                        "Fan  Temp",
                        "Processes:",
                        "|====",
                        "+----",
                        "Pwr:Usage",
                        "GPU Memory",
                        "MIG M.",
                    )
                )
                and not l.strip().startswith(("Thu Dec", "Fri Dec", "Get:", "Hit:", "Fetched "))
            ]
            new_lines = [l for l in clean_lines if l not in seen_clean]
            for nl in new_lines[-12:]:
                print(f"[{elapsed_m:4.1f}m | gpu={gpu_u:4.0f}% | disk={disk_u:.1f}G] {nl[:170]}", flush=True)
            seen_clean.update(new_lines)
            if not new_lines:
                print(
                    f"[{elapsed_m:4.1f}m | st={st} | gpu={gpu_u:4.0f}% | disk={disk_u:.1f}G] (running...)",
                    flush=True,
                )

            if "===PLURALJUDGE_V2_ALL_FINISHED===" in logs_txt or "===PLURALJUDGE_V2_DONE===" in logs_txt:
                print("\nDetected V2 completion in logs! Fetching untruncated artifacts...", flush=True)
                should_destroy = True
                fetch_v2_artifacts(vc, inst_id)
                break

            if "===PLURALJUDGE_V2_FAILED===" in logs_txt or "CUDA out of memory" in logs_txt or "Traceback (most recent call last)" in logs_txt:
                print("\n!!! REMOTE ERROR DETECTED IN LOGS !!!", flush=True)
                should_destroy = True
                for cl in clean_lines[-35:]:
                    print("  " + cl, flush=True)
                fetch_v2_artifacts(vc, inst_id)
                log_dump = vc.exec_command(inst_id, "tail -n 80 /workspace/pj_v2.log", wait_s=4.0) or ""
                if log_dump:
                    print("--- REMOTE pj_v2.log TAIL ---\n" + log_dump[-3000:], flush=True)
                break

            if idle_after_active_polls >= 10:
                print("\nGPU idle for >3m after activity; stopping to inspect & collect artifacts...", flush=True)
                should_destroy = True
                fetch_v2_artifacts(vc, inst_id)
                log_dump = vc.exec_command(inst_id, "tail -n 60 /workspace/pj_v2.log", wait_s=4.0) or ""
                if log_dump:
                    print("--- REMOTE pj_v2.log TAIL ---\n" + log_dump[-2500:], flush=True)
                break

            cur_cred = vc.user_credit()
            if cur_cred <= args.min_balance:
                print(
                    f"\nCREDIT FLOOR REACHED (${cur_cred:.4f} <= ${args.min_balance:.2f})! "
                    "Stopping instance cleanly, collecting all completed stages, and destroying...",
                    flush=True,
                )
                should_destroy = True
                fetch_v2_artifacts(vc, inst_id)
                break

            time.sleep(35)

        if not args.destroy_only_on_finish:
            if not should_destroy:
                print(f"\nMax time ({args.max_minutes}m) reached — collecting any partial artifacts before destroying...", flush=True)
                fetch_v2_artifacts(vc, inst_id)
            should_destroy = True

    finally:
        if inst_id is not None and should_destroy:
            print(f"\nDestroying Vast.ai instance id={inst_id} (releasing GPU + ALL storage)...", flush=True)
            dres = vc.destroy_instance(inst_id)
            print(f"Destroy response: {dres}", flush=True)
        time.sleep(2)
        end_credit = vc.user_credit()
        print(f"Vast.ai current credit: ${end_credit:.4f} (run spend: ${start_credit - end_credit:.4f})", flush=True)


if __name__ == "__main__":
    main()
