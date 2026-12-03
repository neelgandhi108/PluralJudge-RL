#!/usr/bin/env python3
"""Step 10: Budget-safe HTTPS Vast.ai GPU orchestrator with guaranteed cleanup.

Workflow:
  1. Queries Vast.ai for the cheapest verified bf16-capable GPU (>=24GB VRAM, prefers
     fast 40-48GB GPU <= $0.48/hr or 24GB RTX 3090 <= $0.25/hr with fast download & low disk cost).
  2. Launches with Vast's pre-cached PyTorch template (`vastai/pytorch:@vastai-automatic-tag`),
     45 GB disk, and an `onstart` script that pulls & executes `scripts/vast_run.sh` from GitHub.
  3. Monitors progress purely over HTTPS via Vast.ai's official `show instance`, `command/{id}`,
     and `request_logs/{id}` endpoints — no SSH required!
  4. Retrieves `results/gpu_ablation_summary.json` locally and ALWAYS permanently destroys
     the Vast.ai instance (`DELETE /api/v0/instances/{id}`) in a `finally:` block so zero
     compute or storage charges persist.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://console.vast.ai/api/v0"


class VastClient:
    def __init__(self) -> None:
        load_dotenv(ROOT / ".env")
        key = os.getenv("VAST_API_KEY", "").strip()
        if not key:
            raise ValueError("VAST_API_KEY not found in .env")
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    def user_credit(self) -> float:
        r = requests.get(f"{BASE}/users/current/", headers=self.headers, timeout=20)
        r.raise_for_status()
        return float(r.json().get("credit", 0.0))

    def search_best_offer(self, max_dph: float = 0.48, prefer_40gb: bool = True) -> Dict[str, Any]:
        # First try fast >=40GB Ampere/Ada GPUs <= max_dph (zero OOM risk & 2-3x faster!)
        tiers = []
        if prefer_40gb:
            tiers.append(
                {
                    "gpu_ram": {"gte": 38000},
                    "dph_total": {"lte": max_dph},
                    "gpu_name": {"in": ["A100 SXM4", "A100 PCIE", "RTX A6000", "L40", "L40S", "A40", "RTX 4090"]},
                }
            )
        tiers.append(
            {
                "gpu_ram": {"gte": 23000},
                "dph_total": {"lte": min(0.32, max_dph)},
                "gpu_name": {"in": ["RTX 4090", "RTX 3090", "RTX 3090 Ti", "RTX A5000", "RTX 4500Ada", "L4"]},
            }
        )

        for extra in tiers:
            q = {
                "verified": {"eq": True},
                "rentable": {"eq": True},
                "num_gpus": {"eq": 1},
                "compute_cap": {"gte": 800, "lte": 950},  # Ampere/Ada (native bf16, mature PyTorch wheels!)
                "cpu_ram": {"gte": 24000},
                "disk_space": {"gte": 55},
                "cuda_max_good": {"gte": 12.1},
                "inet_down": {"gte": 400},
                "reliability2": {"gte": 0.985},
                "type": "on-demand",
                "order": [["dph_total", "asc"]],
                "limit": 10,
            }
            q.update(extra)
            r = requests.get(f"{BASE}/bundles/", headers=self.headers, params={"q": json.dumps(q)}, timeout=20)
            r.raise_for_status()
            offers = r.json().get("offers", [])
            # Prefer low storage cost too (<= $0.45/GB/mo)
            good = [o for o in offers if float(o.get("storage_cost", 1.0)) <= 0.45]
            if good:
                return good[0]
            if offers:
                return offers[0]
        raise RuntimeError("No matching budget GPU offers found on Vast.ai!")

    def create_instance(
        self,
        offer_id: int,
        disk_gb: int,
        onstart: str,
        label: str = "pluraljudge-rl-ablation",
    ) -> int:
        payload = {
            "image": "vastai/pytorch:@vastai-automatic-tag",
            "template_hash_id": "cd01fef018f5123708641836aaedffc7",
            "disk": disk_gb,
            "runtype": "ssh",
            "target_state": "running",
            "cancel_unavail": True,
            "label": label,
            "onstart": onstart,
        }
        r = requests.put(f"{BASE}/asks/{offer_id}", headers=self.headers, json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        if not data.get("success") or not data.get("new_contract"):
            raise RuntimeError(f"Failed to create instance: {data}")
        return int(data["new_contract"])

    def get_instance(self, inst_id: int) -> Dict[str, Any]:
        r = requests.get(f"{BASE}/instances/{inst_id}", headers=self.headers, timeout=20)
        r.raise_for_status()
        d = r.json()
        return d.get("instances", d)

    def exec_command(self, inst_id: int, cmd: str, wait_s: float = 5.0) -> Optional[str]:
        r = requests.put(
            f"{BASE}/instances/command/{inst_id}",
            headers=self.headers,
            json={"command": cmd},
            timeout=20,
        )
        if r.status_code != 200:
            return None
        url = r.json().get("result_url")
        if not url:
            return None
        for _ in range(6):
            time.sleep(wait_s)
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200 and resp.text:
                return resp.text
        return None

    def fetch_logs(self, inst_id: int, tail: int = 300) -> Optional[str]:
        r = requests.put(
            f"{BASE}/instances/request_logs/{inst_id}",
            headers=self.headers,
            json={"tail": str(tail)},
            timeout=20,
        )
        if r.status_code != 200:
            return None
        url = r.json().get("result_url")
        if not url:
            return None
        for _ in range(5):
            time.sleep(3.0)
            resp = requests.get(url, timeout=20)
            if resp.status_code == 200:
                return resp.text
        return None

    def destroy_instance(self, inst_id: int) -> Dict[str, Any]:
        r = requests.delete(f"{BASE}/instances/{inst_id}", headers=self.headers, timeout=30)
        try:
            return r.json()
        except Exception:
            return {"status_code": r.status_code, "text": r.text}


def extract_json_between_markers(text: str) -> Optional[Dict[str, Any]]:
    start_m = "===PLURALJUDGE_GPU_JSON_START==="
    end_m = "===PLURALJUDGE_GPU_JSON_END==="
    i = text.find(start_m)
    j = text.find(end_m)
    if i == -1 or j == -1 or j <= i:
        return None
    blob = text[i + len(start_m) : j].strip()
    return json.loads(blob)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-dph", type=float, default=0.46)
    parser.add_argument("--disk-gb", type=int, default=45)
    parser.add_argument("--max-minutes", type=int, default=70)
    parser.add_argument("--train-limit", type=int, default=200)
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--grpo-steps", type=int, default=30)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--prefer-40gb", action="store_true", default=True)
    args = parser.parse_args()

    vc = VastClient()
    start_credit = vc.user_credit()
    print(f"Vast.ai starting credit: ${start_credit:.4f}", flush=True)

    offer = vc.search_best_offer(max_dph=args.max_dph, prefer_40gb=args.prefer_40gb)
    print(
        f"Selected offer id={offer['id']}: {offer['gpu_name']} ({offer['gpu_ram']/1024:.0f}GB VRAM) "
        f"@ ${offer['dph_total']:.3f}/hr | disk=${offer.get('storage_cost',0):.2f}/GB/mo | "
        f"down={offer.get('inet_down',0):.0f}Mbps | rel={offer.get('reliability2',0):.3f}",
        flush=True,
    )

    onstart = (
        "mkdir -p /workspace; "
        f"export PJ_TRAIN_LIMIT={args.train_limit} "
        f"PJ_EVAL_LIMIT={args.eval_limit} "
        f"PJ_GRPO_STEPS={args.grpo_steps} "
        f"PJ_SFT_EPOCHS={args.sft_epochs} "
        f"PJ_NUM_GEN=4; "
        "nohup bash -lc 'curl -fsSL https://raw.githubusercontent.com/neelgandhi108/PluralJudge-RL/main/scripts/vast_run.sh | bash' "
        "> /workspace/pj_run.log 2>&1 &"
    )

    inst_id: Optional[int] = None
    final_summary: Optional[Dict[str, Any]] = None
    t0 = time.time()

    try:
        inst_id = vc.create_instance(offer["id"], disk_gb=args.disk_gb, onstart=onstart)
        print(f"Created Vast.ai instance id={inst_id} (disk={args.disk_gb}GB). Waiting for running state...", flush=True)

        # Wait until instance is running
        for _ in range(40):
            info = vc.get_instance(inst_id)
            st = info.get("actual_status") or info.get("cur_state") or "unknown"
            if st == "running":
                print(f"Instance {inst_id} is RUNNING ({time.time()-t0:.0f}s elapsed).", flush=True)
                break
            print(f"  status={st} ({time.time()-t0:.0f}s)...", flush=True)
            time.sleep(10)

        # Poll remote log via HTTPS command API until done or timeout
        deadline = t0 + args.max_minutes * 60
        last_line_printed = ""
        while time.time() < deadline:
            time.sleep(30)
            elapsed_m = (time.time() - t0) / 60.0
            tail_txt = vc.exec_command(inst_id, "tail -n 20 /workspace/pj_run.log 2>/dev/null || echo WAITING_FOR_LOG", wait_s=3.0)
            if not tail_txt:
                tail_txt = vc.fetch_logs(inst_id, tail=40) or ""

            lines = [l for l in tail_txt.splitlines() if l.strip()]
            latest = lines[-1] if lines else "(empty)"
            if latest != last_line_printed:
                print(f"[{elapsed_m:5.1f}m] {latest[:160]}", flush=True)
                last_line_printed = latest

            if "===PLURALJUDGE_DONE===" in tail_txt or "=== [VAST] ALL_FINISHED ===" in tail_txt:
                print(f"\nDetected completion at {elapsed_m:.1f}m! Fetching results/gpu_ablation_summary.json...", flush=True)
                raw_json = vc.exec_command(inst_id, "cat /workspace/PluralJudge-RL/results/gpu_ablation_summary.json", wait_s=3.0)
                if raw_json:
                    try:
                        idx = raw_json.find("{")
                        if idx != -1:
                            final_summary = json.loads(raw_json[idx:])
                    except Exception as exc:
                        print(f"Direct JSON parse fallback ({exc}); trying full log markers...", flush=True)
                if final_summary is None:
                    full_log = vc.exec_command(inst_id, "tail -n 200 /workspace/pj_run.log", wait_s=4.0) or ""
                    final_summary = extract_json_between_markers(full_log)
                break

            if "===PLURALJUDGE_FAILED===" in tail_txt or "CUDA out of memory" in tail_txt:
                err_tail = vc.exec_command(inst_id, "tail -n 80 /workspace/pj_run.log", wait_s=3.0) or tail_txt
                print("\n!!! REMOTE ERROR DETECTED !!!\n" + err_tail, flush=True)
                raw_partial = vc.exec_command(inst_id, "cat /workspace/PluralJudge-RL/results/gpu_ablation_summary.json 2>/dev/null || true", wait_s=3.0)
                if raw_partial and "{" in raw_partial:
                    try:
                        final_summary = json.loads(raw_partial[raw_partial.find("{") :])
                    except Exception:
                        pass
                break

        if final_summary is not None:
            out_path = ROOT / "results" / "gpu_ablation_summary.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(final_summary, f, indent=2, ensure_ascii=False)
            print(f"SAVED GPU RESULTS -> {out_path}", flush=True)
        else:
            print("WARNING: No final JSON summary retrieved before timeout/exit.", flush=True)

    finally:
        if inst_id is not None:
            print(f"\nDestroying Vast.ai instance id={inst_id} (releasing GPU + all storage)...", flush=True)
            dres = vc.destroy_instance(inst_id)
            print(f"Destroy response: {dres}", flush=True)
        time.sleep(3)
        end_credit = vc.user_credit()
        print(
            f"Vast.ai ending credit: ${end_credit:.4f} (Total GPU+storage spent: ${max(0.0, start_credit - end_credit):.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
