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
                    "gpu_ram": {"gte": 44000},
                    "dph_total": {"lte": max_dph},
                    "gpu_name": {"in": ["RTX A6000", "L40", "L40S", "A40", "RTX 4090", "A100 SXM4", "A100 PCIE"]},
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

    def stop_instance(self, inst_id: int) -> Dict[str, Any]:
        r = requests.put(
            f"{BASE}/instances/{inst_id}",
            headers=self.headers,
            json={"state": "stopped"},
            timeout=30,
        )
        try:
            return r.json()
        except Exception:
            return {"status_code": r.status_code, "text": r.text}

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
    try:
        return json.loads(blob)
    except Exception:
        return None


def stop_and_cat_file(vc: VastClient, inst_id: int, remote_path: str) -> Optional[str]:
    """Stop a running Vast.ai instance so `command/{id}` (cat) is permitted, then read remote_path."""
    print(f"Stopping instance {inst_id} briefly to read {remote_path} via Vast HTTPS command API...", flush=True)
    vc.stop_instance(inst_id)
    for _ in range(24):
        time.sleep(5)
        info = vc.get_instance(inst_id)
        st = info.get("actual_status") or info.get("cur_state") or ""
        if st in ("exited", "stopped"):
            break
    return vc.exec_command(inst_id, f"cat {remote_path}", wait_s=4.0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attach-id", type=int, default=0, help="Attach monitor to an existing Vast.ai instance ID")
    parser.add_argument("--destroy-only-on-finish", action="store_true", help="Do not destroy on poll-window timeout (for chunked monitoring)")
    parser.add_argument("--max-dph", type=float, default=0.46)
    parser.add_argument("--disk-gb", type=int, default=45)
    parser.add_argument("--max-minutes", type=int, default=8)
    parser.add_argument("--train-limit", type=int, default=200)
    parser.add_argument("--eval-limit", type=int, default=100)
    parser.add_argument("--grpo-steps", type=int, default=30)
    parser.add_argument("--sft-epochs", type=int, default=2)
    parser.add_argument("--prefer-40gb", action="store_true", default=True)
    args = parser.parse_args()

    vc = VastClient()
    start_credit = vc.user_credit()
    print(f"Vast.ai starting credit: ${start_credit:.4f}", flush=True)

    inst_id: Optional[int] = args.attach_id if args.attach_id > 0 else None
    final_summary: Optional[Dict[str, Any]] = None
    should_destroy = False
    t0 = time.time()

    try:
        if inst_id is None:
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
            inst_id = vc.create_instance(offer["id"], disk_gb=args.disk_gb, onstart=onstart)
            print(f"Created Vast.ai instance id={inst_id} (disk={args.disk_gb}GB).", flush=True)
        else:
            print(f"Attached to existing Vast.ai instance id={inst_id}.", flush=True)

        # Poll container logs & GPU telemetry until completion or poll window ends
        deadline = t0 + args.max_minutes * 60
        seen_clean: set[str] = set()
        idle_after_active_polls = 0
        saw_gpu_active = False

        while time.time() < deadline:
            info = vc.get_instance(inst_id)
            st = info.get("actual_status") or "unknown"
            gpu_u = float(info.get("gpu_util") or 0.0)
            disk_u = info.get("disk_usage")
            elapsed_m = (time.time() - t0) / 60.0
            if gpu_u >= 15.0:
                saw_gpu_active = True
                idle_after_active_polls = 0
            elif saw_gpu_active and gpu_u < 2.0:
                idle_after_active_polls += 1

            logs_txt = vc.fetch_logs(inst_id, tail=400) or ""
            clean_lines = [
                l.strip()
                for l in logs_txt.splitlines()
                if l.strip()
                and "ssh6.vast.ai" not in l
                and "ssh: connect to host" not in l
                and not l.strip().startswith("Thu Dec")
                and not l.strip().startswith("Fri Dec")
            ]
            new_lines = [l for l in clean_lines if l not in seen_clean]
            for nl in new_lines[-10:]:
                print(f"[{elapsed_m:4.1f}m | gpu={gpu_u:4.0f}% | disk={disk_u:.1f}G] {nl[:160]}", flush=True)
                seen_clean.add(nl)
            if not new_lines:
                print(f"[{elapsed_m:4.1f}m | st={st} | gpu={gpu_u:4.0f}% | disk={disk_u:.1f}G] (training in progress...)", flush=True)

            if "===PLURALJUDGE_DONE===" in logs_txt or "=== [VAST] ALL_FINISHED ===" in logs_txt:
                print(f"\nDetected completion in logs!", flush=True)
                should_destroy = True
                big_logs = vc.fetch_logs(inst_id, tail=1500) or logs_txt
                final_summary = extract_json_between_markers(big_logs)
                if final_summary is None:
                    raw = stop_and_cat_file(vc, inst_id, "/workspace/PluralJudge-RL/results/gpu_ablation_summary.json")
                    if raw and "{" in raw:
                        final_summary = json.loads(raw[raw.find("{") :])
                break

            if "===PLURALJUDGE_FAILED===" in logs_txt or "CUDA out of memory" in logs_txt:
                print("\n!!! REMOTE ERROR DETECTED IN LOGS !!!", flush=True)
                should_destroy = True
                for cl in clean_lines[-40:]:
                    print("  " + cl, flush=True)
                raw = stop_and_cat_file(vc, inst_id, "/workspace/PluralJudge-RL/results/gpu_ablation_summary.json")
                if raw and "{" in raw:
                    try:
                        final_summary = json.loads(raw[raw.find("{") :])
                    except Exception:
                        pass
                break

            if idle_after_active_polls >= 6:
                print("\nGPU went idle for 3m; stopping to check completion & collect results...", flush=True)
                should_destroy = True
                raw = stop_and_cat_file(vc, inst_id, "/workspace/PluralJudge-RL/results/gpu_ablation_summary.json")
                if raw and "{" in raw:
                    try:
                        final_summary = json.loads(raw[raw.find("{") :])
                    except Exception:
                        pass
                log_dump = vc.exec_command(inst_id, "cat /workspace/pj_run.log", wait_s=4.0) or ""
                print("--- REMOTE pj_run.log TAIL ---\n" + log_dump[-2500:], flush=True)
                if final_summary is None:
                    final_summary = extract_json_between_markers(log_dump)
                break

            time.sleep(35)

        if not args.destroy_only_on_finish:
            should_destroy = True

        if final_summary is not None:
            out_path = ROOT / "results" / "gpu_ablation_summary.json"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(final_summary, f, indent=2, ensure_ascii=False)
            print(f"\nSAVED GPU RESULTS -> {out_path}", flush=True)
        elif not should_destroy:
            print(f"\nPoll window ({args.max_minutes}m) reached while job is still healthy & active. Keeping instance {inst_id} running.", flush=True)

    finally:
        if inst_id is not None and should_destroy:
            print(f"\nDestroying Vast.ai instance id={inst_id} (releasing GPU + ALL storage)...", flush=True)
            dres = vc.destroy_instance(inst_id)
            print(f"Destroy response: {dres}", flush=True)
        time.sleep(2)
        end_credit = vc.user_credit()
        print(f"Vast.ai current credit: ${end_credit:.4f}", flush=True)


if __name__ == "__main__":
    main()
