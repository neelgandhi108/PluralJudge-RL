"""Cached, budget-capped, concurrent OpenRouter API client for PluralJudge-RL."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import requests
from dotenv import load_dotenv

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class BudgetExceededError(RuntimeError):
    """Raised when cumulative API spend would exceed the configured safety budget."""


class OpenRouterClient:
    """Thread-safe OpenRouter client with disk caching and strict USD spend tracking."""

    def __init__(
        self,
        cache_dir: str | Path = "data/cache/openrouter",
        max_budget_usd: float = 1.50,
        timeout_s: float = 25.0,
        max_retries: int = 4,
    ) -> None:
        load_dotenv()
        self.api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY not found in environment or .env")

        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_budget_usd = max_budget_usd
        self.timeout_s = timeout_s
        self.max_retries = max_retries

        self._lock = threading.Lock()
        self.session_spend_usd = 0.0
        self.cache_hits = 0
        self.api_calls = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0

    def _cache_key(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float,
        max_tokens: int,
        rollout_idx: int = 0,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "messages": messages,
                "temperature": round(temperature, 4),
                "max_tokens": max_tokens,
                "rollout_idx": rollout_idx,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def chat(
        self,
        model: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
        max_tokens: int = 450,
        rollout_idx: int = 0,
        use_cache: bool = True,
    ) -> Dict[str, Any]:
        """Execute a single chat completion call with disk caching and retries."""
        key = self._cache_key(model, messages, temperature, max_tokens, rollout_idx)
        cpath = self._cache_path(key)

        if use_cache and cpath.exists():
            try:
                with open(cpath, "r", encoding="utf-8") as f:
                    cached = json.load(f)
                with self._lock:
                    self.cache_hits += 1
                cached["from_cache"] = True
                return cached
            except Exception:
                pass

        with self._lock:
            if self.session_spend_usd >= self.max_budget_usd:
                raise BudgetExceededError(
                    f"Session spend ${self.session_spend_usd:.4f} reached cap ${self.max_budget_usd:.4f}"
                )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/neelgandhi108/PluralJudge-RL",
            "X-Title": "PluralJudge-RL Pilot Experiment",
        }
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                t0 = time.time()
                resp = requests.post(
                    OPENROUTER_CHAT_URL,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_s,
                )
                latency = time.time() - t0
                if resp.status_code == 429 or resp.status_code >= 500:
                    wait = min(15.0, (2.0**attempt) + 0.5)
                    time.sleep(wait)
                    last_err = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                    continue
                resp.raise_for_status()
                data = resp.json()
                choice_msg = data["choices"][0]["message"]
                content = choice_msg.get("content") or ""
                usage = data.get("usage") or {}
                cost = float(usage.get("cost") or 0.0)
                ptoks = int(usage.get("prompt_tokens") or 0)
                ctoks = int(usage.get("completion_tokens") or 0)

                record = {
                    "model": model,
                    "content": content,
                    "cost_usd": cost,
                    "prompt_tokens": ptoks,
                    "completion_tokens": ctoks,
                    "latency_s": round(latency, 3),
                    "finish_reason": data["choices"][0].get("finish_reason"),
                    "from_cache": False,
                }

                with self._lock:
                    self.api_calls += 1
                    self.session_spend_usd += cost
                    self.total_prompt_tokens += ptoks
                    self.total_completion_tokens += ctoks

                if use_cache:
                    tmp = cpath.with_suffix(".tmp")
                    with open(tmp, "w", encoding="utf-8") as f:
                        json.dump(record, f, ensure_ascii=False)
                    os.replace(tmp, cpath)

                return record
            except Exception as exc:
                last_err = exc
                time.sleep(min(10.0, (1.5**attempt) + 0.3))

        return {
            "model": model,
            "content": "",
            "cost_usd": 0.0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "latency_s": 0.0,
            "error": str(last_err),
            "from_cache": False,
        }

    def run_batch(
        self,
        tasks: Sequence[Dict[str, Any]],
        max_workers: int = 8,
        progress_cb: Optional[Callable[[int, int], None]] = None,
    ) -> List[Dict[str, Any]]:
        """Execute a batch of chat tasks concurrently, preserving input order."""
        results: List[Optional[Dict[str, Any]]] = [None] * len(tasks)
        done = 0
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            future_to_idx = {
                ex.submit(
                    self.chat,
                    t["model"],
                    t["messages"],
                    t.get("temperature", 0.0),
                    t.get("max_tokens", 450),
                    t.get("rollout_idx", 0),
                    t.get("use_cache", True),
                ): i
                for i, t in enumerate(tasks)
            }
            for fut in as_completed(future_to_idx):
                i = future_to_idx[fut]
                results[i] = fut.result()
                done += 1
                if progress_cb:
                    progress_cb(done, len(tasks))
        return [r for r in results if r is not None]

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "api_calls": self.api_calls,
                "cache_hits": self.cache_hits,
                "session_spend_usd": round(self.session_spend_usd, 6),
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
            }
