"""Explicit Volcengine Coding Plan structured JSON client with multi-key load-balanced pool & thinking toggle.

Supports:
1. Automatic multi-key round-robin & least-busy striping across `ARK_API_KEY`, `ARK_API_KEY_2`..`ARK_API_KEY_8`
   (plus optional `ARK_API_KEYS` comma list and optional per-slot `ARK_API_URL_N` / `ARK_API_MODEL_N`),
   eliminating single-account concurrent `thinking=True` throttling with zero inter-model chat overhead.
2. Automatic failover across healthy keys in the pool (and optional `BACKUP_LLM_KEY`) on HTTP 402/429/5xx.
"""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import re
from threading import Lock, Semaphore
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

try:
    import urllib3 as _urllib3
    _LLM_KEEPALIVE_POOL = _urllib3.PoolManager(
        num_pools=8,
        maxsize=16,
        retries=False,
        cert_reqs="CERT_REQUIRED",
        ca_certs=os.environ.get("SSL_CERT_FILE") or None,
    )
except Exception:
    _LLM_KEEPALIVE_POOL = None

CODING_PLAN_URL = "https://ark.cn-beijing.volces.com/api/coding/v3/chat/completions"
BOHRIUM_GATEWAY_URL = "https://open.bohrium.com/openapi/model-gateway/v1/chat/completions"
DEFAULT_MODEL = "deepseek-v4-pro"
BOHRIUM_PRO_MODEL = "deepseek-v4-pro-0813"
_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.I)


def normalize_chat_completions_url(url: str) -> str:
    """Auto-complete base gateway URLs like `.../model-gateway/v1` to `.../v1/chat/completions`."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return CODING_PLAN_URL
    if not u.endswith("/chat/completions"):
        u = f"{u}/chat/completions"
    return u


def normalize_model_for_endpoint(model: str, url: str) -> str:
    """Bohrium model-gateway requires versioned `deepseek-v4-pro-0813` for `deepseek-v4-pro`."""
    m = (model or DEFAULT_MODEL).strip()
    if "open.bohrium.com/openapi/model-gateway" in url and m == "deepseek-v4-pro":
        return BOHRIUM_PRO_MODEL
    return m


def _read_env_var(name: str) -> str:
    val = (os.environ.get(name) or "").strip().strip('"').strip("'")
    if val:
        return val
    for candidate in (Path.home() / ".env", Path.home() / "env.txt", Path(".env")):
        if not candidate.is_file():
            continue
        for line in candidate.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("export "):
                s = s[7:].strip()
            if s.startswith(f"{name}="):
                v = s.split("=", 1)[1].strip().strip('"').strip("'")
                if v:
                    return v
    return ""


def resolve_ark_key() -> str:
    key = _read_env_var("ARK_API_KEY")
    if key:
        return key
    raise RuntimeError("ARK_API_KEY not found in environment, ~/.env, or ~/env.txt")


def resolve_llm_endpoint_pool(
    *,
    primary_key: str | None = None,
    primary_url: str | None = None,
    primary_model: str | None = None,
) -> list[dict]:
    """Build deduplicated list of `{key, url, model}` endpoints from ARK_API_KEY, ARK_API_KEY_2..8, ARK_API_KEYS."""
    base_url = normalize_chat_completions_url(primary_url or _read_env_var("INDICHAIN_CODING_URL") or CODING_PLAN_URL)
    base_model = (primary_model or _read_env_var("INDICATOR_MODEL") or DEFAULT_MODEL).strip()

    pool: list[dict] = []
    seen_keys: set[str] = set()

    def _add_slot(k: str, u: str = "", m: str = "") -> None:
        ks = (k or "").strip().strip('"').strip("'")
        if not ks or ks in seen_keys:
            return
        seen_keys.add(ks)
        norm_u = normalize_chat_completions_url(u or base_url)
        norm_m = normalize_model_for_endpoint(m or base_model, norm_u)
        pool.append({
            "key": ks,
            "url": norm_u,
            "model": norm_m,
            "in_flight": 0,
            "exhausted": False,
        })

    _add_slot(primary_key or _read_env_var("ARK_API_KEY"), base_url, base_model)
    for idx in range(2, 9):
        k_n = _read_env_var(f"ARK_API_KEY_{idx}")
        if k_n:
            u_n = _read_env_var(f"ARK_API_URL_{idx}")
            m_n = _read_env_var(f"ARK_API_MODEL_{idx}")
            _add_slot(k_n, u_n, m_n)

    # Dedicated Bohrium model-gateway slots (`BOHRIUM_LLM_KEY_1`..`BOHRIUM_LLM_KEY_6`) auto-bind to Bohrium gateway + deepseek-v4-pro-0813
    for idx in range(1, 7):
        bk_n = _read_env_var(f"BOHRIUM_LLM_KEY_{idx}")
        if bk_n:
            bu_n = _read_env_var(f"BOHRIUM_LLM_URL_{idx}") or BOHRIUM_GATEWAY_URL
            bm_n = _read_env_var(f"BOHRIUM_LLM_MODEL_{idx}") or BOHRIUM_PRO_MODEL
            _add_slot(bk_n, bu_n, bm_n)

    csv_keys = _read_env_var("ARK_API_KEYS")
    if csv_keys:
        for part in csv_keys.split(","):
            _add_slot(part, base_url, base_model)

    if not pool:
        raise RuntimeError("No ARK_API_KEY configured in environment, ~/.env, or ~/env.txt")
    return pool


def extract_json_value(text: str):
    raw = (text or "").strip()
    if not raw:
        raise ValueError("empty LLM reply")
    candidates = [m.group(1).strip() for m in _FENCE_RE.finditer(raw)] + [raw]
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
        for idx, ch in enumerate(cand):
            if ch not in "{[":
                continue
            try:
                obj, _ = decoder.raw_decode(cand[idx:])
                return obj
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no valid JSON found in reply: {raw[:240]}")


class CodingPlanLLM:
    """Thread-safe multi-key Volcengine Coding Plan client with least-busy key striping & thinking toggle."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        workers: int | None = None,
        timeout: int = 360,
    ) -> None:
        self._pool = resolve_llm_endpoint_pool(
            primary_key=api_key,
            primary_url=base_url,
            primary_model=model,
        )
        self.api_key = self._pool[0]["key"]
        self.url = self._pool[0]["url"]
        self.model = self._pool[0]["model"]
        self.backup_key = _read_env_var("BACKUP_LLM_KEY")
        self.backup_url = (_read_env_var("BACKUP_LLM_URL") or "https://ark.cn-beijing.volces.com/api/v3/chat/completions").strip()
        self.backup_model = (_read_env_var("BACKUP_LLM_MODEL") or self.model).strip()

        n_keys = len(self._pool)
        default_w = max(4, min(12, n_keys * 3))
        w = workers or int(os.environ.get("INDICATOR_MODEL_WORKERS") or str(default_w))
        self.timeout = timeout
        self._slots = Semaphore(max(1, w))
        self._lock = Lock()
        self._rr_cursor = 0
        self.stats = {
            "endpoint": self.url,
            "model": self.model,
            "key_pool_size": n_keys,
            "calls_per_slot": [0] * n_keys,
            "calls": 0,
            "thinking_calls": 0,
            "fast_calls": 0,
            "retries": 0,
            "rate_limits": 0,
            "failovers": 0,
            "prompt_chars": 0,
            "reply_chars": 0,
            "reasoning_chars": 0,
            "total_model_seconds": 0.0,
        }

    def _acquire_best_slot(self, avoid_idx: int | None = None) -> int:
        """Pick the healthy key slot with fewest in-flight requests (round-robin tie-breaking)."""
        with self._lock:
            n = len(self._pool)
            candidates = [
                i for i in range(n)
                if not self._pool[i]["exhausted"] and (avoid_idx is None or n == 1 or i != avoid_idx)
            ]
            if not candidates:
                candidates = list(range(n))
            best_i = min(
                candidates,
                key=lambda i: (self._pool[i]["in_flight"], (i - self._rr_cursor) % n),
            )
            self._rr_cursor = (best_i + 1) % n
            self._pool[best_i]["in_flight"] += 1
            return best_i

    def _release_slot(self, slot_idx: int) -> None:
        with self._lock:
            self._pool[slot_idx]["in_flight"] = max(0, self._pool[slot_idx]["in_flight"] - 1)

    def ask_text(self, prompt: str, *, system: str = "", thinking: bool = True) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self._chat(messages, thinking=thinking)

    def ask_json(
        self,
        prompt: str,
        *,
        thinking: bool = True,
        system: str = "Return strictly valid JSON only. No markdown prose outside JSON.",
    ):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        reply = self._chat(messages, thinking=thinking)
        try:
            return extract_json_value(reply)
        except ValueError:
            repair_msgs = messages + [
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "Your previous output was not valid JSON. Output ONLY the valid JSON object now."},
            ]
            repaired = self._chat(repair_msgs, thinking=False)
            return extract_json_value(repaired)

    def _chat(self, messages: list[dict], *, thinking: bool = True) -> str:
        use_thinking = thinking
        p_chars = sum(len(str(m.get("content") or "")) for m in messages)
        delay = 4.0
        last_err: Exception | None = None
        use_backup = False
        last_slot: int | None = None

        for attempt in range(16):
            slot_idx = self._acquire_best_slot(avoid_idx=last_slot if attempt > 0 else None)
            last_slot = slot_idx
            slot = self._pool[slot_idx]
            active_url = self.backup_url if (use_backup and self.backup_key) else slot["url"]
            active_key = self.backup_key if (use_backup and self.backup_key) else slot["key"]
            active_model = self.backup_model if (use_backup and self.backup_key) else slot["model"]

            temp = 1 if ("kimi" in active_model.casefold() and use_thinking) else 0
            payload_dict: dict[str, object] = {
                "model": active_model,
                "messages": messages,
                "temperature": temp,
                "max_tokens": 16384 if use_thinking else 4096,
            }
            if "volces.com" in active_url or "open.bohrium.com" in active_url:
                payload_dict["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            body = json.dumps(payload_dict).encode("utf-8")

            t0 = time.monotonic()
            try:
                with self._slots:
                    hdrs = {
                        "Authorization": f"Bearer {active_key}",
                        "Content-Type": "application/json",
                    }
                    if _LLM_KEEPALIVE_POOL is not None:
                        try:
                            u_resp = _LLM_KEEPALIVE_POOL.request(
                                "POST",
                                active_url,
                                body=body,
                                headers=hdrs,
                                timeout=_urllib3.Timeout(connect=15.0, read=float(self.timeout)),
                            )
                        except Exception as u_exc:
                            raise URLError(str(u_exc)) from u_exc
                        if u_resp.status >= 400:
                            raise HTTPError(active_url, int(u_resp.status), f"HTTP {u_resp.status}", u_resp.headers, BytesIO(u_resp.data or b""))
                        payload = json.loads((u_resp.data or b"").decode("utf-8"))
                    else:
                        req = Request(active_url, data=body, headers=hdrs, method="POST")
                        with urlopen(req, timeout=self.timeout) as resp:
                            payload = json.loads(resp.read().decode("utf-8"))
                dt = time.monotonic() - t0
                msg = payload["choices"][0]["message"]
                content = str(msg.get("content") or "")
                reasoning = str(msg.get("reasoning_content") or "")
                with self._lock:
                    self.stats["calls"] += 1
                    self.stats["calls_per_slot"][slot_idx] += 1
                    if use_thinking:
                        self.stats["thinking_calls"] += 1
                    else:
                        self.stats["fast_calls"] += 1
                    self.stats["prompt_chars"] += p_chars
                    self.stats["reply_chars"] += len(content)
                    self.stats["reasoning_chars"] += len(reasoning)
                    self.stats["total_model_seconds"] = round(self.stats["total_model_seconds"] + dt, 3)
                return content
            except HTTPError as exc:
                last_err = exc
                if exc.code in (401, 402, 403):
                    with self._lock:
                        self._pool[slot_idx]["exhausted"] = True
                        if any(not s["exhausted"] for s in self._pool):
                            self.stats["failovers"] += 1
                            continue
                    if self.backup_key and not use_backup:
                        use_backup = True
                        with self._lock:
                            self.stats["failovers"] += 1
                        continue
                    raise RuntimeError(f"All configured LLM key slots rejected/exhausted (HTTP {exc.code})") from exc
                if exc.code < 500 and exc.code not in (408, 429):
                    raise
                if attempt >= 3 and self.backup_key and not use_backup and len(self._pool) == 1:
                    use_backup = True
                    with self._lock:
                        self.stats["failovers"] += 1
                with self._lock:
                    self.stats["retries"] += 1
                    if exc.code == 429:
                        self.stats["rate_limits"] += 1
            except (URLError, TimeoutError, OSError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt >= 3 and self.backup_key and not use_backup and len(self._pool) == 1:
                    use_backup = True
                    with self._lock:
                        self.stats["failovers"] += 1
                with self._lock:
                    self.stats["retries"] += 1
            finally:
                self._release_slot(slot_idx)
            # When rotating immediately to an alternate fresh key in the pool on 429/5xx, skip long sleep on first rotation
            if len(self._pool) > 1 and attempt < len(self._pool):
                time.sleep(0.5)
            else:
                time.sleep(min(delay, 60.0))
                delay *= 1.6
        raise RuntimeError(f"Coding Plan LLM unavailable after retries: {last_err}")
