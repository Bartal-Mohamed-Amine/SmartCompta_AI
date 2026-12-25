"""
SmartCompta AI — Gemini API Client with Strict Mode and Disk Caching
Handles LLM calls to Google Gemini with:
- Zero-fakery strict mode (refuses mock/fallback responses by default)
- Configurable model name via GEMINI_MODEL env var (default: gemini-3.5-flash-lite)
- Loud failure on model-not-found (HTTP 404) or API failures
- Disk-based persistent caching with provenance tags (source: "real" | "mock")
- Rate limiting (<= 15 requests/minute)
"""

import os
import json
import time
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List

import requests

from src.utils.config import DATA_DIR, PROJECT_ROOT

CACHE_DIR = DATA_DIR / "cache"
CACHE_FILE = CACHE_DIR / "gemini_cache.json"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class GeminiError(Exception):
    """Base exception for Gemini client."""
    pass


class GeminiAuthError(GeminiError):
    """Raised when API key is missing or invalid in strict mode."""
    pass


class GeminiAPIError(GeminiError):
    """Raised when an API call fails in strict mode."""
    pass


class GeminiModelNotFoundError(GeminiAPIError):
    """Raised when the configured Gemini model is not found or unavailable."""
    pass


class NonRealCacheEntryError(GeminiError):
    """Raised when a benchmark encounters a non-real cache entry."""
    pass


def _load_env_file():
    """Load key-value pairs from .env if present."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        try:
            with open(env_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip('"').strip("'")
                        if k not in os.environ:
                            os.environ[k] = v
        except Exception:
            pass


class RateLimiter:
    """Rate limiter ensuring <= max_requests per window_seconds."""

    def __init__(self, max_requests: int = 12, window_seconds: float = 60.0, min_spacing: float = 4.8):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.min_spacing = min_spacing
        self.timestamps: List[float] = []

    def wait_if_needed(self):
        now = time.time()
        self.timestamps = [t for t in self.timestamps if now - t < self.window_seconds]
        if len(self.timestamps) >= self.max_requests:
            sleep_time = self.window_seconds - (now - self.timestamps[0]) + 1.0
            if sleep_time > 0:
                print(f"  [RateLimiter] Window limit ({self.max_requests} req/{self.window_seconds:.0f}s) reached. Sleeping {sleep_time:.1f}s...")
                time.sleep(sleep_time)
        # Pace calls evenly to stay safely under free-tier RPM/TPM limits
        if self.timestamps:
            since_last = time.time() - self.timestamps[-1]
            if since_last < self.min_spacing:
                time.sleep(self.min_spacing - since_last)
        self.timestamps.append(time.time())


class GeminiClient:
    """
    Client for Google Gemini REST API with strict-mode provenance and caching.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        cache_file: Optional[Path] = None,
        strict_mode: Optional[bool] = None,
    ):
        _load_env_file()
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name or os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.cache_file = Path(cache_file or CACHE_FILE)
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)

        if strict_mode is not None:
            self.strict_mode = strict_mode
        else:
            env_strict = os.environ.get("SMARTCOMPTA_STRICT_GEMINI", "1").strip().lower()
            self.strict_mode = env_strict not in ("0", "false", "no")

        self.cache: Dict[str, Dict[str, Any]] = self._load_cache()
        self.call_count = 0
        self.cache_hit_count = 0
        self.failed_call_count = 0
        self.last_prompt_hash: Optional[str] = None
        self.has_api_key = bool(self.api_key) and not self.api_key.startswith("mock_")
        self.rate_limiter = RateLimiter(max_requests=12, window_seconds=60.0, min_spacing=4.8)

    def _load_cache(self) -> Dict[str, Dict[str, Any]]:
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                    normalized = {}
                    for k, v in raw.items():
                        if isinstance(v, dict):
                            normalized[k] = v
                        else:
                            normalized[k] = {
                                "source": "unverified",
                                "model": self.model_name,
                                "timestamp": "",
                                "response_text": str(v),
                            }
                    return normalized
            except Exception:
                return {}
        return {}

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.cache, f, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"  [WARN] Failed to save Gemini cache: {e}")

    def hash_request(self, prompt: str, system_instruction: str = "", temperature: float = 0.0) -> str:
        content = f"{self.model_name}||{temperature}||{system_instruction}||{prompt}"
        return hashlib.sha256(content.encode("utf-8")).hexdigest()

    def generate_content(
        self,
        prompt: str,
        system_instruction: str = "",
        temperature: float = 0.0,
        response_mime_type: str = "application/json",
    ) -> str:
        """
        Generate content from Gemini with strict-mode checking and disk caching.
        """
        req_hash = self.hash_request(prompt, system_instruction, temperature)
        self.last_prompt_hash = req_hash

        # Check cache
        if req_hash in self.cache:
            entry = self.cache[req_hash]
            source = entry.get("source", "unverified")
            if self.strict_mode and source != "real":
                raise NonRealCacheEntryError(
                    f"Refusing cache entry {req_hash[:12]} with non-real source '{source}'. "
                    "Benchmark runs strictly require live API provenance (source='real')."
                )
            self.cache_hit_count += 1
            return entry.get("response_text", "")

        # Strict mode check: API key must be provided
        if self.strict_mode and (not self.api_key or self.api_key.startswith("mock_")):
            self.failed_call_count += 1
            raise GeminiAuthError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
                "In strict mode (zero-fakery), the benchmark cannot run without a valid API key. "
                "Set GEMINI_API_KEY in your environment or Google Colab secrets."
            )

        # Call live API if key is present
        if self.api_key and not self.api_key.startswith("mock_"):
            try:
                response_text = self._call_gemini_api_with_retry(
                    prompt, system_instruction, temperature, response_mime_type=response_mime_type
                )
                self.call_count += 1
                self.cache[req_hash] = {
                    "source": "real",
                    "model": self.model_name,
                    "temperature": temperature,
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "prompt_hash": req_hash,
                    "response_text": response_text,
                }
                self._save_cache()
                return response_text
            except GeminiModelNotFoundError:
                self.failed_call_count += 1
                raise
            except Exception as e:
                self.failed_call_count += 1
                if self.strict_mode:
                    raise GeminiAPIError(f"Gemini API request failed in strict mode: {e}") from e
                print(f"  [WARN] Gemini API call failed in non-strict mode: {e}")

        # Non-strict mode fallback (UNIT TESTS ONLY)
        if not self.strict_mode:
            # Never cached: a mock written to the shared cache could later be read as a real answer.
            return self._simulate_test_response(prompt)

        self.failed_call_count += 1
        raise GeminiAPIError("Failed to obtain a valid Gemini response in strict mode.")

    def _call_gemini_api_with_retry(
        self, prompt: str, system_instruction: str, temperature: float, max_retries: int = 6,
        response_mime_type: str = "application/json",
    ) -> str:
        """Call Gemini API with rate limiting and retry on transient 429/503 errors."""
        last_exc = None
        for attempt in range(max_retries):
            self.rate_limiter.wait_if_needed()
            try:
                return self._call_gemini_api(prompt, system_instruction, temperature, response_mime_type)
            except GeminiModelNotFoundError:
                raise
            except requests.HTTPError as e:
                last_exc = e
                status = e.response.status_code if e.response is not None else 0
                err_text = (e.response.text or "").lower() if e.response is not None else ""
                if status == 429 and ("per day" in err_text or "daily" in err_text):
                    raise GeminiAPIError(
                        f"Daily quota exhausted for model '{self.model_name}' (HTTP 429): {e.response.text}"
                    ) from e
                if status in (429, 503) and attempt < max_retries - 1:
                    retry_after = 0
                    if e.response is not None:
                        ra = e.response.headers.get("Retry-After")
                        if ra and ra.isdigit():
                            retry_after = int(ra)
                    base_wait = 65 if status == 429 else 30 * (attempt + 1)
                    wait_s = max(retry_after, min(base_wait, 120))
                    print(f"  [GeminiClient] HTTP {status} transient error (attempt {attempt + 1}/{max_retries}); retrying in {wait_s}s...")
                    time.sleep(wait_s)
                    continue
                raise
            except Exception as e:
                last_exc = e
                if attempt < max_retries - 1:
                    time.sleep(10)
                    continue
                raise
        raise last_exc

    def _call_gemini_api(
        self, prompt: str, system_instruction: str, temperature: float, response_mime_type: str = "application/json"
    ) -> str:
        """Call Google Generative Language REST API using x-goog-api-key header."""
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )

        body: Dict[str, Any] = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "responseMimeType": response_mime_type,
            }
        }
        if system_instruction:
            body["systemInstruction"] = {
                "parts": [{"text": system_instruction}]
            }

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": self.api_key or "",
        }
        resp = requests.post(url, headers=headers, json=body, timeout=60)

        if resp.status_code == 404 or "not found" in resp.text.lower() or "no longer available" in resp.text.lower():
            raise GeminiModelNotFoundError(
                f"Model '{self.model_name}' not found or unavailable (HTTP {resp.status_code}): {resp.text}"
            )

        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise ValueError(f"No candidates returned: {data}")
        parts = candidates[0].get("content", {}).get("parts", [])
        if not parts:
            raise ValueError(f"No content parts in candidate: {candidates[0]}")
        return parts[0].get("text", "")

    def _simulate_test_response(self, prompt: str) -> str:
        """
        Lightweight mock response exclusively for non-strict unit tests.
        Tagged with source='mock' so the benchmark strictly refuses it.
        """
        return json.dumps({
            "supplier_name": "TEST SUPPLIER",
            "supplier_identifier": "RC-TEST-CASABLANCA",
            "invoice_number": "TEST-001",
            "invoice_date": "2026-01-01",
            "due_date": "2026-01-31",
            "total_ht": "100.00",
            "vat_rate": "0.20",
            "vat_amount": "20.00",
            "total_ttc": "120.00",
            "payment_method": "BANK_TRANSFER",
            "payment_method_explicit": True,
            "payment_reference": "VIR-TEST",
        })

    def get_provenance(self) -> Dict[str, Any]:
        """Return execution provenance for reproducibility and verification."""
        return {
            "model_name": self.model_name,
            "strict_mode": self.strict_mode,
            "real_api_calls": self.call_count,
            "cache_hits": self.cache_hit_count,
            "failed_calls": self.failed_call_count,
            "last_prompt_hash": self.last_prompt_hash,
        }
