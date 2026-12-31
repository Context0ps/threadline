"""Provider boundary. Only provider-returned usage counts as measured usage."""

from __future__ import annotations

import json
import os
import time
from urllib.error import HTTPError, URLError
import urllib.request
from typing import Protocol

from threadline.models import ProviderResult, Usage


class Provider(Protocol):
    def complete(self, *, model: str, system: str, user: str) -> ProviderResult: ...


class ProviderRequestError(RuntimeError):
    """A safe, actionable provider failure that never includes credentials."""


def _http_error(exc: HTTPError) -> tuple[str, str | None, bool]:
    """Return a credential-free detail, provider code, and whether another attempt is useful."""
    try:
        payload = json.loads(exc.read().decode("utf-8"))
        error = payload.get("error", {}) if isinstance(payload, dict) else {}
        detail = str(error.get("message") or "OpenAI rejected the request.")
        code = error.get("code") or error.get("type")
    except (UnicodeDecodeError, json.JSONDecodeError, OSError):
        detail, code = "OpenAI rejected the request.", None
    code_text = str(code) if code else None
    permanent = code_text in {"insufficient_quota", "billing_hard_limit_reached", "invalid_api_key"}
    return detail, code_text, exc.code in {408, 429, 500, 502, 503, 504} and not permanent


class OpenAIResponsesProvider:
    """Minimal Responses API adapter using stdlib HTTP; inject a key in production."""
    endpoint = "https://api.openai.com/v1/responses"
    _timeout_seconds = 180

    def __init__(self, api_key: str | None = None, max_retries: int = 6):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAIResponsesProvider.")
        if max_retries < 1:
            raise ValueError("max_retries must be at least 1.")
        self.max_retries = max_retries

    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        import random
        body = json.dumps({"model": model, "instructions": system, "input": user, "store": False}).encode()
        delay = 2.0
        last_detail = "unknown provider error"
        rate_limit_retries = 0
        for attempt in range(1, self.max_retries + 1):
            request = urllib.request.Request(self.endpoint, data=body, method="POST", headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:  # nosec B310: fixed HTTPS endpoint
                    raw = json.loads(response.read())
                break
            except HTTPError as exc:
                detail, code, retry = _http_error(exc)
                if exc.code == 429:
                    rate_limit_retries += 1
                suffix = f" ({code})" if code else ""
                last_detail = f"HTTP {exc.code}: {detail}{suffix}"
                if not retry:
                    raise ProviderRequestError(f"OpenAI API {last_detail}") from None
            except URLError as exc:
                last_detail = f"network error: {exc.reason}"
            except TimeoutError:
                last_detail = f"timed out after {self._timeout_seconds}s"
            if attempt == self.max_retries:
                raise ProviderRequestError(f"OpenAI API failed after {self.max_retries} attempts: {last_detail}") from None
            # Exponential backoff with jitter
            jitter = random.uniform(0, 0.3 * delay)
            time.sleep(delay + jitter)
            delay *= 2
        usage = raw.get("usage", {})
        text = raw.get("output_text", "")
        if not text:
            text = "".join(part.get("text", "") for item in raw.get("output", []) for part in item.get("content", []) if part.get("type") == "output_text")
        details = usage.get("output_tokens_details") or {}
        return ProviderResult(text=text, usage=Usage(usage.get("input_tokens"), usage.get("output_tokens"), details.get("reasoning_tokens"), rate_limit_retries), request_id=raw.get("id"), raw=raw)


class OllamaProvider:
    """Local Ollama chat adapter.

    Ollama's evaluation counters are preserved as local runtime token counts.
    They are useful for reproducibility and performance analysis, but are not
    provider-billing evidence because no hosted API is involved.
    """

    def __init__(self, *, base_url: str = "http://127.0.0.1:11434", timeout_seconds: int = 600):
        if not base_url.startswith(("http://", "https://")):
            raise ValueError("Ollama base_url must begin with http:// or https://.")
        if timeout_seconds < 1:
            raise ValueError("Ollama timeout_seconds must be positive.")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def complete(self, *, model: str, system: str, user: str) -> ProviderResult:
        body = json.dumps({
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
        }).encode()
        request = urllib.request.Request(
            f"{self.base_url}/api/chat", data=body, method="POST", headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:  # nosec B310: explicit local/user-supplied Ollama endpoint
                raw = json.loads(response.read())
        except HTTPError as exc:
            detail, code, _ = _http_error(exc)
            suffix = f" ({code})" if code else ""
            raise ProviderRequestError(f"Ollama HTTP {exc.code}: {detail}{suffix}") from None
        except (URLError, TimeoutError) as exc:
            raise ProviderRequestError(f"Ollama request failed: {type(exc).__name__}.") from None
        message = raw.get("message") if isinstance(raw, dict) else None
        text = message.get("content", "") if isinstance(message, dict) else ""
        if not isinstance(text, str):
            raise ProviderRequestError("Ollama returned a response without text content.")
        return ProviderResult(
            text=text,
            usage=Usage(raw.get("prompt_eval_count"), raw.get("eval_count")),
            request_id=str(raw.get("created_at")) if raw.get("created_at") else None,
            raw=raw,
        )
