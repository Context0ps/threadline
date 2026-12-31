import io
import json
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from threadline.providers import OllamaProvider, OpenAIResponsesProvider, ProviderRequestError


class ProviderTests(unittest.TestCase):
    def test_http_error_is_safe_and_actionable(self):
        error = HTTPError(
            "https://api.openai.com/v1/responses",
            429,
            "Too Many Requests",
            None,
            io.BytesIO(b'{"error":{"message":"Quota exceeded","code":"insufficient_quota"}}'),
        )
        provider = OpenAIResponsesProvider(api_key="test-key")
        with patch("urllib.request.urlopen", side_effect=error):
            with self.assertRaisesRegex(ProviderRequestError, "HTTP 429: Quota exceeded"):
                provider.complete(model="test", system="s", user="u")

    def test_timeout_retries_then_returns_provider_usage(self):
        payload = json.dumps({"output_text": "ok", "usage": {"input_tokens": 4, "output_tokens": 1}, "id": "resp_1"}).encode()

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return payload

        calls = {"count": 0}

        def urlopen(request, timeout):
            calls["count"] += 1
            if calls["count"] < 3:
                raise TimeoutError("timed out")
            self.assertEqual(timeout, 180)
            return Response()

        provider = OpenAIResponsesProvider(api_key="test-key")
        with patch("urllib.request.urlopen", side_effect=urlopen), patch("threadline.providers.time.sleep") as sleep:
            result = provider.complete(model="test", system="s", user="u")
        self.assertEqual(calls["count"], 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertEqual(result.text, "ok")
        self.assertEqual(result.usage.input_tokens, 4)

    def test_successful_response_records_rate_limit_retries(self):
        payload = json.dumps({"output_text": "ok", "usage": {"input_tokens": 4, "output_tokens": 1}, "id": "resp_1"}).encode()

        class Response:
            def __enter__(self): return self
            def __exit__(self, *args): return False
            def read(self): return payload

        rate_limited = HTTPError(
            "https://api.openai.com/v1/responses", 429, "Too Many Requests", None,
            io.BytesIO(b'{"error":{"message":"Retry later","code":"rate_limit_exceeded"}}'),
        )
        provider = OpenAIResponsesProvider(api_key="test-key")
        with patch("urllib.request.urlopen", side_effect=[rate_limited, Response()]), patch("threadline.providers.time.sleep"):
            result = provider.complete(model="test", system="s", user="u")
        self.assertEqual(result.usage.rate_limit_retries, 1)

    def test_exhausted_timeout_is_actionable(self):
        provider = OpenAIResponsesProvider(api_key="test-key")
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")), patch("threadline.providers.time.sleep"):
            with self.assertRaisesRegex(ProviderRequestError, "failed after 6 attempts: timed out after 180s"):
                provider.complete(model="test", system="s", user="u")

    def test_ollama_provider_uses_local_chat_and_returns_runtime_usage(self):
        payload = json.dumps({
            "created_at": "2026-10-20T00:00:00Z",
            "message": {"role": "assistant", "content": "local answer"},
            "prompt_eval_count": 12,
            "eval_count": 4,
        }).encode()

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return payload

        with patch("urllib.request.urlopen", return_value=Response()) as urlopen:
            result = OllamaProvider().complete(model="gemma4:latest", system="s", user="u")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "http://127.0.0.1:11434/api/chat")
        self.assertEqual(result.text, "local answer")
        self.assertEqual(result.usage.input_tokens, 12)
        self.assertEqual(result.usage.output_tokens, 4)

    def test_ollama_rejects_non_http_base_url(self):
        with self.assertRaisesRegex(ValueError, "must begin"):
            OllamaProvider(base_url="file:///tmp/ollama")
