import tempfile
import unittest

from threadline.middleware import ContextMiddleware
from threadline.models import ProviderResult, Usage
from threadline.runtime import Runtime


class FakeProvider:
    def complete(self, *, model, system, user):
        return ProviderResult("done", Usage(input_tokens=12, output_tokens=3))


class MiddlewareTests(unittest.TestCase):
    def test_frame_is_bounded_versioned_and_provider_usage_is_preserved(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            runtime.create_session("task", {"secret": "hidden", "fact": "keep"})
            middleware = ContextMiddleware(runtime)
            record = middleware.run(FakeProvider(), model="fake", session_id="task", system="sys", delta="work")
            self.assertEqual(len(record.frame.messages()), 2)
            self.assertIn("STATE_VERSION: 1", record.frame.user)
            self.assertIn("[REDACTED]", record.frame.user)
            self.assertEqual(record.result.usage.input_tokens, 12)
            self.assertEqual(middleware.commit(record, {"fact": "new"}), 2)
