import tempfile
import unittest

from threadline.mcp import dispatch
from threadline.runtime import Runtime


class McpTests(unittest.TestCase):
    def test_standard_tool_list_and_call(self):
        with tempfile.TemporaryDirectory() as directory:
            runtime = Runtime(directory)
            initialized = dispatch(runtime, "initialize", {})
            self.assertIn("tools", initialized["capabilities"])
            tools = dispatch(runtime, "tools/list", {})["tools"]
            self.assertTrue(all("inputSchema" in tool for tool in tools))
            result = dispatch(runtime, "tools/call", {"name": "threadline_create_session", "arguments": {"session_id": "a"}})
            self.assertEqual(result["version"], 1)
            remembered = dispatch(runtime, "tools/call", {"name": "threadline_remember", "arguments": {"session_id": "a", "source": "test", "facts": [{"subject": "alex", "predicate": "role", "value": "owner"}]}})
            self.assertEqual(remembered["facts"][0]["value"], "owner")
            recalled = dispatch(runtime, "tools/call", {"name": "threadline_recall", "arguments": {"session_id": "a", "query": "What is Alex's role?"}})
            self.assertEqual(recalled["facts"][0]["subject"], "alex")
