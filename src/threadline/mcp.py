"""Small JSON-RPC-over-stdio MCP-compatible tool host for local development."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from threadline.middleware import ContextMiddleware
from threadline.memory import FactDraft, SemanticMemory
from threadline.runtime import Runtime


def dispatch(runtime: Runtime, method: str, params: dict[str, Any]) -> Any:
    if method == "initialize":
        return {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "threadline", "version": "0.1.0"}}
    if method == "tools/list":
        return {"tools": [
            {"name": "threadline_create_session", "description": "Create a versioned context session.", "inputSchema": {"type": "object", "required": ["session_id"], "properties": {"session_id": {"type": "string"}, "state": {"type": "object"}}}},
            {"name": "threadline_get_context", "description": "Return the bounded current context frame.", "inputSchema": {"type": "object", "required": ["session_id"], "properties": {"session_id": {"type": "string"}, "system": {"type": "string"}, "delta": {"type": "string"}}}},
            {"name": "threadline_commit_state", "description": "Commit a complete state at an expected version.", "inputSchema": {"type": "object", "required": ["session_id", "state", "expected_version"], "properties": {"session_id": {"type": "string"}, "state": {"type": "object"}, "expected_version": {"type": "integer"}}}},
            {"name": "threadline_remember", "description": "Store typed, auditable facts. operation assert adds a distinct value; operation update supersedes active facts with the same subject and predicate.", "inputSchema": {"type": "object", "required": ["session_id", "facts", "source"], "properties": {"session_id": {"type": "string"}, "source": {"type": "string"}, "facts": {"type": "array", "items": {"type": "object", "required": ["subject", "predicate", "value"], "properties": {"subject": {"type": "string"}, "predicate": {"type": "string"}, "value": {"type": "string"}, "confidence": {"type": "number"}, "source_role": {"type": "string"}, "operation": {"type": "string"}, "evidence": {"type": "string"}}}}}}},
            {"name": "threadline_recall", "description": "Retrieve typed facts with confidence and controlled expansion. Superseded facts are included when the query asks about earlier values.", "inputSchema": {"type": "object", "required": ["session_id", "query"], "properties": {"session_id": {"type": "string"}, "query": {"type": "string"}}}},
            {"name": "threadline_audit", "description": "Read append-only session events.", "inputSchema": {"type": "object", "required": ["session_id"], "properties": {"session_id": {"type": "string"}}}},
        ]}
    if method == "tools/call":
        return dispatch(runtime, params["name"], params.get("arguments", {}))
    if method == "threadline_create_session":
        return {"version": runtime.create_session(params["session_id"], params.get("state"))}
    if method == "threadline_get_context":
        frame = ContextMiddleware(runtime, memory=SemanticMemory(runtime)).frame(params["session_id"], params.get("system", "You are a careful agent."), params.get("delta", ""))
        return {"version": frame.version, "messages": frame.messages()}
    if method == "threadline_commit_state":
        return {"version": runtime.commit(params["session_id"], params["state"], params["expected_version"])}
    if method == "threadline_remember":
        facts = [FactDraft(
            str(item["subject"]), str(item["predicate"]), str(item["value"]), float(item.get("confidence", 1.0)),
            str(item.get("source_role", "user")), str(item.get("operation", "assert")), str(item.get("evidence", "")),
        ) for item in params["facts"]]
        return {"facts": SemanticMemory(runtime).remember(params["session_id"], facts, source=params["source"])}
    if method == "threadline_recall":
        recalled = SemanticMemory(runtime).recall(params["session_id"], params["query"])
        return {"facts": list(recalled.facts), "confidence": recalled.confidence, "expanded": recalled.expanded, "strategy": recalled.strategy}
    if method == "threadline_audit":
        return {"events": runtime.events(params["session_id"])}
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    runtime = Runtime(os.environ.get("THREADLINE_DATA_DIR", ".threadline"))
    for line in sys.stdin:
        request = json.loads(line)
        try:
            result = dispatch(runtime, request["method"], request.get("params", {}))
            response = {"jsonrpc": "2.0", "id": request.get("id"), "result": result}
        except Exception as exc:  # serialize errors for client recovery
            response = {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32000, "message": str(exc)}}
        print(json.dumps(response), flush=True)


if __name__ == "__main__":
    main()
