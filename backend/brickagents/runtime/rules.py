"""The runner's small rules: how a Router picks a way out, how a model is told about a tool or a
specialist, and how to spot a tool call written out as text. The app and every export use these.
"""

from __future__ import annotations

import re

from .tools import spec_for


def looks_like_text_tool_call(text: str, names: list[str]) -> bool:
    """A model that writes the tool call as plain text instead of making it (a common small-model failure)."""
    if "<tool_call>" in text or "<|tool_call" in text:
        return True
    return any(re.search(r'"name"\s*:\s*"%s"' % re.escape(n), text) for n in names)


def route_for(params: dict, text: str) -> str:
    """A Router's rule: the first way out whose words appear in the message, else 'otherwise'."""
    low = (text or "").lower()
    for line in str(params.get("routes", "")).splitlines():
        name, _, words = line.partition(":")
        name = name.strip()
        if not name or name == "otherwise":
            continue
        if any(w.strip().lower() and w.strip().lower() in low for w in words.split(",")):
            return name
    return "otherwise"


def specialist_spec(params: dict) -> dict:
    """How a model that asks a specialist is told about it: like any tool, with one input, the request."""
    return {"name": str(params.get("name", "")), "description": str(params.get("description", "")),
            "parameters": {"type": "object", "properties": {"request": {
                "type": "string", "description": "What you need it to do, in your own words. It knows nothing else."}},
                "required": ["request"]}}


def spec_of(node: dict) -> dict:
    """How a model is told about one of its tools: a Tool, or a Specialist."""
    return specialist_spec(node["params"]) if node["type"] == "Specialist" else spec_for(node["params"])
