"""The fingerprint of one model request: who answers, the messages, the tools, the settings, and the draw.

The app's recorder keys every reply by it, and an exported agent's tests find their recorded
replies by it. If an export sent anything different, even one character, the fingerprint
would differ and the test would say so. Standard library only: copied into every export.
"""

from __future__ import annotations

import hashlib
import json

KEY_VERSION = 1


def request_key(who: dict, messages: list[dict], tools: list[dict], *, temperature, seed, context, draw: int) -> str:
    canonical = json.dumps({"v": KEY_VERSION, "who": who, "messages": messages, "tools": tools,
                            "temperature": temperature, "seed": seed, "context": context},
                           sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}|draw={draw}".encode()).hexdigest()
