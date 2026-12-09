"""Every model call is recorded, keyed by exactly what was asked and which draw it was.

The key is a hash of the request (who answers, the messages, the tools, the settings)
plus the draw number. The draw is what lets ten runs of the same first request get ten
different answers. With the cache on, a request seen before is answered from the
recording: no model is called, and the same run comes out again, step for step.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict

from . import db
from .providers import Provider, Reply

KEY_VERSION = 1


def request_key(who: dict, messages: list[dict], tools: list[dict], *, temperature, seed, context, draw: int) -> str:
    canonical = json.dumps({"v": KEY_VERSION, "who": who, "messages": messages, "tools": tools,
                            "temperature": temperature, "seed": seed, "context": context},
                           sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(f"{canonical}|draw={draw}".encode()).hexdigest()


class Cached(Provider):
    """Wraps a provider: records every reply, and answers from the recording when the cache is on."""

    def __init__(self, inner: Provider, draw: int, use_cache: bool):
        self.inner, self.draw, self.use_cache = inner, draw, use_cache
        self.name, self.model, self.base, self.extra = inner.name, inner.model, inner.base, inner.extra
        self.hits = self.misses = 0

    def describe(self) -> dict:
        return self.inner.describe()

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None) -> Reply:
        key = request_key(self.describe(), messages, tools, temperature=temperature, seed=seed, context=context,
                          draw=self.draw)
        if self.use_cache:
            hit = db.cache_get(key)
            if hit is not None:
                self.hits += 1
                reply = Reply(**{**hit, "cached": True})
                if on_delta:
                    on_delta(reply.text, reply.thinking)
                return reply
        self.misses += 1
        reply = self.inner.chat(messages, tools, temperature=temperature, seed=seed, context=context, on_delta=on_delta)
        db.cache_put(key, {k: v for k, v in asdict(reply).items() if k != "cached"})
        return reply
