"""Model providers for the M0 recorder: Ollama, any OpenAI-compatible server
(LM Studio, llama.cpp, OpenAI), Anthropic, and a scripted fake for tests.

Messages use one internal shape (OpenAI-style dicts):
  {"role": "system"|"user"|"assistant"|"tool", "content": str,
   "tool_calls": [{"id", "name", "arguments": dict|str}],   # assistant only
   "tool_call_id": str, "name": str}                          # tool only
Each provider translates to its own wire format and back to a Reply.
Standard library only, so the scripts run with plain `python3`.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field


@dataclass
class Reply:
    text: str = ""
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "arguments"}]; arguments raw (str or dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    logprobs: list | None = None
    latency_ms: int = 0
    raw: dict | None = None


class ProviderError(RuntimeError):
    pass


def _post(url: str, body: dict, headers: dict | None = None, timeout: float = 600) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:500]
        raise ProviderError(f"HTTP {e.code} from {url}: {detail}") from None
    except urllib.error.URLError as e:
        raise ProviderError(f"can't reach {url}: {e.reason}") from None


_THINK = re.compile(r"<think>(.*?)</think>", re.S)


def _split_think(text: str) -> tuple[str, str]:
    """Some local models put their reasoning inline as <think>…</think>."""
    thinking = "\n".join(m.strip() for m in _THINK.findall(text or ""))
    return _THINK.sub("", text or "").strip(), thinking


class Provider:
    name = "base"
    model: str
    extra: dict = {}   # extra fields merged into every request body, e.g. to switch thinking off

    def chat(self, messages: list[dict], tools: list[dict], *, temperature: float | None,
             seed: int | None, context: int, logprobs: bool = False) -> Reply:
        raise NotImplementedError


# ------------------------------------------------------------------ Ollama

class Ollama(Provider):
    name = "ollama"

    def __init__(self, model: str, base: str | None = None, think: bool = False):
        self.model, self.think = model, think
        self.base = (base or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")

    def _messages(self, messages):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": [
                    {"function": {"name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], dict)
                                  else _loads_or_empty(c["arguments"])}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "content": m["content"], "tool_name": m.get("name", "")})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    def chat(self, messages, tools, *, temperature, seed, context, logprobs=False):
        options = {"num_ctx": context}
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed
        body = {"model": self.model, "messages": self._messages(messages), "stream": False,
                "tools": [{"type": "function", "function": t} for t in tools],
                "options": options, "think": self.think, "keep_alive": "5m"}
        if logprobs:
            body |= {"logprobs": True, "top_logprobs": 5}
        body |= self.extra
        t0 = time.monotonic()
        data = _post(f"{self.base}/api/chat", body)
        msg = data.get("message", {})
        text, inline = _split_think(msg.get("content", ""))
        return Reply(
            text=text, thinking=(msg.get("thinking") or inline or ""),
            tool_calls=[{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
                        for c in msg.get("tool_calls") or []],
            prompt_tokens=data.get("prompt_eval_count"), completion_tokens=data.get("eval_count"),
            finish_reason=data.get("done_reason"), logprobs=data.get("logprobs"),
            latency_ms=int((time.monotonic() - t0) * 1000), raw=data)


def _loads_or_empty(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------- OpenAI-compatible

class OpenAICompat(Provider):
    """OpenAI's Chat Completions format: OpenAI itself, LM Studio, llama.cpp server, vLLM."""
    name = "openai-compat"

    def __init__(self, model: str, base: str = "http://127.0.0.1:1234/v1", key: str | None = None,
                 send_seed: bool = True, max_tokens_field: str = "max_tokens", label: str | None = None):
        self.model, self.base, self.key = model, base.rstrip("/"), key
        self.send_seed, self.max_tokens_field = send_seed, max_tokens_field
        if label:
            self.name = label

    def _messages(self, messages):
        out = []
        for m in messages:
            if m["role"] == "assistant" and m.get("tool_calls"):
                out.append({"role": "assistant", "content": m.get("content") or None, "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": c["arguments"] if isinstance(c["arguments"], str)
                        else json.dumps(c["arguments"])}} for c in m["tool_calls"]]})
            elif m["role"] == "tool":
                out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            else:
                out.append({"role": m["role"], "content": m.get("content") or ""})
        return out

    def chat(self, messages, tools, *, temperature, seed, context, logprobs=False):
        body = {"model": self.model, "messages": self._messages(messages),
                "tools": [{"type": "function", "function": t} for t in tools],
                self.max_tokens_field: 2048}
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None and self.send_seed:
            body["seed"] = seed
        if logprobs:
            body |= {"logprobs": True, "top_logprobs": 5}
        body |= self.extra
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        t0 = time.monotonic()
        data = _post(f"{self.base}/chat/completions", body, headers)
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message", {})
        text, inline = _split_think(msg.get("content") or "")
        usage = data.get("usage") or {}
        return Reply(
            text=text, thinking=(msg.get("reasoning_content") or msg.get("reasoning") or inline or ""),
            tool_calls=[{"id": c.get("id"), "name": c["function"]["name"], "arguments": c["function"].get("arguments", "")}
                        for c in msg.get("tool_calls") or []],
            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"), logprobs=(choice.get("logprobs") or {}).get("content"),
            latency_ms=int((time.monotonic() - t0) * 1000), raw=data)


# --------------------------------------------------------------- Anthropic

class Anthropic(Provider):
    name = "anthropic"

    def __init__(self, model: str, key: str | None = None):
        self.model = model
        self.key = key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")

    def _messages(self, messages):
        system, out = "", []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
            elif m["role"] == "assistant":
                blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
                blocks += [{"type": "tool_use", "id": c["id"], "name": c["name"],
                            "input": c["arguments"] if isinstance(c["arguments"], dict) else _loads_or_empty(c["arguments"])}
                           for c in m.get("tool_calls") or []]
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
                if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list) \
                        and out[-1]["content"] and out[-1]["content"][0].get("type") == "tool_result":
                    out[-1]["content"].append(block)       # results of one turn go in one user message
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return system, out

    def chat(self, messages, tools, *, temperature, seed, context, logprobs=False):
        system, msgs = self._messages(messages)
        body = {"model": self.model, "system": system, "messages": msgs, "max_tokens": 2048,
                "tools": [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                          for t in tools]}
        if temperature is not None:
            body["temperature"] = temperature
        body |= self.extra
        t0 = time.monotonic()
        data = _post("https://api.anthropic.com/v1/messages", body,
                     {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in data.get("content", []) if b["type"] == "text")
        thinking = "".join(b.get("thinking", "") for b in data.get("content", []) if b["type"] == "thinking")
        calls = [{"id": b["id"], "name": b["name"], "arguments": b.get("input", {})}
                 for b in data.get("content", []) if b["type"] == "tool_use"]
        usage = data.get("usage") or {}
        return Reply(text=text.strip(), thinking=thinking, tool_calls=calls,
                     prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
                     finish_reason=data.get("stop_reason"), latency_ms=int((time.monotonic() - t0) * 1000), raw=data)


# ---------------------------------------------------------------- scripted

class Scripted(Provider):
    """A fake model for tests: replays a fixed list of replies per draw (seed)."""
    name = "scripted"

    def __init__(self, scripts: dict[int, list[Reply]], model: str = "scripted"):
        self.scripts, self.model, self.calls = scripts, model, {}

    def chat(self, messages, tools, *, temperature, seed, context, logprobs=False):
        i = self.calls.get(seed, 0)
        self.calls[seed] = i + 1
        script = self.scripts.get(seed) or self.scripts[min(self.scripts)]
        r = script[min(i, len(script) - 1)]
        chars = sum(len(json.dumps(m)) for m in messages) + len(json.dumps(tools))
        return Reply(text=r.text, thinking=r.thinking, tool_calls=[dict(c) for c in r.tool_calls],
                     prompt_tokens=chars // 4, completion_tokens=max(1, len(r.text) // 4),
                     finish_reason="stop", latency_ms=5)


def make(spec: str, extra: dict | None = None) -> Provider:
    """'ollama:qwen3:4b', 'lmstudio:google/gemma-4-12b-qat', 'openai:gpt-5-mini', 'anthropic:claude-…'."""
    p = _make(spec)
    p.extra = dict(extra or {})
    return p


def _make(spec: str) -> Provider:
    kind, _, model = spec.partition(":")
    if kind == "ollama":
        return Ollama(model)
    if kind == "lmstudio":
        return OpenAICompat(model, os.environ.get("LMSTUDIO_BASE", "http://127.0.0.1:1234/v1"), label="lmstudio")
    if kind == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("OPENAI_API_KEY is not set")
        return OpenAICompat(model, "https://api.openai.com/v1", key, send_seed=True,
                            max_tokens_field="max_completion_tokens", label="openai")
    if kind == "anthropic":
        return Anthropic(model)
    raise ProviderError(f"unknown provider '{kind}' (use ollama, lmstudio, openai or anthropic)")
