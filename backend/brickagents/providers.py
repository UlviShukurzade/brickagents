"""Where models run: LM Studio and Ollama on this computer, OpenAI and Anthropic with a key,
and a scripted fake for tests.

Messages use one internal shape (OpenAI-style dicts):
  {"role": "system"|"user"|"assistant"|"tool", "content": str,
   "tool_calls": [{"id", "name", "arguments": dict|str}],   # assistant only
   "tool_call_id": str, "name": str}                          # tool only
Each provider translates to its own wire format and back to a Reply. Local providers
stream: on_delta(text, thinking) is called as the words arrive, so the editor can
show them while the model is still writing. Standard library only.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

OnDelta = Callable[[str, str], None]    # (new text, new thinking)


@dataclass
class Reply:
    text: str = ""
    thinking: str = ""
    tool_calls: list[dict] = field(default_factory=list)   # [{"id", "name", "arguments"}]; arguments raw (str or dict)
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    latency_ms: int = 0
    cached: bool = False


class ProviderError(RuntimeError):
    pass


RETRY_WAITS = (2.0, 5.0)   # a model server that is still loading the model can fail the first requests


def _plain(detail: str) -> str:
    """An error page as one line of text."""
    text = re.sub(r"<[^>]+>", " ", detail)
    return re.sub(r"\s+", " ", text).strip()[:300]


def _request(url: str, body: dict, headers: dict | None = None, timeout: float = 600):
    data = json.dumps(body).encode()
    for attempt in range(len(RETRY_WAITS) + 1):
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json", **(headers or {})})
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            detail = _plain(e.read().decode(errors="replace"))
            if e.code in (500, 502, 503) and attempt < len(RETRY_WAITS):
                time.sleep(RETRY_WAITS[attempt])
                continue
            raise ProviderError(f"The model server said no (HTTP {e.code}): {detail}") from None
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise ProviderError(f"Can't reach {url.split('/v1')[0].split('/api')[0]}: {getattr(e, 'reason', e)}") from None


def _get(url: str, timeout: float = 2) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


_THINK = re.compile(r"<think>(.*?)</think>", re.S)


def _split_think(text: str) -> tuple[str, str]:
    """Some local models put their reasoning inline as <think>…</think>."""
    thinking = "\n".join(m.strip() for m in _THINK.findall(text or ""))
    return _THINK.sub("", text or "").strip(), thinking


def _loads_or_empty(s) -> dict:
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else {}
    except (TypeError, json.JSONDecodeError):
        return {}


class Provider:
    name = "base"
    model = ""
    base = ""
    extra: dict = {}       # extra fields merged into every request body, e.g. to switch thinking off

    def chat(self, messages: list[dict], tools: list[dict], *, temperature: float | None, seed: int | None,
             context: int, on_delta: OnDelta | None = None) -> Reply:
        raise NotImplementedError

    def describe(self) -> dict:
        """What identifies this model for the cache: the same request to the same model gets the same answer."""
        return {"provider": self.name, "model": self.model, "base": self.base, "extra": self.extra}


# ------------------------------------------------------- OpenAI-compatible
class OpenAICompat(Provider):
    """OpenAI's Chat Completions format: OpenAI itself, LM Studio, llama.cpp server, vLLM."""
    name = "openai-compat"

    def __init__(self, model: str, base: str, key: str | None = None, name: str | None = None,
                 max_tokens_field: str = "max_tokens", usage_in_stream: bool = True):
        self.model, self.base, self.key = model, base.rstrip("/"), key
        self.max_tokens_field, self.usage_in_stream = max_tokens_field, usage_in_stream
        if name:
            self.name = name

    def wire(self, messages: list[dict]) -> list[dict]:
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

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None):
        body = {"model": self.model, "messages": self.wire(messages), "stream": True,
                self.max_tokens_field: 2048}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        if self.usage_in_stream:
            body["stream_options"] = {"include_usage": True}
        if temperature is not None:
            body["temperature"] = temperature
        if seed is not None:
            body["seed"] = seed
        body |= self.extra
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        t0 = time.monotonic()
        text, thinking, calls, usage, finish = "", "", {}, {}, None
        with _request(f"{self.base}/chat/completions", body, headers) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    chunk = json.loads(data)
                except json.JSONDecodeError:
                    continue
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices") or []:
                    d = choice.get("delta") or {}
                    dt, dth = d.get("content") or "", d.get("reasoning_content") or d.get("reasoning") or ""
                    text += dt
                    thinking += dth
                    if on_delta and (dt or dth):
                        on_delta(dt, dth)
                    for c in d.get("tool_calls") or []:
                        acc = calls.setdefault(c.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                        acc["id"] = c.get("id") or acc["id"]
                        fn = c.get("function") or {}
                        acc["name"] += fn.get("name") or ""
                        acc["arguments"] += fn.get("arguments") or ""
                    finish = choice.get("finish_reason") or finish
        text, inline = _split_think(text)
        return Reply(text=text, thinking=thinking or inline,
                     tool_calls=[{"id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                                 for _, c in sorted(calls.items())],
                     prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                     finish_reason=finish, latency_ms=int((time.monotonic() - t0) * 1000))


# ------------------------------------------------------------------ Ollama
class Ollama(Provider):
    name = "ollama"

    def __init__(self, model: str, base: str | None = None, think: bool = False):
        self.model, self.think = model, think
        self.base = (base or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")

    def describe(self) -> dict:
        return super().describe() | {"think": self.think}

    def wire(self, messages):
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

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None):
        options = {"num_ctx": context}   # always: otherwise Ollama cuts long prompts silently
        if temperature is not None:
            options["temperature"] = temperature
        if seed is not None:
            options["seed"] = seed
        body = {"model": self.model, "messages": self.wire(messages), "stream": True, "options": options,
                "think": self.think, "keep_alive": "10m"}
        if tools:
            body["tools"] = [{"type": "function", "function": t} for t in tools]
        body |= self.extra
        t0 = time.monotonic()
        text, thinking, calls, last = "", "", [], {}
        with _request(f"{self.base}/api/chat", body) as r:
            for raw in r:
                if not raw.strip():
                    continue
                chunk = json.loads(raw)
                msg = chunk.get("message") or {}
                dt, dth = msg.get("content") or "", msg.get("thinking") or ""
                text += dt
                thinking += dth
                if on_delta and (dt or dth):
                    on_delta(dt, dth)
                calls += [{"name": c["function"]["name"], "arguments": c["function"].get("arguments", {})}
                          for c in msg.get("tool_calls") or []]
                last = chunk
        text, inline = _split_think(text)
        return Reply(text=text, thinking=thinking or inline, tool_calls=calls,
                     prompt_tokens=last.get("prompt_eval_count"), completion_tokens=last.get("eval_count"),
                     finish_reason=last.get("done_reason"), latency_ms=int((time.monotonic() - t0) * 1000))


# --------------------------------------------------------------- Anthropic
class Anthropic(Provider):
    name = "anthropic"
    base = "https://api.anthropic.com"

    def __init__(self, model: str, key: str | None = None):
        self.model, self.key = model, key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise ProviderError("There's no Anthropic key. Set ANTHROPIC_API_KEY before starting the app.")

    def wire(self, messages):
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
                prev = out[-1] if out else None
                if prev and prev["role"] == "user" and isinstance(prev["content"], list) \
                        and prev["content"] and prev["content"][0].get("type") == "tool_result":
                    prev["content"].append(block)       # results of one turn go in one user message
                else:
                    out.append({"role": "user", "content": [block]})
            else:
                out.append({"role": "user", "content": m["content"]})
        return system, out

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None):
        system, msgs = self.wire(messages)
        body = {"model": self.model, "system": system, "messages": msgs, "max_tokens": 2048}
        if tools:
            body["tools"] = [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                             for t in tools]
        if temperature is not None:
            body["temperature"] = temperature
        body |= self.extra
        t0 = time.monotonic()
        with _request(f"{self.base}/v1/messages", body,
                      {"x-api-key": self.key, "anthropic-version": "2023-06-01"}) as r:
            data = json.loads(r.read())
        blocks = data.get("content", [])
        text = "".join(b.get("text", "") for b in blocks if b["type"] == "text").strip()
        thinking = "".join(b.get("thinking", "") for b in blocks if b["type"] == "thinking")
        if on_delta:
            on_delta(text, thinking)
        usage = data.get("usage") or {}
        return Reply(text=text, thinking=thinking,
                     tool_calls=[{"id": b["id"], "name": b["name"], "arguments": b.get("input", {})}
                                 for b in blocks if b["type"] == "tool_use"],
                     prompt_tokens=usage.get("input_tokens"), completion_tokens=usage.get("output_tokens"),
                     finish_reason=data.get("stop_reason"), latency_ms=int((time.monotonic() - t0) * 1000))


# ---------------------------------------------------------------- scripted
class Scripted(Provider):
    """A fake model for tests: replays a fixed list of replies per draw (seed), and counts its calls."""
    name = "scripted"

    def __init__(self, scripts: dict[int, list[Reply]], model: str = "scripted"):
        self.scripts, self.model, self.at, self.calls = scripts, model, {}, 0

    def chat(self, messages, tools, *, temperature, seed, context, on_delta=None):
        self.calls += 1
        i = self.at.get(seed, 0)
        self.at[seed] = i + 1
        script = self.scripts.get(seed) or self.scripts[min(self.scripts)]
        r = script[min(i, len(script) - 1)]
        if on_delta:
            on_delta(r.text, r.thinking)
        chars = sum(len(json.dumps(m)) for m in messages) + len(json.dumps(tools))
        return Reply(text=r.text, thinking=r.thinking, tool_calls=[dict(c) for c in r.tool_calls],
                     prompt_tokens=chars // 4, completion_tokens=max(1, len(r.text) // 4), finish_reason="stop",
                     latency_ms=5)


# ---------------------------------------------------------------- choosing
LMSTUDIO = os.environ.get("LMSTUDIO_BASE", "http://127.0.0.1:1234/v1")

# tests put a fake model here: every Model brick then runs on it
override: Provider | None = None


def for_model(params: dict) -> Provider:
    """The provider a Model brick asks for, with its 'Thinks first' setting applied."""
    if override is not None:
        return override
    kind, model, thinking = params.get("provider", "lmstudio"), str(params.get("model", "")), bool(params.get("thinking"))
    if kind == "lmstudio":
        p = OpenAICompat(model, LMSTUDIO, name="lmstudio")
        p.extra = {} if thinking else {"reasoning_effort": "none"}
        return p
    if kind == "ollama":
        return Ollama(model, think=thinking)
    if kind == "openai":
        key = os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("There's no OpenAI key. Set OPENAI_API_KEY before starting the app.")
        return OpenAICompat(model, "https://api.openai.com/v1", key, name="openai", max_tokens_field="max_completion_tokens")
    if kind == "anthropic":
        return Anthropic(model)
    raise ProviderError(f"Unknown place to run a model: {kind}.")


def available() -> dict:
    """Which of the places to run a model can be used right now, and which models each has."""
    out = {}
    try:
        out["lmstudio"] = {"ok": True, "models": [m["id"] for m in _get(f"{LMSTUDIO}/models").get("data", [])
                                                  if "embed" not in m["id"]]}
    except Exception:  # noqa: BLE001 - any failure means it isn't running
        out["lmstudio"] = {"ok": False, "models": [],
                           "help": "LM Studio's server isn't running. Open LM Studio and start its server, or run "
                                   "`~/.lmstudio/bin/lms server start` in a terminal."}
    host = (os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").rstrip("/")
    try:
        out["ollama"] = {"ok": True, "models": [m["name"] for m in _get(f"{host}/api/tags").get("models", [])]}
    except Exception:  # noqa: BLE001
        out["ollama"] = {"ok": False, "models": [], "help": "Ollama isn't running (or isn't installed)."}
    out["openai"] = {"ok": bool(os.environ.get("OPENAI_API_KEY")), "models": [],
                     "help": "Set OPENAI_API_KEY before starting the app. Runs cost money."}
    out["anthropic"] = {"ok": bool(os.environ.get("ANTHROPIC_API_KEY")), "models": [],
                        "help": "Set ANTHROPIC_API_KEY before starting the app. Runs cost money."}
    if override is not None:
        out = {k: {"ok": True, "models": [override.model]} for k in out}
    return out
