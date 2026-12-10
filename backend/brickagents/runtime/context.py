"""What the model is sent on one turn, and the same thing split into labelled parts.

The model is sent its instructions, the descriptions of its tools, and its history
(the task, its own earlier replies and every tool result), all again, every turn.
A Memory brick set to "last messages" cuts the history: what's cut is gone, and the
model can't know it any more. The cut parts are recorded so the editor can show them.
"""

from __future__ import annotations

import json
import math


def est_tokens(text: str) -> int:
    """A rough local estimate (about 4 characters per token). The provider's own total is recorded too."""
    return math.ceil(len(text) / 4) if text else 0


def tool_summary(tools: list[dict]) -> str:
    return "\n".join(f"{t['name']}({', '.join(t['parameters'].get('properties', {}))}): {t['description']}"
                     for t in tools)


def _args_text(args) -> str:
    if isinstance(args, str):
        return args
    return ", ".join(f"{k}={json.dumps(v, ensure_ascii=False)}" for k, v in args.items())


CHECK_SAYS = "Your answer wasn't accepted:"     # how a Check's message starts (the runner writes it)


def query_of(history: list[dict]) -> str:
    """What a Documents search looks for: the latest message to the model that isn't a Check sending an answer back."""
    users = [str(m.get("content") or "") for m in history if m.get("role") == "user"]
    own = [u for u in users if not u.startswith(CHECK_SAYS)]
    return (own or users or [""])[-1]


def _part(m: dict, first: bool, opening: str = "Task") -> dict:
    if m["role"] == "user":
        later = "Sent back by the Check" if str(m["content"]).startswith(CHECK_SAYS) else "Message"
        return {"kind": "task" if first else "user", "label": opening if first else later, "text": m["content"]}
    if m["role"] == "assistant":
        calls = "; ".join(f"{c['name']}({_args_text(c['arguments'])})" for c in m.get("tool_calls") or [])
        text = " ".join(x for x in [m.get("content") or "", f"→ {calls}" if calls else ""] if x)
        return {"kind": "history", "label": "Its earlier reply", "text": text}
    return {"kind": "tool_result", "label": f"Result of {m.get('name', 'a tool')}", "text": m["content"]}


REPLY_ROOM = 1024   # tokens kept free for the model's own reply when Memory cuts to fit


def _msg_tokens(m: dict) -> int:
    return est_tokens(m.get("content") or "") + sum(est_tokens(json.dumps(c.get("arguments"), default=str)) + 8
                                                   for c in m.get("tool_calls") or []) + 4


def keep(history: list[dict], memory: dict | None, budget: int | None = None) -> tuple[list[dict], list[dict]]:
    """Split the history into what is sent and what Memory cuts. Never starts on an orphaned tool result.

    budget: how many tokens the history may take ("what fits")."""
    mode = (memory or {}).get("keep", "everything")
    if mode == "last messages":
        n = max(1, int(memory.get("last") or 1))
        kept = history[-n:]
    elif mode == "what fits" and budget is not None:
        kept = list(history)
        while kept and sum(_msg_tokens(m) for m in kept) > budget:
            kept = kept[1:]                     # the oldest go first
    else:
        return history, []
    while kept and kept[0]["role"] == "tool":   # a result whose request was cut makes no sense alone
        kept = kept[1:]
    return kept, history[: len(history) - len(kept)]


def found_text(found: list[str]) -> str:
    """The passages a Documents brick's search picked, as the model is sent them."""
    if not found:
        return "From the documents: nothing matched this message."
    return "From the documents (the passages that best match the latest message):\n" + "\n".join(
        f"[{i + 1}] {p}" for i, p in enumerate(found))


def build(instructions: str, tools: list[dict], history: list[dict], memory: dict | None, limit: int = 8192,
          opening: str = "Task", found: list[str] | None = None):
    """Returns (messages to send, parts as sent, parts that were cut). opening: what the first message is called
    (a specialist's first message is the request it was asked, not the task). found: passages from a Documents
    brick, pasted after the instructions (None: the model has no documents)."""
    docs = found_text(found) if found is not None else ""
    system = instructions + ("\n\n" + docs if docs and instructions else docs)
    budget = limit - REPLY_ROOM - est_tokens(system) - (est_tokens(json.dumps(tools)) if tools else 0)
    kept, cut = keep(history, memory, max(0, budget))
    messages = [{"role": "system", "content": system}, *kept]
    parts = [{"kind": "instructions", "label": "Instructions", "text": instructions, "tokens": est_tokens(instructions)}]
    if found is not None:
        parts.append({"kind": "documents", "label": "From the documents", "text": docs, "tokens": est_tokens(docs)})
    if tools:
        parts.append({"kind": "tools", "label": "Tool descriptions", "text": tool_summary(tools),
                      "tokens": est_tokens(json.dumps(tools))})
    first_kept = bool(kept) and kept[0] is history[0]
    for i, m in enumerate(kept):
        p = _part(m, first=(i == 0 and first_kept), opening=opening)
        parts.append({**p, "tokens": est_tokens(p["text"])})
    cut_parts = []
    for i, m in enumerate(cut):
        p = _part(m, first=(i == 0))
        cut_parts.append({**p, "tokens": est_tokens(p["text"])})
    return messages, parts, cut_parts
