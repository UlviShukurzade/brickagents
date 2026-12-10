"""The runner's small rules: how a Router picks a way out, how a model is told about a tool or a
specialist, and how to spot a tool call written out as text. The app and every export use these.
"""

from __future__ import annotations

import json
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


def route_instructions(params: dict) -> str:
    """What a Router that a model decides tells that model: the ways out, and to answer with one name."""
    lines = []
    for line in str(params.get("routes", "")).splitlines():
        name, _, what = line.partition(":")
        if name.strip() and name.strip() != "otherwise":
            lines.append(f"- {name.strip()}: {what.strip() or name.strip()}")
    lines.append("- otherwise: anything else")
    return ("You decide where a message goes next. Reply with exactly one name from this list, and nothing else:\n"
            + "\n".join(lines))


def route_from_reply(params: dict, reply: str) -> str:
    """The way out a model picked: the name it wrote (the first one, if it wrote several), else 'otherwise'."""
    names = [n.strip() for n in (line.partition(":")[0] for line in str(params.get("routes", "")).splitlines())
             if n.strip() and n.strip() != "otherwise"]
    low = (reply or "").lower()
    found = [(m.start(), n) for n in names for m in re.finditer(r"(?<![\w-])" + re.escape(n.lower()) + r"(?![\w-])", low)]
    return min(found)[1] if found else "otherwise"


def _lines(text) -> list[str]:
    return [x.strip() for x in str(text or "").splitlines() if x.strip()]


def check_rule(params: dict, answer: str) -> tuple[bool, str]:
    """A Check by a rule: does the answer pass, and if not, why (in words the model is sent back)."""
    text = answer or ""
    low = text.lower()
    for want in _lines(params.get("must_contain")):
        if want.lower() not in low:
            return False, f"it doesn't contain “{want}”"
    for bad in _lines(params.get("must_not_contain")):
        if bad.lower() in low:
            return False, f"it contains “{bad}”"
    if params.get("json"):
        try:
            json.loads(text)
        except ValueError as e:
            return False, f"it isn't valid JSON ({e.msg if hasattr(e, 'msg') else e})"
    most = int(params.get("max_words") or 0)
    if most and len(text.split()) > most:
        return False, f"it has {len(text.split())} words, more than {most}"
    return True, ""


def judge_instructions(params: dict) -> str:
    """What a Check that a model decides tells that model."""
    return ("You check an answer. Answer this question about it with yes or no first, then one short sentence "
            "saying why.\nQuestion: " + str(params.get("question", "")).strip())


def verdict_from_reply(reply: str) -> tuple[bool, str]:
    """A checking model's yes or no, and its reason."""
    text = (reply or "").strip()
    m = re.match(r"^\W*(yes|no)\b[\W_]*(.*)$", text, re.I | re.S)
    if not m:
        return False, "the checking model didn't answer yes or no"
    why = m.group(2).strip()
    if m.group(1).lower() == "yes":
        return True, why
    return False, why[:1].lower() + why[1:] if why else "the checking model said no"


def specialist_spec(params: dict) -> dict:
    """How a model that asks a specialist is told about it: like any tool, with one input, the request."""
    return {"name": str(params.get("name", "")), "description": str(params.get("description", "")),
            "parameters": {"type": "object", "properties": {"request": {
                "type": "string", "description": "What you need it to do, in your own words. It knows nothing else."}},
                "required": ["request"]}}


def spec_of(node: dict) -> dict:
    """How a model is told about one of its tools: a Tool, or a Specialist."""
    return specialist_spec(node["params"]) if node["type"] == "Specialist" else spec_for(node["params"])
