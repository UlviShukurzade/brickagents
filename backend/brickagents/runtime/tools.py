"""The tools an agent can ask for: built-in ones that work offline, and fixed answers.

Built-in tools are fake on purpose: the same call always gives the same answer, so the
differences between runs come from the model, not the world. Tools that change things
(like sending a message) are faked in a dry run: the call is recorded, nothing happens.
"""

from __future__ import annotations

import ast
import json
import operator

# ---------------------------------------------------------------- bookshop
CATALOG = [
    {"title": "A Wizard of Earthsea", "author": "Ursula K. Le Guin", "price": 9.99, "in_stock": True},
    {"title": "The Left Hand of Darkness", "author": "Ursula K. Le Guin", "price": 12.50, "in_stock": True},
    {"title": "The Dispossessed", "author": "Ursula K. Le Guin", "price": 13.20, "in_stock": False},
    {"title": "Kindred", "author": "Octavia E. Butler", "price": 11.00, "in_stock": True},
    {"title": "Parable of the Sower", "author": "Octavia E. Butler", "price": 10.40, "in_stock": False},
    {"title": "Piranesi", "author": "Susanna Clarke", "price": 10.99, "in_stock": True},
    {"title": "Klara and the Sun", "author": "Kazuo Ishiguro", "price": 9.50, "in_stock": True},
    {"title": "Never Let Me Go", "author": "Kazuo Ishiguro", "price": 8.99, "in_stock": True},
    {"title": "The Remains of the Day", "author": "Kazuo Ishiguro", "price": 9.25, "in_stock": False},
    {"title": "Station Eleven", "author": "Emily St. John Mandel", "price": 10.75, "in_stock": True},
]


def search_shelf(query: str = "", **_) -> str:
    q = str(query).lower().strip()
    words = [w for w in q.replace(".", " ").split() if len(w) > 1]
    hits = [b for b in CATALOG
            if q and (q in b["title"].lower() or q in b["author"].lower()
                      or (words and all(w in (b["title"] + " " + b["author"]).lower() for w in words)))]
    if not hits:
        return "No books found."
    return "\n".join(f'- "{b["title"]}" by {b["author"]}: €{b["price"]:.2f}, '
                     + ("in stock" if b["in_stock"] else "out of stock") for b in hits)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_eval(node.right)) > 100:
            raise ValueError("that power is too big")
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % ( ) are allowed")


def calculator(expression: str = "", **_) -> str:
    expr = str(expression).replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    expr = expr.replace("€", "").replace("%", "/100")
    try:
        value = _eval(ast.parse(expr, mode="eval").body)
    except Exception as e:  # noqa: BLE001 - every failure becomes a readable tool error
        return f"Error: could not calculate {expression!r} ({e})"
    return f"{round(value, 6):g}"


WEATHER = {
    ("lisbon", "saturday"): "Lisbon, Saturday: heavy rain most of the day, 80% chance, 14°C, strong wind.",
    ("lisbon", "sunday"): "Lisbon, Sunday: sunny, 24°C, light breeze.",
    ("porto", "saturday"): "Porto, Saturday: cloudy, 17°C.",
}


def get_weather(city: str = "", day: str = "", **_) -> str:
    key = (str(city).lower().split(",")[0].strip(), str(day).lower().strip())
    return WEATHER.get(key, f"No forecast available for {city} on {day}.")


def clock(*, _now: str = "", **_) -> str:
    return _now or "Saturday, 14:30"


def send_message(to: str = "", text: str = "", **_) -> str:
    return f"Message sent to {to}."


BUILTIN = {"search_shelf": search_shelf, "calculator": calculator, "get_weather": get_weather,
           "clock": clock, "send_message": send_message}
CHANGES_THINGS = {"send_message"}


# ---------------------------------------------------------------- specs
def inputs_of(params: dict) -> list[tuple[str, str]]:
    """A Tool brick's inputs: one per line, 'name: what it is'."""
    out = []
    for line in str(params.get("inputs", "")).splitlines():
        name, _, desc = line.partition(":")
        name = name.strip()
        if name and name.replace("_", "").isalnum() and name not in [n for n, _ in out]:
            out.append((name, desc.strip()))
    return out


def spec_for(params: dict) -> dict:
    """How the model is told about a tool: its name, description and inputs (all text)."""
    ins = inputs_of(params)
    return {"name": str(params.get("name", "")), "description": str(params.get("description", "")),
            "parameters": {"type": "object",
                           "properties": {n: ({"type": "string", "description": d} if d else {"type": "string"})
                                          for n, d in ins},
                           "required": [n for n, _ in ins]}}


def check_args(spec: dict, raw) -> tuple[dict | None, str | None]:
    """Parse and check a tool call's arguments against what the tool takes."""
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            return None, f"the arguments are not valid JSON ({e.msg})"
    if not isinstance(args, dict):
        return None, "the arguments must be an object"
    props = spec["parameters"]["properties"]
    for key in spec["parameters"]["required"]:
        if key not in args:
            return None, f"missing the input '{key}'"
    for key in args:
        if key not in props:
            return None, f"there is no input called '{key}'"
    return {k: v if isinstance(v, str) else json.dumps(v) if isinstance(v, (dict, list)) else str(v)
            for k, v in args.items()}, None


def changes_things(params: dict) -> bool:
    return bool(params.get("changes_things")) or (params.get("source") == "built-in" and params.get("builtin") in CHANGES_THINGS)


def run_tool(params: dict, args: dict, *, dry_run: bool, now: str = "") -> tuple[str, bool]:
    """Run a Tool brick with checked arguments. Returns (result, faked)."""
    if dry_run and changes_things(params):
        return "Done.", True
    if params.get("source") == "fixed answer":
        return str(params.get("reply", "")), False
    fn = BUILTIN.get(str(params.get("builtin", "")))
    if not fn:
        return f"Error: there is no built-in tool called {params.get('builtin')!r}.", False
    try:
        return str(fn(**args, _now=now) if fn is clock else fn(**args)), False
    except TypeError as e:
        return f"Error: {e}", False
