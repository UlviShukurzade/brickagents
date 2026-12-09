"""The three M0 tasks, their offline tools, and how each run is checked.

Every tool here is fake and offline on purpose: the same call always gives the
same answer, so differences between runs come from the model, not the world.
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


def search_shelf(query: str) -> str:
    q = query.lower().strip()
    words = [w for w in q.replace(".", " ").split() if len(w) > 1]
    hits = [b for b in CATALOG
            if q in b["title"].lower() or q in b["author"].lower()
            or (words and all(w in (b["title"] + " " + b["author"]).lower() for w in words))]
    if not hits:
        return "No books found."
    return "\n".join(
        f'- "{b["title"]}" by {b["author"]}: €{b["price"]:.2f}, '
        + ("in stock" if b["in_stock"] else "out of stock")
        for b in hits)


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
        ast.UAdd: operator.pos, ast.Mod: operator.mod}


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % ( ) are allowed")


def calculator(expression: str) -> str:
    expr = expression.replace("×", "*").replace("÷", "/").replace("^", "**").replace(",", "")
    expr = expr.replace("€", "").replace("%", "/100")
    try:
        value = _eval(ast.parse(expr, mode="eval").body)
    except Exception as e:  # noqa: BLE001 - every failure becomes a readable tool error
        return f"Error: could not calculate {expression!r} ({e})"
    return f"{round(value, 6):g}"


# ------------------------------------------------------------------ weather

WEATHER = {
    ("lisbon", "saturday"): "Lisbon, Saturday: heavy rain most of the day, 80% chance, 14°C, strong wind.",
    ("lisbon", "sunday"): "Lisbon, Sunday: sunny, 24°C, light breeze.",
    ("porto", "saturday"): "Porto, Saturday: cloudy, 17°C.",
}


def get_weather(city: str, day: str) -> str:
    key = (city.lower().split(",")[0].strip(), day.lower().strip())
    return WEATHER.get(key, f"No forecast available for {city} on {day}.")


# -------------------------------------------------------------- tool specs

SEARCH_SHELF = {
    "name": "search_shelf",
    "description": "Search the bookshop's shelves by title or author. Returns matching books with price and whether they are in stock.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string", "description": "A title, an author, or part of either."}},
        "required": ["query"]},
}
CALCULATOR = {
    "name": "calculator",
    "description": "Calculate an arithmetic expression exactly, for example '84 * 0.75 * 1.21'.",
    "parameters": {"type": "object", "properties": {
        "expression": {"type": "string", "description": "The expression to calculate."}},
        "required": ["expression"]},
}
GET_WEATHER = {
    "name": "get_weather",
    "description": "Get the weather forecast for a city on a given day of the week.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string"}, "day": {"type": "string", "description": "e.g. Saturday"}},
        "required": ["city", "day"]},
}

IMPLS = {"search_shelf": search_shelf, "calculator": calculator, "get_weather": get_weather}

# -------------------------------------------------------------------- tasks

TASKS = {
    "bookshop": {
        "title": "Look it up",
        "instructions": "You are the helper at a small bookshop. Use the tools to look things up "
                        "instead of guessing. Keep answers short.",
        "task": "I want every Ursula K. Le Guin book you have in stock. How much do they cost together?",
        "tools": [SEARCH_SHELF, CALCULATOR],
        "expect": {"contains_any": ["22.49"], "must_call": ["search_shelf"]},
    },
    "weather": {
        "title": "Only what it's sent",
        "instructions": "You help people plan their day. Check the forecast before you advise. "
                        "Answer in one or two sentences.",
        "task": "I'm in Lisbon on Saturday. Should I plan the beach or the museum?",
        "tools": [GET_WEATHER],
        "expect": {"contains_any": ["museum"], "must_call": ["get_weather"]},
    },
    "pricing": {
        "title": "Ten answers",
        "instructions": "You help shoppers with prices. Keep answers short.",
        "task": "A jacket costs €84. It's 25% off, and then 21% VAT is added to the discounted price. "
                "What do I pay?",
        "tools": [CALCULATOR],
        "expect": {"contains_any": ["76.23"], "must_call": []},
    },
}


def check(task_id: str, answer: str | None, called: list[str]) -> dict:
    """Did the run get it right? Returns {passed, reasons}."""
    exp = TASKS[task_id]["expect"]
    reasons = []
    text = (answer or "").replace(",", ".").lower()
    if not any(s.lower() in text for s in exp["contains_any"]):
        reasons.append(f"answer doesn't contain {' or '.join(exp['contains_any'])}")
    for name in exp["must_call"]:
        if name not in called:
            reasons.append(f"never called {name}")
    return {"passed": not reasons, "reasons": reasons}


def validate_args(spec: dict, raw) -> tuple[dict | None, str | None]:
    """Parse and check a tool call's arguments against its schema (a small subset of JSON Schema)."""
    args = raw
    if isinstance(raw, str):
        try:
            args = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as e:
            return None, f"arguments are not valid JSON ({e.msg})"
    if not isinstance(args, dict):
        return None, "arguments must be an object"
    props = spec["parameters"].get("properties", {})
    for key in spec["parameters"].get("required", []):
        if key not in args:
            return None, f"missing required argument '{key}'"
    for key, value in args.items():
        if key not in props:
            return None, f"unknown argument '{key}'"
        want = props[key].get("type")
        if want == "string" and not isinstance(value, str):
            return None, f"argument '{key}' should be text"
    return args, None
