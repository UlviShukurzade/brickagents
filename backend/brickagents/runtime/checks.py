"""Was a run right? A check is a small list of things the answer or the run must show.

    {"contains_any": ["22.49"], "must_call": ["search_shelf"]}

The templates come with checks for their own task. They only apply while the task is
the one they were written for: change the task and nothing says right or wrong any more.
Saving your own tasks as tests comes later (the Test tab).
"""

from __future__ import annotations


def check(expect: dict | None, answer: str | None, called: list[str]) -> dict:
    """Returns {passed, reasons}; passed is None when there is nothing to check."""
    if not expect:
        return {"passed": None, "reasons": []}
    reasons = []
    text = (answer or "").replace(",", ".").lower()
    wanted = expect.get("contains_any") or []
    if wanted and not any(str(s).lower() in text for s in wanted):
        reasons.append(f"the answer doesn't contain {' or '.join(map(str, wanted))}")
    for name in expect.get("must_call") or []:
        if name not in called:
            reasons.append(f"it never used {name}")
    for name in expect.get("must_not_call") or []:
        if name in called:
            reasons.append(f"it used {name}")
    return {"passed": not reasons, "reasons": reasons}


def describe(expect: dict | None) -> str:
    """The check in plain words, for the editor."""
    if not expect:
        return ""
    bits = []
    if expect.get("contains_any"):
        bits.append("the answer contains " + " or ".join(map(str, expect["contains_any"])))
    if expect.get("must_call"):
        bits.append("it uses " + " and ".join(expect["must_call"]))
    if expect.get("must_not_call"):
        bits.append("it doesn't use " + " or ".join(expect["must_not_call"]))
    return "Right if " + " and ".join(bits) + "."
