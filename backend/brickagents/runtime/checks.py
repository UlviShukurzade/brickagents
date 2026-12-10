"""Was a run right? A check is a small list of things the answer or the run must show.

    {"contains_any": ["22.49"], "must_call": ["search_shelf"]}

The templates come with checks for their own task. They only apply while the task is
the one they were written for: change the task and nothing says right or wrong any more.
Tests (the Test tab) use the same checks, plus two more: the most turns it may take,
and an exact answer.
"""

from __future__ import annotations


def _plain(text: str) -> str:
    return " ".join(text.replace(",", ".").lower().split()).strip(" .!")


def check(expect: dict | None, answer: str | None, called: list[str], turns: int | None = None) -> dict:
    """Returns {passed, reasons}; passed is None when there is nothing to check."""
    if not expect:
        return {"passed": None, "reasons": []}
    reasons = []
    text = (answer or "").replace(",", ".").lower()
    wanted = [w for w in expect.get("contains_any") or [] if str(w).strip()]
    # both sides the same way: "22,49" and "22.49" are the same number, and "Paris, France" must still match itself
    if wanted and not any(str(s).replace(",", ".").lower() in text for s in wanted):
        reasons.append(f"the answer doesn't contain {' or '.join(map(str, wanted))}")
    exact = str(expect.get("exact") or "").strip()
    if exact and _plain(answer or "") != _plain(exact):
        reasons.append(f"the answer isn't exactly “{exact}”")
    most = expect.get("max_turns")
    if most and turns is not None and turns > int(most):
        reasons.append(f"it took {turns} turns, more than {most}")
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
    if expect.get("exact"):
        bits.append(f"the answer is exactly “{expect['exact']}”")
    if expect.get("max_turns"):
        bits.append(f"it takes at most {expect['max_turns']} turns")
    return "Right if " + " and ".join(bits) + "." if bits else ""
