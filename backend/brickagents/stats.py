"""Did a change really change the model's choice, or is it chance? A small, honest answer.

Ten tries with the change against ten without: Fisher's exact test on the 2×2 table
(made the choice / didn't, with / without). Pure Python, no SciPy. The answer is given
in plain words, and it says when ten tries are too few to tell.
"""

from __future__ import annotations

from math import comb


def fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    """p-value for [[a, b], [c, d]]: rows are the two arms, columns 'made the choice' / 'didn't'."""
    row1, row2, col1 = a + b, c + d, a + c
    n = row1 + row2
    if n == 0:
        return 1.0
    total = comb(n, col1)

    def prob(x: int) -> float:
        return comb(row1, x) * comb(row2, col1 - x) / total

    observed = prob(a)
    lo, hi = max(0, col1 - row2), min(row1, col1)
    return min(1.0, sum(p for x in range(lo, hi + 1) if (p := prob(x)) <= observed * (1 + 1e-9)))


def verdict(control: int, n_control: int, changed: int, n_changed: int) -> dict:
    """control: how many of n_control tries made the choice as sent; changed: the same with the change."""
    p = fisher_two_sided(control, n_control - control, changed, n_changed - changed)
    if control == changed and n_control == n_changed:
        words, level = "No change at all.", "none"
    elif p < 0.05:
        words, level = "A clear change.", "clear"
    elif p < 0.25:
        words, level = f"It might change it. {max(n_control, n_changed) * 2} more tries each would tell.", "maybe"
    else:
        words, level = "No sign it matters.", "none"
        if max(n_control, n_changed) <= 10:
            words += " With 10 tries, only big effects show up."
    return {"p": round(p, 4), "words": words, "level": level}
