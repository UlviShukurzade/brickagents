"""Documents: text split into passages, and the search that picks which few a model is sent.

The search is plain word overlap, so it is easy to follow and always picks the same passages for
the same message: a passage scores one point for each word of the message it contains (short and
common words don't count), and the best few go in. The model never sees the other passages.
Standard library only: copied into every export.
"""

from __future__ import annotations

import re

COMMON = {"the", "and", "for", "are", "but", "not", "you", "your", "with", "this", "that", "have", "has", "was",
          "were", "what", "when", "where", "which", "who", "how", "can", "could", "would", "should", "will", "there",
          "their", "they", "them", "from", "into", "about", "any", "all", "our", "out", "its", "it's", "i'm", "does",
          "did", "please", "want", "like", "just", "also", "than", "then", "some", "much", "many", "very"}


def passages(text: str) -> list[str]:
    """The passages of a document: its paragraphs (blocks separated by an empty line)."""
    return [p.strip() for p in re.split(r"\n\s*\n", str(text or "")) if p.strip()]


def words(text: str) -> set[str]:
    """The words a search counts: three letters or more, and not common ones."""
    # any letters, not only a to z: Azerbaijani, Russian, Greek… words count too
    return {w for w in re.findall(r"\w[\w'-]*", str(text or "").lower()) if len(w) > 2 and w not in COMMON}


def search(pool: list[str], query: str, top: int) -> list[tuple[int, str]]:
    """The best-matching passages for a message, best first: (its number, its text). Ties go to the earlier one."""
    want = words(query)
    scored = [(len(want & words(p)), i, p) for i, p in enumerate(pool)]
    hits = sorted((s for s in scored if s[0] > 0), key=lambda s: (-s[0], s[1]))
    return [(i, p) for _, i, p in hits[:max(1, int(top))]]
