"""Advice-wording scan shared by the wording tests and by any test that checks rendered UI text.

    from helpers.wording import FORBIDDEN, scan_text

``scan_text(text)`` returns the forbidden phrases found (lower-cased, in order, with
repeats), so ``assert scan_text(rendered) == []`` is the usual use. It is a plain
scan: it does not know about negation. Files that legitimately say "never give buy
or sell instructions" are handled by ``scan_text_allowing_prohibitions`` (documents and
prompts) or by the caller's own allow-list.
"""

from __future__ import annotations

import re

FORBIDDEN: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bbuy(?:s|ing)?\b",
        r"\bsell(?:s|ing)?\b",
        r"\btarget[\s-]+price(?:s)?\b",
        r"\bprice[\s-]+target(?:s)?\b",
        r"\bstop[\s-]?loss(?:es)?\b",
        r"\btrade[\s-]+view(?:s)?\b",
        r"\bposition[\s-]+siz(?:e|es|ing)\b",
        r"\bexposure\s*(?:%|percent\b|pct\b)",
        r"\bwe\s+predict\b",
        r"\bwill\s+rise\b",
        r"\bwill\s+fall\b",
        r"\brecommend(?:s|ed|ing|ation|ations)?\b",
    )
)

#: Words that mark a sentence as forbidding the wording rather than using it.
NEGATION = re.compile(
    r"\b(?:never|not|no|nothing|none|without|forbid(?:s|den)?|do\s+not|don't|must\s+not|"
    r"avoid|banned|prohibit(?:s|ed)?)\b",
    re.IGNORECASE,
)


def scan_text(text: str) -> list[str]:
    """Forbidden phrases found in ``text`` (lower-cased matches, in order of appearance)."""
    hits: list[tuple[int, str]] = []
    for pattern in FORBIDDEN:
        for m in pattern.finditer(text or ""):
            hits.append((m.start(), re.sub(r"\s+", " ", m.group(0).lower())))
    return [h for _, h in sorted(hits)]


def is_negated(line: str) -> bool:
    """True if the line explicitly forbids or disclaims (contains never, no, not, ...)."""
    return bool(NEGATION.search(line))


def scan_text_allowing_prohibitions(text: str, lookback: int = 2) -> list[str]:
    """Scan line by line, skipping hits on lines that forbid or disclaim the wording.

    A line counts as a prohibition if it, or one of the ``lookback`` lines before it in
    the same paragraph (a wrapped sentence), contains a negation word.
    """
    lines = (text or "").splitlines()
    out: list[str] = []
    for i, line in enumerate(lines):
        hits = scan_text(line)
        if not hits:
            continue
        window = []
        for j in range(i, max(-1, i - lookback - 1), -1):
            if not lines[j].strip():
                break                      # paragraph break ends the sentence
            window.append(lines[j])
        if any(is_negated(w) for w in window):
            continue
        out.extend(hits)
    return out
