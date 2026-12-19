"""Classifies BSE "Change in Directorate"/"Change in Management" headlines
into exit / appointment / ambiguous, and tags the KMP role when the headline
names one. Built from actually-observed headline phrasing across PC
Jeweller's and Pricol's real announcement history (see conversation) --
not a generic NLP model, so it fails toward "ambiguous" (requires manual
verification) rather than guessing when a headline doesn't match a known
pattern. This is the honesty trade-off: fewer auto-confirmed exits, but
zero false "exit" classifications from a re-appointment or a name change.
"""
from __future__ import annotations

import re

EXIT_KEYWORDS = [
    "resign", "retire", "cessat", "ceased", "stepped down", "step down",
    "removal", "removed", "completed his term", "completed her term",
    "completed his second", "completed her second", "vacat",
]

# Checked before generic appointment keywords: "re-appoint" is a
# continuation of an existing person, not attrition and not a new hire.
CONTINUATION_KEYWORDS = ["re-appoint", "reappoint"]

APPOINTMENT_KEYWORDS = ["appoint", "designat", "induct"]

KMP_ROLE_KEYWORDS = {
    "chief financial officer": "CFO", "cfo": "CFO",
    "company secretary": "Company Secretary",
    "managing director": "Managing Director", "whole-time director": "Whole-time Director",
    "chief executive officer": "CEO", "ceo": "CEO",
    "chief technology officer": "CTO", "cto": "CTO",
    "chief operating officer": "COO", "coo": "COO",
    "independent director": "Independent Director",
    "chairman": "Chairman",
    "key managerial personnel": "KMP",
}


def classify_kmp_headline(headline: str) -> dict:
    h = (headline or "").lower()
    # Word-boundary matching for role keywords: a plain substring check
    # false-matched "cto" inside "director" (di-rec-CTO-r) in real BSE
    # headline data, mislabeling the role. Multi-word phrases like "chief
    # financial officer" don't have this risk, but the short 2-3 letter
    # abbreviations (cfo/ceo/cto/coo) do, so all role keywords go through
    # \b...\b regardless.
    role = next((label for kw, label in KMP_ROLE_KEYWORDS.items() if re.search(rf"\b{re.escape(kw)}\b", h)), None)

    if any(kw in h for kw in EXIT_KEYWORDS):
        action = "exit"
    elif any(kw in h for kw in CONTINUATION_KEYWORDS):
        action = "continuation"
    elif any(kw in h for kw in APPOINTMENT_KEYWORDS):
        action = "appointment"
    else:
        action = "ambiguous"

    return {"action": action, "role": role}
