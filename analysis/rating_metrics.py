"""Rule B2 (Rating Agency Non-Cooperation). BSE files credit-rating letters
under a dedicated "Credit Rating" announcement subcategory -- verified real
against Pricol's filing history: a short, single-page, consistently
formatted letter naming the agency, the rating/outlook, and the facility.

Still returns manual_verification_required, not an auto-triggered
threshold: reliably parsing "is this below BBB-" or "is this an Issuer Not
Cooperating tag" across every rating agency's letter format/wording is not
safe to automate from a handful of samples, but the real snippet is
extracted (not just a link) since these letters are short enough that this
is genuinely useful for an analyst to read inline.
"""
from __future__ import annotations

import io
from typing import Optional

import pdfplumber
import requests

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://www.bseindia.com/",
}


def extract_rating_letter_text(pdf_url: str, max_chars: int = 1200) -> Optional[str]:
    try:
        r = requests.get(pdf_url, headers=_HEADERS, timeout=30)
        if r.status_code != 200:
            return None
        with pdfplumber.open(io.BytesIO(r.content)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages[:2])
            return text[:max_chars].strip() if text.strip() else None
    except Exception:
        return None
