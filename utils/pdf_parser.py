"""Generic PDF text extraction helper.

Real, working utility (not a stub): given a local PDF path or a URL, returns
extracted text and a best-effort table of numeric figures found near known
financial keywords. Intended to be wired into DataCollectionAgent once real
annual-report PDF sources (company IR sites / BSE XBRL) are integrated --
the rest of the pipeline doesn't care where the numbers came from.
"""
import io
import re

import requests
from PyPDF2 import PdfReader

FINANCIAL_KEYWORDS = [
    "revenue", "total income", "net profit", "profit after tax", "pat",
    "cash flow from operating", "contingent liabilit", "promoter",
    "related party", "other income", "employee benefit", "capital work",
]

NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_text_from_path(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_text_from_url(url: str, timeout: int = 15) -> str:
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    reader = PdfReader(io.BytesIO(resp.content))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def find_financial_lines(text: str) -> dict:
    """Scan extracted text line-by-line for known financial keywords and
    pull out the numbers on that line. Returns {keyword: [numbers_found]}."""
    results = {}
    for line in text.splitlines():
        lower = line.lower()
        for kw in FINANCIAL_KEYWORDS:
            if kw in lower:
                nums = [n.replace(",", "") for n in NUMBER_RE.findall(line)]
                nums = [float(n) for n in nums if n not in ("", "-", ".")]
                if nums:
                    results.setdefault(kw, []).append(nums)
    return results
