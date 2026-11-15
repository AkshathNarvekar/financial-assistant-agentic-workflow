"""
Ranked search over the classified universe.

Why not a plain dropdown: people search by the name they know, which is often not the
exchange symbol or the current legal name (Zomato is listed as ETERNAL, Tata Motors split
into TMPV/TMCV, Mamaearth is HONASA). The ranking, strongest first:

    exact ticker > curated alias (former name, brand, abbreviation) > ticker prefix >
    every query word starts a word in the company name > substring of the name >
    sector > fuzzy match (typos)

Pure functions over a DataFrame, so the ranking is unit-tested without a browser.
"""

import difflib
import re
from typing import Dict, List

import pandas as pd

# Former names, brands and abbreviations that do not appear in the symbol or the current
# company name. A target missing from the data passed to search_stocks is ignored, so a
# delisting cannot break search.
ALIASES: Dict[str, List[str]] = {
    "zomato": ["ETERNAL.NS"],
    "blinkit": ["ETERNAL.NS"],
    "mamaearth": ["HONASA.NS"],
    "policybazaar": ["POLICYBZR.NS"],
    "hul": ["HINDUNILVR.NS"],
    "jio": ["JIOFIN.NS"],
    "tatamotors": ["TMPV.NS", "TMCV.NS"],  # the pre-demerger symbol people still type
    "mcdowell": ["UNITDSPR.NS"],
    "tisco": ["TATASTEEL.NS"],
    "hdfc ltd": ["HDFCBANK.NS"],
    "tatamtr": ["TMPV.NS", "TMCV.NS"],
    "bob": ["BANKBARODA.NS"],
    "ranbaxy": ["SUNPHARMA.NS"],
    "kingfisher": ["UBL.NS"],
    "l and t": ["LT.NS"],
    "lt": ["LT.NS"],
    "ril": ["RELIANCE.NS"],
    "paytm": ["PAYTM.NS"],
    "ola": ["OLAELEC.NS"],
    "nykaa": ["NYKAA.NS"],
    "swiggy": ["SWIGGY.NS"],
    "hindustan lever": ["HINDUNILVR.NS"],
    "vodafone idea": ["IDEA.NS"],
    "sbi": ["SBIN.NS"],
    "airtel": ["BHARTIARTL.NS"],
}

_RESULT_COLUMNS = ["ticker", "company_name", "sector", "cycle_phase", "match", "score"]


def _compact(text) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _tokens(text) -> List[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


_QUERY_STOPWORDS = {"ltd", "limited", "inc", "corp", "corporation", "company", "co", "pvt", "private", "the"}
SECTOR_SYNONYMS = {"it": "technology", "tech": "technology", "software": "technology"}


def _clean_query(query: str) -> str:
    """Make a typed or pasted query comparable: drop an exchange suffix ('TCS.NS' is 'TCS') and
    corporate filler ('tcs ltd' is 'tcs'), unless that would leave nothing."""
    text = str(query).strip()
    text = re.sub(r"\.(NS|BO)$", "", text, flags=re.IGNORECASE)
    kept = [w for w in text.split() if w.lower().strip(".,") not in _QUERY_STOPWORDS]
    return " ".join(kept)  # a query made only of filler words ("limited") matches nothing useful


def _base_symbol(ticker: str) -> str:
    return re.sub(r"\.(NS|BO)$", "", str(ticker), flags=re.IGNORECASE)


def search_stocks(query: str, universe: pd.DataFrame, limit: int = 10,
                  aliases: Dict[str, List[str]] = ALIASES) -> pd.DataFrame:
    """Top `limit` matches for `query` with the reason each matched. Needs the universe
    columns ticker, company_name, sector, cycle_phase."""
    query = _clean_query(query)
    q_compact, q_tokens = _compact(query), _tokens(query)
    if not q_compact:
        return pd.DataFrame(columns=_RESULT_COLUMNS)

    alias_targets = set()
    for key, targets in aliases.items():
        k = _compact(_clean_query(key))
        # A partial alias only counts when most of it is typed: "zoma" means zomato, but
        # "tata" must not pull in the "tatamotors" alias ahead of every other Tata company.
        if q_compact == k or (k.startswith(q_compact) and len(q_compact) >= max(4, 0.6 * len(k))):
            alias_targets.update(targets)

    scored = []
    for ticker, name, sector, phase in zip(universe["ticker"], universe["company_name"],
                                           universe["sector"], universe["cycle_phase"]):
        symbol = _compact(_base_symbol(ticker))
        name_tokens = _tokens(name)
        name_compact = _compact(name)
        score, why = 0, ""
        if q_compact == symbol:
            score, why = 100, "ticker"
        elif SECTOR_SYNONYMS.get(q_compact) == _compact(sector):
            score, why = 85, "sector"
        elif ticker in alias_targets:
            score, why = 95, "known as"
        elif len(q_compact) >= 2 and symbol.startswith(q_compact):
            score, why = 80 - min(len(symbol) - len(q_compact), 10) * 0.5, "ticker starts with"
        elif (len(q_compact) >= 2 and q_tokens and all(len(qt) >= 2 for qt in q_tokens)
              and all(any(nt.startswith(qt) for nt in name_tokens) for qt in q_tokens)):
            first = name_tokens[:1] and name_tokens[0].startswith(q_tokens[0])
            score, why = (75 if first else 70), "company name"
        elif len(q_compact) >= 5 and q_compact in name_compact:
            score, why = 55, "company name contains"
        elif q_tokens and (all(qt in _compact(sector) for qt in q_tokens) and len(q_compact) >= 3
                           or SECTOR_SYNONYMS.get(q_compact) == _compact(sector)):
            score, why = 40, "sector"
        if score:
            scored.append((ticker, name, sector, phase, why, score))

    if len(scored) < limit and len(q_compact) >= 3 and not any(row[5] >= 90 for row in scored):
        # Typos. Candidates: ticker symbols, whole company names and single name words, so
        # "infosis" can find "infosys limited". When several candidates are equally similar the
        # kind of text breaks the tie: a symbol beats a whole name beats a word inside a name,
        # otherwise every company with "reliance" in its name would outrank RELIANCE itself.
        seen = {row[0] for row in scored}
        by_text: Dict[str, List[tuple]] = {}
        for t, n in zip(universe["ticker"], universe["company_name"]):
            if t in seen:
                continue
            by_text.setdefault(_compact(_base_symbol(t)), []).append((t, 4))
            by_text.setdefault(_compact(n), []).append((t, 2))
            for word in (w for w in _tokens(n) if len(w) >= 4):
                by_text.setdefault(word, []).append((t, 0))
        info = universe.set_index("ticker")
        for text in difflib.get_close_matches(q_compact, list(by_text), n=limit * 3, cutoff=0.78):
            ratio = difflib.SequenceMatcher(None, q_compact, text).ratio()
            for t, bonus in by_text[text]:
                if t in seen:
                    continue
                seen.add(t)
                scored.append((t, info.at[t, "company_name"], info.at[t, "sector"], info.at[t, "cycle_phase"],
                               "similar spelling", 20 + ratio * 20 + bonus))

    if not scored:
        return pd.DataFrame(columns=_RESULT_COLUMNS)
    out = pd.DataFrame(scored, columns=["ticker", "company_name", "sector", "cycle_phase", "match", "score"])
    out["_len"] = out["ticker"].str.len()
    return (out.sort_values(["score", "_len", "ticker"], ascending=[False, True, True])
            .drop(columns="_len").head(limit).reset_index(drop=True))


def looks_like_symbol(query: str) -> bool:
    """A single token that could be an exchange symbol, so a live lookup is a sensible offer."""
    text = str(query).strip()
    return bool(re.fullmatch(r"[A-Za-z0-9&\-]{1,20}(\.(NS|BO))?", text, flags=re.IGNORECASE))


def normalise_symbol(query: str, exchange: str = "NSE") -> str:
    """'tcs' + NSE -> 'TCS.NS'; an explicit .NS/.BO suffix wins over `exchange`."""
    text = str(query).strip().upper()
    if text.endswith((".NS", ".BO")):
        return text
    return f"{text}.{'BO' if exchange.upper() == 'BSE' else 'NS'}"


def find_excluded(query: str, excluded: pd.DataFrame) -> str:
    """The listed-but-unclassified symbol the query names exactly (so the page can say why it
    is missing rather than "not found"), or an empty string."""
    q = _compact(_base_symbol(str(query).strip()))
    if not q or excluded is None or excluded.empty:
        return ""
    for ticker in excluded["ticker"]:
        if _compact(_base_symbol(ticker)) == q:
            return str(ticker)
    return ""
