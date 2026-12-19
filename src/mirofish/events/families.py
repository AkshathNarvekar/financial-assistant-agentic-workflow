"""Event families: one name for the same release across data sources.

FMP calls a release "Inflation Rate YoY"; investing.com calls it "CPI (YoY) (Oct)". Both map to family
``cpi`` and measure ``YoY``, so the history from one source can be compared with the upcoming list from
another. Surprise scores are only ever compared inside one ``series_key`` (country, family, measure).

Pure functions, no I/O.
"""

from __future__ import annotations

import re

#: Families that mark a day with no trading and are not events to simulate.
HOLIDAY_FAMILIES = {"holiday"}

#: Families of the three-star events in the meeting list (investing.com high importance), by region.
#: A row is also three-star when FMP itself rates it High (see build.py).
STAR3_FAMILIES = {
    "US": {
        "fed_rate", "fomc_statement", "fomc_minutes", "fomc_projections", "fed_speech",
        "cpi", "core_cpi", "ppi", "core_ppi", "pce", "core_pce", "nfp", "unemployment",
        "jobless_initial", "adp", "jolts", "retail", "core_retail", "gdp", "durable_goods",
        "ism_mfg", "ism_mfg_prices", "ism_services", "ism_services_prices", "pmi_mfg", "pmi_services",
        "consumer_confidence", "michigan", "new_home_sales", "chicago_pmi", "philly_fed", "crude_inventories",
        "personal_income", "personal_spending", "jackson_hole",
    },
    # India: FMP rates almost nothing High, so the market-moving releases are listed here (basis: curated_india).
    # Indian data releases (WPI, IIP, PMIs, trade) are included as context: they show on the calendar with low weight. Weekly FX reserves are left out (noise).
    "IN": {"rbi_rate", "rbi_press", "in_gdp", "in_cpi", "in_budget", "in_election", "in_wpi", "in_iip", "in_pmi_mfg", "in_pmi_services", "in_trade"},
}

_PERIOD_TAG = re.compile(
    r"\((?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec|q[1-4]|h[12]|\d{4}|[a-z]{3}/\d{1,2}|\d{1,2}/\d{1,2})\)",
    re.IGNORECASE,
)
_MEASURE = re.compile(r"\b(yoy|mom|qoq)\b", re.IGNORECASE)
_PAREN = re.compile(r"[()]")

# (family, regex) in priority order. First match wins, so specific rules come before general ones.
_US_RULES: list[tuple[str, str]] = [
    ("holiday", r"holiday|thanksgiving|christmas|good friday|independence day|juneteenth|labor day|memorial day|new year|martin luther|presidents day|columbus day|veterans day|early close"),
    ("fed_rate", r"fed interest rate decision|fomc rate decision|federal funds rate"),
    ("fomc_statement", r"fomc statement"),
    ("fomc_minutes", r"fomc (meeting )?minutes"),
    ("fomc_projections", r"fomc economic projections"),
    ("fed_speech", r"fed chair|fed .*speaks|powell|warsh|monetary policy report|^press conference|fomc press"),
    ("jackson_hole", r"jackson hole"),
    ("us_politics", r"president|elections?\b|senate|g7|g20|trade deal|trump|biden|yellen|debt ceiling|shutdown|tariff"),
    ("core_cpi", r"core (inflation rate|cpi)"),
    ("cpi", r"^(inflation rate|cpi)"),
    ("core_ppi", r"core (producer price|ppi)"),
    ("ppi", r"producer price|^ppi"),
    ("core_pce", r"core pce"),
    ("pce", r"^pce|pce price"),
    ("nfp", r"non.?farm payrolls?"),
    ("unemployment", r"^unemployment rate"),
    ("jobless_initial", r"initial jobless claims"),
    ("jobless_continuing", r"continuing jobless"),
    ("jobless_4w", r"jobless claims 4"),
    ("adp", r"adp"),
    ("jolts", r"jolts"),
    ("core_retail", r"core retail sales|retail sales ex"),
    ("retail", r"^retail sales"),
    ("gdp", r"^gdp"),
    ("personal_income", r"personal income"),
    ("personal_spending", r"personal spending"),
    ("ism_mfg_prices", r"ism manufacturing prices"),
    ("ism_mfg", r"ism manufacturing"),
    ("ism_services_prices", r"ism (non-manufacturing|services) prices"),
    ("ism_services", r"ism (non-manufacturing|services)"),
    ("pmi_mfg", r"s&p global manufacturing pmi"),
    ("pmi_services", r"s&p global services pmi"),
    ("durable_goods", r"durable goods"),
    ("consumer_confidence", r"cb consumer confidence|conference board consumer"),
    ("michigan", r"michigan"),
    ("new_home_sales", r"^new home sales"),
    ("housing", r"housing starts|building permits|existing home sales|pending home sales"),
    ("trade_balance", r"balance of trade|goods trade balance|^trade balance"),
    ("crude_inventories", r"crude oil inventories|eia crude"),
    ("philly_fed", r"philadelphia fed|philly fed"),
    ("empire_state", r"empire state"),
    ("chicago_pmi", r"chicago pmi"),
]
_IN_RULES: list[tuple[str, str]] = [
    ("holiday", r"holiday|jayanti|christmas|diwali|dussehra|\bholi\b|republic day|independence day|\beid\b|mahavir|ambedkar|good friday|ganesh|gandhi|maharashtra day|muharram|bakri|moharram|ram navami|guru nanak|buddha"),
    ("rbi_press", r"rbi press conference|rbi monetary policy|mpc (meeting )?minutes"),
    ("rbi_other", r"reverse repo|cash reserve|financial stability report|standing deposit"),     # not the policy repo rate, so not an RBI decision
    ("rbi_rate", r"interest rate decision|repo rate|rbi interest"),
    ("in_gdp", r"^gdp"),
    ("in_cpi", r"^(inflation rate|cpi)"),
    ("in_wpi", r"wholesale|^wpi"),
    ("in_iip", r"industrial production|^iip"),
    ("in_pmi_mfg", r"manufacturing pmi"),
    ("in_pmi_services", r"services pmi"),
    ("in_trade", r"balance of trade|trade balance"),
    ("in_budget", r"^budget|union budget"),
    ("in_election", r"election"),
    ("in_fx_reserves", r"foreign exchange reserves|fx reserves"),
]
_COMPILED = {
    "US": [(f, re.compile(p, re.IGNORECASE)) for f, p in _US_RULES],
    "IN": [(f, re.compile(p, re.IGNORECASE)) for f, p in _IN_RULES],
}


def clean_name(name: str) -> str:
    """The event name without period tags such as "(Oct)" or "(Q3)", lower-cased, spaces collapsed.
    The measure in brackets, "(MoM)", is kept as a word so the classifier and measure() can see it."""
    text = _PERIOD_TAG.sub(" ", str(name or ""))
    text = _PAREN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def measure(name: str) -> str:
    """'YoY', 'MoM', 'QoQ' when the name states it, else ''."""
    m = _MEASURE.search(str(name or ""))
    return m.group(1).upper().replace("YOY", "YoY").replace("MOM", "MoM").replace("QOQ", "QoQ") if m else ""


def classify(country: str, name: str) -> str:
    """Family of a release for a country ('US' or 'IN'); 'other' when no rule matches or the country has no rules."""
    rules = _COMPILED.get(str(country or "").upper())
    if not rules:
        return "other"
    base = _MEASURE.sub(" ", clean_name(name)).strip()
    base = re.sub(r"\s+", " ", base)
    for family, rx in rules:
        if rx.search(base):
            return family
    return "other"


# The headline release of each family, as a pattern on the cleaned name without its measure. A name that matches is the
# family's main series in every source; any other name in the family is a variant with a series of its own (new orders,
# ex food and energy, a regional sub-index). A family not listed here is a single series. A pattern that can never match
# makes every name its own series (used where no list entry needs matching).
_NEVER = r"(?!x)x"
_HEADLINE = {
    "cpi": r"^(inflation rate|cpi)$", "core_cpi": r"^(core inflation rate|core cpi)$",
    "ppi": r"^(producer price index|ppi)$", "core_ppi": r"^core ppi$",
    "pce": r"^pce price index$", "core_pce": r"^core pce price index$",
    "nfp": r"^non ?farm payrolls$", "gdp": r"^(gdp|gdp growth rate)$",
    "ism_mfg": r"^ism manufacturing pmi$", "ism_services": r"^ism (services|non-manufacturing) pmi$",
    "michigan": r"^michigan consumer sentiment$", "philly_fed": r"^philadelphia fed manufacturing index$",
    "retail": r"^retail sales$", "core_retail": r"^(core retail sales|retail sales ex autos)$",
    "new_home_sales": r"^new home sales$", "jolts": r"^jolts job openings$",
    "crude_inventories": r"^(crude oil inventories|eia crude oil stocks change)$",
    "durable_goods": r"^durable goods orders$", "trade_balance": r"^balance of trade$",
    "adp": r"^adp (nonfarm )?employment change$", "housing": _NEVER, "fed_speech": _NEVER, "us_politics": _NEVER,
    "in_cpi": r"^inflation rate$", "in_gdp": r"^gdp growth rate$",
}
_HEADLINE_RX = {k: re.compile(v, re.IGNORECASE) for k, v in _HEADLINE.items()}


def variant(family: str, name: str) -> str:
    """'' for the family's headline series, else a short slug of the name (a separate series)."""
    rx = _HEADLINE_RX.get(family)
    if rx is None:
        return ""
    base = re.sub(r"\s+", " ", _MEASURE.sub(" ", clean_name(name))).strip()
    return "" if rx.search(base) else re.sub(r"[^a-z0-9]+", "_", base).strip("_")


def series_key(country: str, family: str, meas: str, name: str = "") -> str:
    """Stable id of one numeric series. Unclassified releases and variants keep their cleaned name so they never mix."""
    if family == "other":
        tail = "other:" + re.sub(r"\s+", " ", _MEASURE.sub(" ", clean_name(name))).strip()
    else:
        v = variant(family, name)
        tail = f"{family}~{v}" if v else family
    return f"{str(country).upper()}:{tail}:{meas or '-'}"


def is_star3(country: str, family: str, fmp_impact: str | None, headline: bool = True) -> tuple[bool, str]:
    """(three-star?, basis). Basis is 'fmp_high', 'manual_list' (US families from the meeting list), 'curated_india' or ''."""
    if family in HOLIDAY_FAMILIES:
        return False, ""
    imp = str(fmp_impact or "").lower()
    if imp == "high":
        return True, "fmp_high"
    c = str(country).upper()
    # List-based starring covers the headline release only: variants and sub-indices FMP rates Low stay out.
    if headline and family in STAR3_FAMILIES.get(c, set()) and imp != "low":
        return True, "curated_india" if c == "IN" else "manual_list"
    return False, ""
