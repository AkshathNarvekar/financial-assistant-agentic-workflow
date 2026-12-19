"""Reads docs/backtest_scorecard.json (written by scripts/backtest_scorecard.py) defensively."""

from __future__ import annotations

import json

import streamlit as st

import mf_data

PATH = mf_data.PROJECT_ROOT / "docs" / "backtest_scorecard.json"
MISSING = "The backtest scorecard has not been generated yet. Run `python scripts/backtest_scorecard.py` from the mirofish folder."


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> dict | None:
    try:
        data = json.loads(open(path, encoding="utf-8").read())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def load() -> dict | None:
    try:
        mtime = PATH.stat().st_mtime
    except OSError:
        return None
    return _load(str(PATH), mtime)


def accuracy_pct(value) -> float | None:
    n = mf_data.num(value)
    if n is None:
        return None
    return n * 100.0 if 0.0 <= n <= 1.0 else n


def rows(card: dict) -> list[dict]:
    out = []
    for r in mf_data.as_list(card.get("rows")):
        if isinstance(r, dict) and r.get("name") and accuracy_pct(r.get("accuracy")) is not None:
            out.append({"Method": mf_data.safe_text(r["name"]), "Accuracy (%)": accuracy_pct(r["accuracy"]),
                        "Brier score": mf_data.num(r.get("brier"))})
    return out


def difference_sentence(label: str, block: dict) -> str | None:
    """The comparison against one baseline, in plain words."""
    diff, lo, hi = (mf_data.num(block.get(k)) for k in ("diff_pp", "ci_low", "ci_high"))
    if diff is None:
        return None
    side = "higher" if diff > 0 else "lower" if diff < 0 else "the same"
    head = (f"Against {label}, the system's accuracy was {abs(diff):.1f} percentage points {side}."
            if diff else f"Against {label}, the system's accuracy was the same.")
    if lo is None or hi is None:
        return head
    verdict = ("The range includes zero, so this does not show a real difference."
               if lo <= 0 <= hi else
               "The whole range is above zero." if lo > 0 else "The whole range is below zero.")
    return f"{head} Allowing for overlapping test windows, the plausible range is {lo:+.1f} to {hi:+.1f} points. {verdict}"
