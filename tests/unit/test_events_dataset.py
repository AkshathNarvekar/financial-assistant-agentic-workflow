"""Events dataset: classification, units, point-in-time surprise, India reaction date, merge with the upcoming list, caching."""

from __future__ import annotations

import json
import math
from datetime import date

import numpy as np
import pandas as pd
import pytest

from mirofish.events import build, families as fam, fmp_fetch


def row(name, when, actual=None, estimate=None, previous=None, impact="High", country="US", unit=""):
    return {"date": when, "country": country, "event": name, "currency": "USD", "previous": previous, "estimate": estimate,
            "actual": actual, "change": None, "impact": impact, "changePercentage": None, "unit": unit}


# ---------------------------------------------------------------------------
# parsing and naming
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,value", [("0.4%", 0.4), ("4.657M", 4_657_000.0), ("200K", 200_000.0), ("-1.2B", -1.2e9),
                                        ("1,234", 1234.0), (" 55.3 ", 55.3), (3, 3.0)])
def test_parse_value(text, value):
    assert build.parse_value(text) == pytest.approx(value)


@pytest.mark.parametrize("text", ["", "-", "nan", None, "abc", float("nan"), float("inf")])
def test_parse_value_blank_or_junk_is_nan(text):
    assert math.isnan(build.parse_value(text))


@pytest.mark.parametrize("fmp,investing,family,meas", [
    ("Producer Price Index MoM", "PPI (MoM) (Oct)", "ppi", "MoM"),
    ("Core Inflation Rate YoY", "Core CPI (YoY) (Oct)", "core_cpi", "YoY"),
    ("Inflation Rate YoY", "CPI (YoY) (Oct)", "cpi", "YoY"),
    ("Core PCE Price Index MoM", "Core PCE Price Index (MoM) (Oct)", "core_pce", "MoM"),
    ("Non Farm Payrolls", "Nonfarm Payrolls (Oct)", "nfp", ""),
    ("GDP Growth Rate QoQ", "GDP (QoQ) (Q3)", "gdp", "QoQ"),
    ("ISM Services PMI", "ISM Non-Manufacturing PMI (Nov)", "ism_services", ""),
    ("Fed Interest Rate Decision", "Fed Interest Rate Decision", "fed_rate", ""),
    ("Initial Jobless Claims", "Initial Jobless Claims", "jobless_initial", ""),
])
def test_same_release_gets_the_same_family_across_sources(fmp, investing, family, meas):
    assert fam.classify("US", fmp) == fam.classify("US", investing) == family
    assert fam.measure(fmp) == fam.measure(investing) == meas
    assert fam.series_key("US", family, meas, fmp) == fam.series_key("US", family, meas, investing)


def test_core_is_not_mistaken_for_headline_and_holidays_are_not_events():
    assert fam.classify("US", "Core Retail Sales (MoM) (Oct)") == "core_retail"
    assert fam.classify("US", "Retail Sales (MoM) (Oct)") == "retail"
    assert fam.classify("US", "United States - Thanksgiving Day - Early close at 13:00 Holiday") == "holiday"
    assert fam.classify("IN", "India - Guru Nanak Jayanti Holiday") == "holiday"
    assert fam.classify("IN", "Interest Rate Decision") == "rbi_rate"
    assert fam.classify("DE", "Inflation Rate YoY") == "other"        # countries without rules never borrow another's


def test_variants_are_separate_series_and_not_starred_from_the_list():
    k = lambda n: fam.series_key("US", fam.classify("US", n), fam.measure(n), n)  # noqa: E731
    assert k("Inflation Rate MoM") != k("CPI n.s.a MoM") and k("Inflation Rate MoM") == k("CPI (MoM) (Oct)")
    assert k("ISM Manufacturing PMI") != k("ISM Manufacturing New Orders")
    assert k("Philadelphia Fed Manufacturing Index (Nov)") != k("Philly Fed Business Conditions (Nov)")
    assert k("Retail Sales Ex Autos MoM") == k("Core Retail Sales (MoM) (Oct)") != k("Retail Sales Ex Gas/Autos MoM")
    assert fam.variant("ism_mfg", "ISM Manufacturing New Orders") == "ism_manufacturing_new_orders"
    assert fam.is_star3("US", "ism_mfg", "Medium", headline=False) == (False, "")
    assert fam.is_star3("US", "ism_mfg", "High", headline=False) == (True, "fmp_high")


def test_the_manual_list_does_not_merge_into_a_sub_series(tmp_path):
    fmp = [row("ISM Manufacturing New Orders", "2026-12-01 15:00:00", None, None, 55.5, impact="Medium"),
           row("ISM Manufacturing PMI", "2026-12-01 15:00:00", None, None, 52.4, impact="High")]
    df, rep = build.build_dataset(fmp, _manual(tmp_path, ["2026-12-01,20:30,US,ISM Manufacturing PMI (Nov),,55.5"]))
    pmi = df[df["event_name"] == "ISM Manufacturing PMI"].iloc[0]
    new_orders = df[df["event_name"] == "ISM Manufacturing New Orders"].iloc[0]
    assert pmi["previous"] == 55.5 and pmi["previous_alt"] == 52.4 and bool(pmi["values_conflict"])
    assert new_orders["previous"] == 55.5 and not new_orders["in_manual_list"] and not new_orders["star3"]


def test_z_scores_are_capped():
    df = _series([3.0, 3.001, 3.0, 3.001, 3.0, 3.001, 3.0, 9.0, 3.0], [3.0] * 9)
    assert df["surprise_z"].abs().max() == build.Z_CAP


def test_unclassified_names_never_share_a_series():
    a = fam.series_key("US", "other", "", "Fed Barkin Speech")
    b = fam.series_key("US", "other", "", "Fed Waller Speech")
    assert a != b


def test_three_star_rules():
    assert fam.is_star3("US", "cpi", "High") == (True, "fmp_high")
    assert fam.is_star3("US", "retail", "Medium") == (True, "manual_list")
    assert fam.is_star3("US", "philly_fed", "Low") == (False, "")      # sub-indices rated Low stay out
    assert fam.is_star3("US", "retail", "") == (True, "manual_list")   # a future row with no rating yet
    assert fam.is_star3("IN", "rbi_rate", "Medium") == (True, "curated_india")
    assert fam.is_star3("US", "holiday", "High") == (False, "")


# ---------------------------------------------------------------------------
# surprise: point in time
# ---------------------------------------------------------------------------

def _series(actuals, forecasts, name="Inflation Rate YoY"):
    rows = [row(name, f"2024-{i + 1:02d}-10 12:30:00", a, f, 0.0) for i, (a, f) in enumerate(zip(actuals, forecasts))]
    df, _ = build.build_dataset(rows)
    return df.sort_values("event_utc").reset_index(drop=True)


def test_surprise_is_actual_minus_forecast_and_z_needs_history():
    df = _series([3.1, 3.2, 3.0, 3.3, 3.1, 3.4, 3.2, 3.5, 3.3], [3.0] * 9)
    assert df["surprise"].round(6).tolist() == pytest.approx([0.1, 0.2, 0.0, 0.3, 0.1, 0.4, 0.2, 0.5, 0.3])
    assert df["surprise_z"].iloc[:6].isna().all()          # fewer than 6 earlier surprises
    assert df["surprise_z"].iloc[6:].notna().all()


def test_surprise_z_uses_only_earlier_rows():
    base = _series([3.1, 3.2, 3.0, 3.3, 3.1, 3.4, 3.2, 3.5, 3.3], [3.0] * 9)
    changed = _series([3.1, 3.2, 3.0, 3.3, 3.1, 3.4, 3.2, 3.5, 9.9], [3.0] * 9)   # only the last actual differs
    pd.testing.assert_series_equal(base["surprise_z"].iloc[:8], changed["surprise_z"].iloc[:8])
    earlier = base["surprise"].iloc[:8]
    assert base["surprise_z"].iloc[8] == pytest.approx(base["surprise"].iloc[8] / earlier.std())


def test_zero_spread_gives_no_z_and_in_line_direction_only_for_exact_zero():
    df = _series([3.0] * 9, [3.0] * 9)
    assert df["surprise_z"].isna().all() and (df["surprise_dir"] == "INLINE").all()


def test_direction_labels():
    df = _series([3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 2.0], [3.0, 3.1, 2.9, 3.0, 3.1, 2.9, 3.0, 3.0, 3.0])
    assert df["surprise_dir"].iloc[-2] == "ABOVE" and df["surprise_dir"].iloc[-1] == "BELOW"


def test_rate_moves_become_up_down_hold():
    rows = [row("Fed Interest Rate Decision", "2024-03-20 18:00:00", 5.50, 5.50, 5.50),
            row("Fed Interest Rate Decision", "2024-09-18 18:00:00", 5.00, 5.00, 5.50),
            row("Fed Interest Rate Decision", "2025-03-19 18:00:00", 5.25, 5.25, 5.00),
            row("Fed Interest Rate Decision", "2026-12-09 19:00:00", None, None, 5.25)]
    df, _ = build.build_dataset(rows)
    assert df["direction"].tolist() == ["HOLD", "DOWN", "UP", ""]
    assert df["rate_move"].iloc[1] == pytest.approx(-0.5)
    assert df["released"].tolist() == [True, True, True, False]


# ---------------------------------------------------------------------------
# India reaction date
# ---------------------------------------------------------------------------

SESSIONS = pd.DatetimeIndex(["2026-11-09", "2026-11-10", "2026-11-11", "2026-11-12", "2026-11-13", "2026-11-16", "2026-11-17"])


def _react(when, **kw):
    df, _ = build.build_dataset([row("Inflation Rate YoY", when, **kw)], sessions=SESSIONS)
    return df.iloc[0]


def test_event_after_the_nse_close_reacts_next_session():
    r = _react("2026-11-13 13:30:00")                      # 19:00 IST, after the 15:30 close
    assert str(r["india_reaction_date"]) == "2026-11-16" and r["reaction_calendar"] == "nse"


def test_event_before_the_close_reacts_the_same_session():
    assert str(_react("2026-11-12 04:30:00")["india_reaction_date"]) == "2026-11-12"   # 10:00 IST, RBI-style


def test_weekend_and_holiday_roll_forward():
    assert str(_react("2026-11-14 04:30:00")["india_reaction_date"]) == "2026-11-16"   # Saturday


def test_unknown_clock_time_uses_the_event_day():
    assert str(_react("2026-11-12 00:00:00")["india_reaction_date"]) == "2026-11-12"


def test_known_indian_holidays_are_skipped_beyond_the_price_archive():
    rows = [row("Inflation Rate YoY", "2026-11-23 13:30:00"), row("Guru Nanak Jayanti", "2026-11-24 00:00:00", impact="None", country="IN")]
    rows[1]["event"] = "India - Guru Nanak Jayanti Holiday"
    df, _ = build.build_dataset(rows, sessions=SESSIONS)
    cpi = df[df["family"] == "cpi"].iloc[0]
    assert str(cpi["india_reaction_date"]) == "2026-11-25"           # the 24th is a market holiday, so the 23rd's release reacts on the 25th


def test_beyond_the_known_calendar_is_marked_approximate():
    r = _react("2026-12-09 19:00:00")
    assert r["reaction_calendar"] == "weekday_approx" and str(r["india_reaction_date"]) == "2026-12-10"


# ---------------------------------------------------------------------------
# upcoming list
# ---------------------------------------------------------------------------

def _manual(tmp_path, lines):
    p = tmp_path / "manual.csv"
    p.write_text("date_ist,time_ist,country,event,forecast,previous\n" + "\n".join(lines) + "\n", encoding="utf-8")
    return build.load_manual(p)


def test_manual_times_are_ist_and_become_utc(tmp_path):
    m = _manual(tmp_path, ["2026-12-10,00:30,US,Fed Interest Rate Decision,,4.00%", "2026-11-26,,US,United States - Thanksgiving Day Holiday,,"])
    assert m["event_utc"].iloc[0] == pd.Timestamp("2026-12-09 19:00") and bool(m["time_known"].iloc[0])
    assert not bool(m["time_known"].iloc[1])


def test_manual_values_are_primary_before_release_and_fmp_values_are_kept(tmp_path):
    fmp = [row("Initial Jobless Claims", "2026-11-19 13:30:00", None, 200.0, 200.0, unit="K"),
           row("Initial Jobless Claims", "2026-11-12 13:30:00", 210.0, 205.0, 200.0, unit="K"),
           row("Producer Price Index MoM", "2026-11-13 13:30:00", None, 0.3, 0.5, unit="%")]
    manual = _manual(tmp_path, ["2026-11-19,19:00,US,Initial Jobless Claims,,200K",
                                "2026-11-13,19:00,US,PPI (MoM) (Oct),0.4%,1.3%"])
    df, rep = build.build_dataset(fmp, manual)
    jc = df[(df["family"] == "jobless_initial") & (df["event_utc"] == "2026-11-19 13:30")].iloc[0]
    assert jc["previous"] == pytest.approx(200.0) and not jc["values_conflict"]          # 200K converted to the series' unit
    ppi = df[df["family"] == "ppi"].iloc[0]
    assert (ppi["forecast"], ppi["previous"]) == (0.4, 1.3) and (ppi["forecast_alt"], ppi["previous_alt"]) == (0.3, 0.5)
    assert bool(ppi["values_conflict"]) and bool(ppi["in_manual_list"]) and ppi["source"] == "fmp+manual"
    assert rep["manual"]["matched"] == 2 and rep["manual"]["conflicts"]


def test_scale_is_detected_when_fmp_has_no_unit_label(tmp_path):
    fmp = [row("New Home Sales", "2026-11-25 15:00:00", None, None, 676.0, impact="Medium", unit="")]
    df, rep = build.build_dataset(fmp, _manual(tmp_path, ["2026-11-25,20:30,US,New Home Sales (Oct),,676K"]))
    r = df.iloc[0]
    assert r["previous"] == pytest.approx(676.0) and not r["values_conflict"] and rep["manual"]["previous_agree"] == 1


def test_a_released_event_keeps_the_fmp_numbers(tmp_path):
    fmp = [row("Producer Price Index MoM", "2026-11-13 13:30:00", 0.35, 0.3, 0.5, unit="%")]
    df, _ = build.build_dataset(fmp, _manual(tmp_path, ["2026-11-13,19:00,US,PPI (MoM) (Oct),0.4%,1.3%"]))
    r = df.iloc[0]
    assert (r["forecast"], r["previous"]) == (0.3, 0.5)


def test_list_rows_missing_from_fmp_are_added_as_three_star(tmp_path):
    df, rep = build.build_dataset([row("Inflation Rate YoY", "2026-10-10 12:30:00", 3.1, 3.0, 3.0)],
                                  _manual(tmp_path, ["2026-11-16,22:30,US,Fed Chair Warsh Speaks,,"]))
    added = df[df["source"] == "manual"].iloc[0]
    assert rep["manual"]["added"] == 1 and bool(added["star3"]) and added["family"] == "fed_speech"


# ---------------------------------------------------------------------------
# whole table
# ---------------------------------------------------------------------------

def test_dataset_shape_ids_and_countries():
    rows = [row("Inflation Rate YoY", "2026-10-10 12:30:00", 3.1, 3.0, 3.0),
            row("Inflation Rate YoY", "2026-10-10 12:30:00", 3.1, 3.0, 3.0),            # exact duplicate
            row("Retail Sales YoY", "2026-10-11 12:30:00", 1.0, 1.0, 1.0, country="DE"),  # not in scope
            row("Interest Rate Decision", "2026-10-07 04:30:00", 5.5, 5.5, 5.25, impact="Medium", country="IN")]
    df, audit = build.build_dataset(rows)
    assert list(df.columns) == build.COLUMNS
    assert len(df) == 2 and df["event_id"].is_unique and set(df["country"]) == {"US", "IN"}
    assert audit["rows"] == 2 and audit["star3_rows"] == 2           # RBI is star3 through the curated India list
    assert df[df["family"] == "rbi_rate"].iloc[0]["direction"] == "UP"


def test_save_and_load_round_trip(tmp_path):
    df, audit = build.build_dataset([row("Inflation Rate YoY", "2026-10-10 12:30:00", 3.1, 3.0, 3.0)])
    paths = build.save_dataset(df, audit, tmp_path)
    back = build.load_events(paths["parquet"])
    assert len(back) == 1 and back["event_id"].iloc[0] == df["event_id"].iloc[0]
    assert json.loads(paths["audit"].read_text())["rows"] == 1 and paths["csv"].exists()


# ---------------------------------------------------------------------------
# fetching and the raw cache
# ---------------------------------------------------------------------------

def test_quarter_chunks_cover_and_clip():
    chunks = fmp_fetch.quarter_chunks(date(2025, 11, 15), date(2026, 5, 10))
    assert chunks == [(date(2025, 11, 15), date(2025, 12, 31)), (date(2026, 1, 1), date(2026, 3, 31)), (date(2026, 4, 1), date(2026, 5, 10))]


class FakeProvider:
    def __init__(self, stop_after=None):
        self.calls, self.stop_after = [], stop_after

    async def _get(self, path, params):
        from mirofish.providers.fmp import FMPPlanLimit

        self.calls.append((params["from"], params["to"]))
        if self.stop_after is not None and len(self.calls) > self.stop_after:
            raise FMPPlanLimit("daily limit reached", "quota", 429)
        return [row("Inflation Rate YoY", f"{params['from']} 12:30:00", 3.0, 3.0, 3.0)]


def test_closed_quarters_come_from_disk_and_recent_ones_are_refetched(tmp_path):
    today = date(2026, 11, 16)
    first = FakeProvider()
    r1 = fmp_fetch.fetch_calendar(date(2026, 1, 1), date(2026, 12, 31), tmp_path, today=today, provider=first)
    assert r1.requests == 4 and len(r1.rows) == 4
    second = FakeProvider()
    r2 = fmp_fetch.fetch_calendar(date(2026, 1, 1), date(2026, 12, 31), tmp_path, today=today, provider=second)
    assert r2.from_cache == 3 and len(second.calls) == 1 and second.calls[0][0] == "2026-10-01"   # only the open quarter


def test_plan_limit_stops_cleanly_and_keeps_what_was_fetched(tmp_path):
    rep = fmp_fetch.fetch_calendar(date(2025, 1, 1), date(2025, 12, 31), tmp_path, today=date(2026, 11, 16), provider=FakeProvider(stop_after=2))
    assert rep.requests == 2 and len(rep.rows) == 2 and rep.stopped and len(rep.missing) == 2
    assert len(list(tmp_path.glob("fmp_calendar_*.json"))) == 2


def test_refresh_ignores_the_cache(tmp_path):
    today = date(2026, 11, 16)
    fmp_fetch.fetch_calendar(date(2025, 1, 1), date(2025, 3, 31), tmp_path, today=today, provider=FakeProvider())
    again = FakeProvider()
    fmp_fetch.fetch_calendar(date(2025, 1, 1), date(2025, 3, 31), tmp_path, today=today, provider=again, refresh=True)
    assert len(again.calls) == 1
