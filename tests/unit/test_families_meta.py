"""Event family presentation facts: groups, India-first ordering and the safety defaults."""

from __future__ import annotations

import yaml

from mirofish.events import families as fam
from mirofish.forecast import families_meta as fm


def test_every_family_the_dataset_can_produce_is_described():
    t = fm.table()["families"]
    produced = {f for s in fam.STAR3_FAMILIES.values() for f in s}
    missing = sorted(f for f in produced if f not in t)
    assert not missing, missing
    for name, f in t.items():
        assert f["group"] in fm.GROUP_ORDER and f["origin"] in fm.ORIGIN_LABEL and f["label"] and f["what"] and f["why"], name
        assert isinstance(f.get("channels", []), list)


def test_indian_families_are_grouped_as_india_and_us_ones_as_spillover():
    assert fm.info("rbi_rate")["is_india"] and fm.info("rbi_rate")["origin_label"] == "India"
    assert fm.info("in_budget")["group"] == "india_political"
    fed = fm.info("fed_rate")
    assert not fed["is_india"] and fed["group_label"] == "Global spillover: US" and "rupee" in fed["why"]
    assert fm.info("shock_global_shock")["group"] == "global_shock"


def test_unknown_families_get_a_safe_default_by_name():
    a, b, c = fm.info("in_new_thing"), fm.info("shock_new"), fm.info("mystery_release")
    assert a["is_india"] and a["origin"] == "IN" and b["group"] == "global_shock" and c["group"] == "us_spillover"
    assert c["label"] == "Mystery release" and c["why"] == "" and c["channels"] == []


def test_a_situation_is_named_by_its_indian_family_first_and_sorted_india_first():
    assert fm.lead_family("cpi|fed_rate|rbi_rate") == "rbi_rate"
    assert fm.lead_family("cpi|fed_rate") == "fed_rate"                          # equal weight: the title priority picks the Fed
    assert fm.lead_family("") == ""
    assert fm.situation_group("cpi|rbi_rate") == "india" and fm.situation_group("cpi|nfp") == "global"


def test_the_descriptions_stay_descriptive_and_free_of_advice_wording():
    import re

    bad = re.compile(r"(?<![\w-])(?:buy|sell|targets?|stops?|entry|exit|exposure|overweight|underweight|position[- ]siz\w*|will rise|will fall|guaranteed)(?![\w-])", re.IGNORECASE)
    text = yaml.safe_load(open(fm._DEFAULT_PATH, encoding="utf-8"))
    for name, f in text["families"].items():
        for field in ("what", "why", "label"):
            assert not bad.search(f.get(field, "")), (name, field)
