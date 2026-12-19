"""No advice wording in the app's string literals, the report template, the prompts or the UI doc."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from helpers.wording import (
    FORBIDDEN,
    is_negated,
    scan_text,
    scan_text_allowing_prohibitions,
)

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app"
TEMPLATE = ROOT / "src" / "mirofish" / "reporting" / "templates" / "report.html"
PROMPTS = ROOT / "src" / "mirofish" / "prompts"
UI_DOC = ROOT / "docs" / "ui_flow.md"


# -- the helper itself ---------------------------------------------------------------
@pytest.mark.parametrize("phrase", [
    "Buy now", "we SELL", "a target price of 5", "price-target", "stop loss", "stop-loss at 3",
    "trade view", "position sizing", "position size", "exposure %", "exposure percent", "we predict a rally",
    "it will rise", "will fall next week", "we recommend", "a recommendation",
])
def test_the_forbidden_patterns_catch_the_phrases(phrase):
    assert scan_text(phrase), phrase


@pytest.mark.parametrize("phrase", [
    "A seller of goods", "buyer demand", "targeted outreach", "stopped", "exposure to oil",
    "tradeoffs", "we will see", "plain text",
])
def test_ordinary_words_are_not_flagged(phrase):
    assert scan_text(phrase) == []


def test_scan_text_returns_every_hit_in_order():
    assert scan_text("Sell, then buy; we recommend it.") == ["sell", "buy", "recommend"]
    assert len(FORBIDDEN) == 12 and scan_text("") == [] and scan_text(None) == []


def test_prohibition_lines_are_allowed_but_use_is_not():
    assert scan_text_allowing_prohibitions("Never give buy or sell instructions.") == []
    assert scan_text_allowing_prohibitions("Never give hold, trim,\nbuy or sell\ninstructions.") == []
    assert scan_text_allowing_prohibitions("Not a recommendation.") == []
    assert scan_text_allowing_prohibitions("Nothing here changes.\n\nWe recommend buying.") == ["recommend", "buying"]
    assert scan_text_allowing_prohibitions("Consider a stop loss.") == ["stop loss"]
    assert is_negated("there is no target") and not is_negated("a target price")


# -- app/*.py string literals ------------------------------------------------------------
def string_literals(path: Path):
    """(line, text) of every string constant, f-string pieces included, skipping docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) \
                    and isinstance(body[0].value.value, str):
                docstrings.add(id(body[0].value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
            yield node.lineno, node.value


def looks_like_pattern(text: str) -> bool:
    """A regex the app uses to STRIP these words from free text (an alternation such as
    buy|sell inside a non-capturing group) names them on purpose; it is not UI text."""
    return any(marker in text for marker in ("(?", r"\b", r"\w", r"\s", "[- ]"))


def _app_files():
    return sorted(p for p in APP.glob("*.py"))


def test_there_are_app_files_to_scan():
    assert _app_files()


@pytest.mark.parametrize("path", _app_files(), ids=lambda p: p.name)
def test_app_string_literals_carry_no_advice_wording(path):
    bad = []
    for line, text in string_literals(path):
        hits = scan_text(text)
        if hits and not is_negated(text) and not looks_like_pattern(text):   # forbidding or stripping literals may name them
            bad.append(f"{path.name}:{line}: {hits} in {text[:70]!r}")
    assert not bad, "\n".join(bad)


# -- template, prompts, docs ---------------------------------------------------------------
def _scan_file(path: Path) -> list[str]:
    return scan_text_allowing_prohibitions(path.read_text(encoding="utf-8"))


def test_report_template_has_no_advice_wording():
    assert TEMPLATE.exists()
    assert _scan_file(TEMPLATE) == []


@pytest.mark.parametrize("name", ["decision.j2", "explanation.j2"])
def test_decision_and_explanation_prompts_only_forbid_the_words(name):
    assert (PROMPTS / name).exists()
    assert _scan_file(PROMPTS / name) == []


def test_ui_flow_doc_only_forbids_the_words():
    assert UI_DOC.exists()
    assert _scan_file(UI_DOC) == []
