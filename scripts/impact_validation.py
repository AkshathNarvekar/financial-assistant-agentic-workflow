"""Run the pre-registered impact validation and write docs/impact_validation.json.

    C:\\Users\\aarya\\venvs\\mirofish\\Scripts\\python.exe scripts\\impact_validation.py

The protocol and every constant live in ``mirofish.impact.validation`` (read its
docstring); this script only loads data, runs it and writes the report. Nothing is
tuned here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mirofish.contracts.shock import CatalogueEvent  # noqa: E402
from mirofish.core.config import Config  # noqa: E402
from mirofish.impact.loader import load_panel  # noqa: E402
from mirofish.impact.validation import build_report  # noqa: E402


def main() -> int:
    cfg = Config()
    panel = load_panel(None, cfg)
    if panel.empty:
        print("no price data found; nothing written:", "; ".join(panel.notes))
        return 1
    raw = yaml.safe_load((ROOT / "config" / "events.yaml").read_text(encoding="utf-8")) or {}
    catalogue = [CatalogueEvent.model_validate(e) for e in raw.get("events", [])]
    report = build_report(panel, catalogue)
    out = ROOT / "docs" / "impact_validation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    v = report["verdict"]
    print(f"verdict: {v['label']} (headline_passed={v['headline_passed']})")
    print(f"events: {report['n_events']} evaluated of {report['n_events_measurable']} measurable "
          f"of {report['n_events_catalogue']} in catalogue; stocks/event ~{report['n_stocks']}")
    print("headline:", json.dumps(v["headline"]))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
