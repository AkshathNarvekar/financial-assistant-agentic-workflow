#!/usr/bin/env python3
"""Offline demo: run all 18 agents, print a summary, write an HTML report.

Needs no API keys and no network. This is the script to run in front of a panel.

    python scripts/demo_run.py
"""

from __future__ import annotations

import sys
import webbrowser
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


def main() -> int:
    from mirofish.core.config import get_config
    from mirofish.core.dag import build_plan
    from mirofish.core.orchestrator import Orchestrator
    from mirofish.core.registry import catalog, load_all_agents
    from mirofish.core.telemetry import setup_logging
    from mirofish.reporting import render_text_summary, write_report

    config = get_config()
    setup_logging(config, "INFO")
    load_all_agents()

    print("=" * 72)
    print("MiroFish demo — offline mode, synthetic data, no credentials required")
    print("=" * 72)

    rows = catalog()
    deterministic = sum(1 for r in rows if r["kind"] == "deterministic")
    print(f"\nRegistered agents : {len(rows)}")
    print(f"  deterministic   : {deterministic}")
    print(f"  LLM-backed      : {len(rows) - deterministic}")

    plan = build_plan(config.dag_spec())
    print(f"\nExecution plan    : {len(plan.waves)} waves, "
          f"max parallelism {plan.max_parallelism}")
    for i, wave in enumerate(plan.waves, 1):
        print(f"  wave {i}: {', '.join(wave)}")

    print("\nRunning pipeline...\n")
    ctx = Orchestrator(config).run_sync(as_of=date.today(), offline=True)

    print(render_text_summary(ctx))

    report_path = write_report(ctx, config)
    print(f"\nHTML report: {report_path}")

    if "--open" in sys.argv:
        webbrowser.open(report_path.as_uri())

    return 1 if ctx.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
