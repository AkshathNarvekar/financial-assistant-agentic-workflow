"""MiroFish command line.

    mirofish doctor              what is actually live vs stubbed
    mirofish graph               print the resolved 18-agent execution plan
    mirofish agents              inventory of the swarm
    mirofish run --offline       full pipeline, no credentials needed
    mirofish discover            scan full archive for small-cap candidates
    mirofish agent market_regime run one agent plus its dependencies
    mirofish backtest            walk-forward validation + fit calibration
    mirofish calibrate           refit calibration from the live forecast log
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import date, datetime
from pathlib import Path

import typer

app = typer.Typer(
    name="mirofish",
    help="Layered multi-agent swarm for Indian equity market intelligence.",
    add_completion=False,
    no_args_is_help=True,
)


def _echo(msg: str = "") -> None:
    typer.echo(msg)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise typer.BadParameter(f"expected YYYY-MM-DD, got '{value}'") from exc


# ---------------------------------------------------------------------------
@app.command()
def run(
    as_of: str = typer.Option(None, "--as-of", help="Analysis date (YYYY-MM-DD). Default: today."),
    offline: bool = typer.Option(False, "--offline", help="Synthetic data, no API keys required."),
    report: bool = typer.Option(False, "--report", help="Write an HTML report."),
    save: bool = typer.Option(False, "--save", help="Persist the run to DuckDB."),
    json_out: bool = typer.Option(False, "--json", help="Print the run artifact as JSON."),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Run the full 18-agent pipeline."""
    from mirofish.core.config import get_config
    from mirofish.core.orchestrator import Orchestrator
    from mirofish.core.telemetry import setup_logging

    config = get_config()
    setup_logging(config, log_level)
    if offline:
        config.offline = True

    orchestrator = Orchestrator(config)
    ctx = asyncio.run(orchestrator.run(as_of=_parse_date(as_of), offline=offline or None))

    from mirofish.reporting import render_text_summary, write_markdown_report, write_report

    _echo(render_text_summary(ctx))

    if report:
        path = write_report(ctx, config)
        _echo(f"\nHTML report: {path}")
        md_path = write_markdown_report(ctx, config)
        _echo(f"Markdown report: {md_path}")

    if save:
        from mirofish.storage import DuckDBStore

        with DuckDBStore(config) as store:
            store.save_run(ctx)
        _echo("Run persisted to DuckDB.")

    if json_out:
        _echo(json.dumps(ctx.to_dict(), indent=2, default=str))

    if ctx.failed:
        raise typer.Exit(code=1)


# ---------------------------------------------------------------------------
@app.command()
def agent(
    name: str = typer.Argument(..., help="Agent name, e.g. market_regime"),
    as_of: str = typer.Option(None, "--as-of"),
    offline: bool = typer.Option(True, "--offline/--online", help="Default offline for quick checks."),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Run a single agent plus everything it depends on."""
    from mirofish.core.config import get_config
    from mirofish.core.orchestrator import Orchestrator
    from mirofish.core.telemetry import setup_logging

    config = get_config()
    setup_logging(config, log_level)

    orchestrator = Orchestrator(config)
    if name not in orchestrator.plan.nodes:
        _echo(f"Unknown agent '{name}'. Known agents:")
        for n in sorted(orchestrator.plan.nodes):
            _echo(f"  {n}")
        raise typer.Exit(code=1)

    ctx = asyncio.run(
        orchestrator.run(as_of=_parse_date(as_of), offline=offline, only=[name])
    )

    output = ctx.get(name)
    if output is None:
        _echo(f"\n{name} produced no output. Failed: {ctx.failed.get(name, 'unknown')}")
        raise typer.Exit(code=1)

    _echo(f"\n--- {name} output ---")
    _echo(json.dumps(output.model_dump(mode="json"), indent=2, default=str))


# ---------------------------------------------------------------------------
@app.command()
def graph(
    mermaid: bool = typer.Option(False, "--mermaid", help="Emit Mermaid for slides/docs."),
) -> None:
    """Print the resolved execution plan (or the DAG as Mermaid)."""
    from mirofish.core.config import get_config
    from mirofish.core.dag import build_plan, to_mermaid
    from mirofish.core.registry import load_all_agents

    config = get_config()
    load_all_agents()
    plan = build_plan(config.dag_spec())

    if mermaid:
        _echo(to_mermaid(plan))
        return

    _echo(plan.render())
    _echo(f"\nMax parallelism: {plan.max_parallelism} agents in one wave")


# ---------------------------------------------------------------------------
@app.command()
def agents() -> None:
    """List all registered agents."""
    from mirofish.core.registry import catalog

    rows = catalog()
    _echo(f"{'#':>3}  {'AGENT':<24} {'L':<3} {'KIND':<14} DESCRIPTION")
    _echo("-" * 100)
    for row in rows:
        _echo(
            f"{row['id']:>3}  {row['name']:<24} L{row['layer']:<2} "
            f"{row['kind']:<14} {row['description']}"
        )
    deterministic = sum(1 for r in rows if r["kind"] == "deterministic")
    _echo(
        f"\n{len(rows)} agents · {deterministic} deterministic · "
        f"{len(rows) - deterministic} LLM-backed"
    )


# ---------------------------------------------------------------------------
@app.command()
def doctor() -> None:
    """Report exactly which data sources and models are live."""
    from mirofish.core.config import get_config
    from mirofish.providers import health_report
    from mirofish.providers.local_history import LocalHistoryProvider

    config = get_config()
    _echo(f"Project root : {config.root}")
    _echo(f"Offline mode : {config.offline}")
    _echo(f"Benchmark    : {config.benchmark}")
    _echo(f"Universe     : {len(config.all_symbols)} symbols across {len(config.sectors)} sectors")

    _echo("\nPROVIDERS")
    for row in health_report(config):
        mark = "OK  " if row["available"] else "DOWN"
        _echo(f"  [{mark}] {row['provider']:<16} {row['reason']}")

    _echo("\nLLM")
    from mirofish.llm.gemini_client import GeminiClient

    client = GeminiClient(config)
    mark = "OK  " if client.available else "DOWN"
    _echo(f"  [{mark}] {client.backend:<16} {client.describe()}")
    if not client.available:
        _echo(f"         {client.unavailable_reason()}")
        _echo("         -> all reasoning agents will use rule-based fallbacks")

    _echo("\nLOCAL HISTORY")
    local = LocalHistoryProvider(config)
    if local.available:
        report = local.coverage_report()
        _echo(f"  root    : {report['root']}")
        _echo(f"  files   : {report['files']}")
        _echo(f"  symbols : {report['symbols']}")
        for sym, span in report.get("sample_coverage", {}).items():
            _echo(f"    {sym:<12} {span}")
    else:
        _echo(f"  [DOWN] {local.unavailable_reason()}")

    _echo("\nCALIBRATION")
    from mirofish.backtest.calibration import load_calibrator

    calibrator = load_calibrator(config)
    if calibrator:
        _echo(f"  [OK  ] {calibrator.name} fitted on {calibrator.n_samples} samples")
        _echo(f"         {calibrator.metrics}")
    else:
        _echo("  [DOWN] no calibration model fitted")
        _echo("         -> confidence will be reported as UNCALIBRATED (correct behaviour)")


# ---------------------------------------------------------------------------
@app.command()
def backtest(
    start: str = typer.Option(None, "--start", help="YYYY-MM-DD"),
    end: str = typer.Option(None, "--end", help="YYYY-MM-DD"),
    horizon: int = typer.Option(21, "--horizon", help="Forecast horizon in sessions."),
    step: int = typer.Option(5, "--step", help="Sessions between forecasts."),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Walk-forward backtest over the local history; fits a calibration model."""
    from mirofish.backtest.walk_forward import WalkForwardBacktest, default_window
    from mirofish.core.config import get_config
    from mirofish.core.telemetry import setup_logging

    config = get_config()
    setup_logging(config, log_level)

    default_start, default_end = default_window()
    s = _parse_date(start) or default_start
    e = _parse_date(end) or default_end

    try:
        report = WalkForwardBacktest(config, horizon_days=horizon).run(s, e, step_days=step)
    except RuntimeError as exc:
        _echo(f"Backtest could not run: {exc}")
        raise typer.Exit(code=1) from exc

    if "error" in report:
        _echo(report["error"])
        raise typer.Exit(code=1)

    m = report["metrics"]
    _echo("")
    _echo("=" * 64)
    _echo(f"WALK-FORWARD BACKTEST  ·  {report['period']['start']} to {report['period']['end']}")
    _echo("=" * 64)
    _echo(f"Forecasts          : {report['n_forecasts']} (horizon {report['horizon_days']}d)")
    _echo(f"Directional accuracy: {m['accuracy']:.1%}")
    _echo(f"Mean confidence     : {m['mean_confidence']:.1%}")
    _echo(f"Overconfidence gap  : {m['overconfidence_gap']:+.3f}  (positive = overconfident)")
    _echo(f"Brier score         : {m['brier_score']:.4f}  (0.25 = uninformative)")
    _echo(f"Brier skill score   : {m['brier_skill_score']:+.4f}  (positive = real skill)")
    _echo(f"Calibration error   : {m['expected_calibration_error']:.4f}")

    b = report.get("baseline_comparison", {})
    if b.get("n_calls"):
        a, br = b["accuracy"], b["brier_p_up"]
        _echo("\nBaseline comparison (same dates, directional calls only)")
        _echo(f"  Calls scored         : {b['n_calls']} of {b['n_total']} "
              f"({b['coverage']:.0%}); up-move base rate {b['up_base_rate']:.1%}")
        _echo(f"  {'':<22} {'accuracy':>9} {'Brier(P up)':>12}")
        _echo(f"  {'MiroFish (rule path)':<22} {a['mirofish']:>9.1%} {br['mirofish']:>12.4f}")
        _echo(f"  {'12-month momentum':<22} {a['momentum_12m']:>9.1%} {br['momentum_12m']:>12.4f}")
        _echo(f"  {'Always up':<22} {a['always_up']:>9.1%} {br['always_up']:>12.4f}")
        d = b["accuracy_diff_vs_momentum"]
        _echo(f"  Accuracy diff vs momentum: {d['diff']:+.3f}  95% block-bootstrap CI "
              f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]  "
              f"(naive iid CI [{d['naive_ci_low']:+.3f}, {d['naive_ci_high']:+.3f}] is too narrow)")
        d = b["accuracy_diff_vs_always_up"]
        _echo(f"  Accuracy diff vs always-up: {d['diff']:+.3f}  95% block-bootstrap CI "
              f"[{d['ci_low']:+.3f}, {d['ci_high']:+.3f}]")
        _echo(f"  Overlap: ~{b['overlap']['effective_n_approx']} effective independent "
              f"samples (not {b['n_calls']}); intervals are approximate.")
        _echo(f"  VERDICT: {b['verdict']}")
        _echo(f"           {b['verdict_vs_always_up']}")
    elif b:
        _echo(f"\nBaseline comparison: {b.get('verdict', 'unavailable')}")

    _echo("\nAccuracy by regime")
    for regime, stats in sorted(report["accuracy_by_regime"].items()):
        _echo(f"  {regime:<18} n={stats['n']:<5} accuracy={stats['accuracy']:.1%}")

    _echo("\nReliability curve")
    _echo(f"  {'stated':>10} {'realised':>10} {'gap':>8} {'n':>6}")
    for b in m["reliability_curve"]:
        _echo(
            f"  {b['mean_predicted']:>10.2%} {b['realised_frequency']:>10.2%} "
            f"{b['gap']:>+8.3f} {b['n']:>6}"
        )

    cal = report["calibration"]
    _echo("")
    if cal.get("fitted") is False:
        _echo(f"Calibration NOT fitted: {cal['reason']}")
    else:
        _echo(f"Calibration model fitted: {cal['name']} on {cal['n_samples']} samples")
        _echo(f"  {cal['metrics']}")

    _echo("\nCaveats")
    for c in report["caveats"]:
        _echo(f"  - {c}")


# ---------------------------------------------------------------------------
@app.command()
def discover(
    as_of: str = typer.Option(None, "--as-of", help="Analysis date (YYYY-MM-DD). Default: today."),
    top: int = typer.Option(15, "--top", help="Number of candidates to show."),
    no_fundamentals: bool = typer.Option(
        False, "--no-fundamentals", help="Skip FMP fundamental enrichment (liquidity/hype only, offline)."
    ),
    no_institutional: bool = typer.Option(
        False, "--no-institutional", help="Skip FMP institutional-ownership enrichment."
    ),
    json_out: bool = typer.Option(False, "--json", help="Print candidates as JSON."),
    log_level: str = typer.Option("INFO", "--log-level"),
) -> None:
    """Scan the full local archive for small-cap discovery candidates.

    Screens every symbol in the local history archive (not just the ~64
    large-caps tracked by `mirofish run`) for improving fundamentals, rising
    liquidity, and institutional interest, while penalising stocks that have
    already run hard (hype). Fundamentals and institutional interest both
    require an FMP key; institutional ownership also requires FMP's v4
    ownership-percent endpoint, which is gated on plan tier - if it comes
    back empty for a stock, that is reported honestly as unavailable, never
    approximated.
    """
    from mirofish.core.config import get_config
    from mirofish.core.telemetry import setup_logging
    from mirofish.discovery import DiscoveryScreener
    from mirofish.discovery.screener import ScreenerConfig

    config = get_config()
    setup_logging(config, log_level)

    sc = ScreenerConfig(
        top_n=top,
        use_fmp_fundamentals=not no_fundamentals,
        use_fmp_institutional=not no_institutional,
    )
    screener = DiscoveryScreener(config, sc)
    target_date = _parse_date(as_of) or date.today()

    try:
        candidates = asyncio.run(screener.scan(target_date))
    except RuntimeError as exc:
        _echo(f"Discovery scan could not run: {exc}")
        raise typer.Exit(code=1) from exc

    if json_out:
        _echo(json.dumps([c.model_dump(mode="json") for c in candidates], indent=2, default=str))
        return

    _echo("")
    _echo("=" * 92)
    _echo(f"DISCOVERY SCAN  ·  as of {target_date}  ·  top {len(candidates)} candidates")
    _echo("=" * 92)
    _echo(
        f"{'#':>3}  {'SYMBOL':<14} {'SCORE':>7}  {'LIQUIDITY':>10}  {'FUNDAMENTAL':>12}  "
        f"{'HYPE':>7}  {'INSTITUTIONAL':>13}"
    )
    n_inst_available = 0
    for c in candidates:
        liq = f"{c.liquidity.score:+.2f}" if c.liquidity.available and c.liquidity.score is not None else "n/a"
        fund = (
            f"{c.fundamentals.score:+.2f}"
            if c.fundamentals.available and c.fundamentals.score is not None
            else "n/a"
        )
        hype = f"{c.hype.score:+.2f}" if c.hype.available and c.hype.score is not None else "n/a"
        if c.institutional_interest.available and c.institutional_interest.score is not None:
            inst = f"{c.institutional_interest.score:+.2f}"
            n_inst_available += 1
        else:
            inst = "UNAVAILABLE"
        _echo(
            f"{c.rank:>3}  {c.symbol:<14} {c.composite_score:>7.3f}  {liq:>10}  {fund:>12}  "
            f"{hype:>7}  {inst:>13}"
        )

    if candidates:
        _echo("\nEvidence for top candidate:")
        top1 = candidates[0]
        for ev in top1.evidence:
            _echo(f"  [{top1.symbol}] {ev.claim}: {ev.value}")
        for w in top1.warnings:
            _echo(f"  ! {w}")

    if candidates and n_inst_available == 0:
        _echo(
            "\nNote: institutional_interest came back unavailable for every candidate. "
            "This uses FMP's v4 institutional-ownership-percent endpoint, which is "
            "gated on FMP plan tier - if your key is on a free/starter plan, FMP "
            "likely returned nothing rather than real data. Check your FMP plan, "
            "or run 'mirofish discover --no-institutional' to skip the calls."
        )
    elif candidates:
        _echo(f"\nInstitutional ownership data available for {n_inst_available}/{len(candidates)} candidates.")


# ---------------------------------------------------------------------------
@app.command()
def calibrate(
    min_samples: int = typer.Option(60, "--min-samples"),
) -> None:
    """Resolve the live forecast log and refit the calibration model."""
    from mirofish.backtest.calibration import fit_best, save_calibrator
    from mirofish.core.config import get_config
    from mirofish.storage import DuckDBStore

    config = get_config()
    with DuckDBStore(config) as store:
        resolved = store.resolve_forecasts()
        confidences, correct = store.calibration_sample(min_samples)

    _echo(f"Newly resolved forecasts: {resolved}")
    _echo(f"Total scoreable samples : {len(confidences)}")

    if len(confidences) < min_samples:
        _echo(
            f"Not enough samples to calibrate (need >= {min_samples}). "
            f"The system will keep reporting confidence as uncalibrated."
        )
        raise typer.Exit(code=1)

    calibrator = fit_best(confidences, correct, min_samples)
    if calibrator is None:
        _echo("No calibration method improved on the raw confidences. Nothing saved.")
        raise typer.Exit(code=1)

    path = save_calibrator(calibrator, config)
    _echo(f"Saved {calibrator.name} -> {path}")
    _echo(f"  {calibrator.metrics}")


# ---------------------------------------------------------------------------
@app.command()
def load_history(
    path: str = typer.Argument(..., help="Directory or file containing the archive."),
    into_duckdb: bool = typer.Option(True, "--duckdb/--no-duckdb"),
) -> None:
    """Index the local 20-year archive and optionally load it into DuckDB."""
    from mirofish.core.config import get_config
    from mirofish.providers.local_history import LocalHistoryProvider
    from mirofish.storage import DuckDBStore

    config = get_config()
    config.settings.setdefault("providers", {}).setdefault("local_history", {})["path"] = path

    provider = LocalHistoryProvider(config)
    provider.root = Path(path)
    if not provider.available:
        _echo(f"Archive unusable: {provider.unavailable_reason()}")
        raise typer.Exit(code=1)

    report = provider.coverage_report()
    _echo(f"Files   : {report['files']}")
    _echo(f"Symbols : {report['symbols']}")
    for sym, span in report.get("sample_coverage", {}).items():
        _echo(f"  {sym:<12} {span}")

    if not into_duckdb:
        return

    loaded = 0
    with DuckDBStore(config) as store:
        for symbol in provider.symbols():
            series = provider.fetch_ohlcv(symbol)
            if series and series.bars:
                loaded += store.upsert_ohlcv(symbol, series.bars, source="local_history")
        _echo(f"\nLoaded {loaded} bars into DuckDB")
        _echo(json.dumps(store.stats(), indent=2))


def main() -> None:
    try:
        app()
    except KeyboardInterrupt:
        _echo("\nInterrupted.")
        sys.exit(130)


if __name__ == "__main__":
    main()
