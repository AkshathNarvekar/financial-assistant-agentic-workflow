"""Renders a run into a self-contained HTML report.

Design rule: anything that weakens the analysis is shown at the top, not buried.
Synthetic data, failed agents, and uncalibrated confidence each get a banner
before the reader reaches a single recommendation.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

TEMPLATE_DIR = Path(__file__).resolve().parent / "templates"


def render_html(ctx: Any, config: Any = None) -> str:
    from jinja2 import Environment, FileSystemLoader, select_autoescape

    from mirofish import __version__
    from mirofish.contracts.consensus import SwarmConsensusOutput
    from mirofish.contracts.decision import DecisionOutput, ExplanationOutput
    from mirofish.contracts.regime import MarketRegimeOutput
    from mirofish.contracts.risk import RiskAssessmentOutput
    from mirofish.contracts.scenario import ScenarioOutput
    from mirofish.core.config import get_config
    from mirofish.core.telemetry import summarise

    cfg = config or get_config()

    decision = ctx.optional("decision_intelligence", DecisionOutput)
    explanation = ctx.optional("explanation", ExplanationOutput)
    consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
    scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
    regime = ctx.optional("market_regime", MarketRegimeOutput)
    risk = ctx.optional("risk_assessment", RiskAssessmentOutput)

    stats = summarise(ctx.telemetry)

    stance_class = "neutral"
    if decision is not None:
        score = decision.market_stance.score
        stance_class = "bull" if score > 0 else ("bear" if score < 0 else "neutral")

    env = Environment(
        loader=FileSystemLoader(str(TEMPLATE_DIR)),
        autoescape=select_autoescape(["html"]),
    )
    template = env.get_template("report.html")

    return template.render(
        as_of=ctx.as_of.isoformat(),
        run_id=ctx.run_id,
        offline=ctx.offline,
        synthetic_agents=ctx.synthetic_agents,
        market_data_synthetic="market_data" in ctx.synthetic_agents,
        version=__version__,
        generated_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        duration=round(ctx.duration_seconds(), 1),
        agents_ok=stats["ok"] + stats["degraded"],
        agents_total=stats["agents_run"] + len(ctx.skipped),
        llm_calls=stats["llm_calls"],
        cost=f"{stats['estimated_cost_usd']:.4f}",
        failed=sorted(ctx.failed),
        calibrated=bool(consensus and consensus.is_calibrated),
        decision=_decision_view(decision),
        stance_class=stance_class,
        explanation=explanation,
        regime=regime.regime.value if regime else None,
        regime_confidence=(
            f"{regime.confidence:.0%} confidence" if regime else ""
        ),
        risk_level=risk.risk_level if risk else None,
        scenarios=scenario.scenarios if scenario else [],
        base_case=scenario.base_case if scenario else "",
        expected_move=(
            f"{scenario.expected_value_move_pct:+.2f}%"
            if scenario and scenario.expected_value_move_pct is not None else "n/a"
        ),
        dispersion=(
            f"{scenario.scenario_dispersion:.2f}pp"
            if scenario and scenario.scenario_dispersion is not None else "n/a"
        ),
        votes=consensus.votes if consensus else [],
        numeric_score=f"{consensus.numeric_score:+.3f}" if consensus else "n/a",
        entropy=(
            f"{consensus.disagreement.entropy:.2f}"
            if consensus and consensus.disagreement else "n/a"
        ),
        contested=bool(
            consensus and consensus.disagreement and consensus.disagreement.is_contested
        ),
        evidence=(
            explanation.full_evidence_chain if explanation else ctx.collect_evidence()
        )[:60],
        telemetry=sorted(ctx.telemetry, key=lambda t: t.agent_id),
        disclaimer=_full_disclaimer(cfg.disclaimer),
    )


def _full_disclaimer(config_disclaimer: str) -> str:
    from mirofish.contracts.decision import DECISION_DISCLAIMER

    base = " ".join((config_disclaimer or "").split())
    return f"{base} {DECISION_DISCLAIMER}".strip()


def _decision_view(decision: Any) -> Any:
    """Pydantic models render fine in Jinja; this exists to keep None safe."""
    return decision


def write_report(ctx: Any, config: Any = None, path: Path | None = None) -> Path:
    from mirofish.core.config import get_config

    cfg = config or get_config()
    html = render_html(ctx, cfg)

    if path is None:
        out_dir = cfg.path("run.artifact_dir", "./data/runs")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{ctx.run_id}.html"

    path.write_text(html, encoding="utf-8")
    log.info("HTML report -> %s", path)
    return path


def render_markdown(ctx: Any, config: Any = None) -> str:
    """Render the run as a standalone Markdown summary.

    Same underlying facts as the HTML report and the terminal summary, but in
    a format that's easy to skim in a folder listing, diff between runs, or
    paste into a doc/slide for the panel without opening a browser.
    """
    from mirofish import __version__
    from mirofish.contracts.consensus import SwarmConsensusOutput
    from mirofish.contracts.decision import DecisionOutput, ExplanationOutput
    from mirofish.contracts.regime import MarketRegimeOutput
    from mirofish.contracts.risk import RiskAssessmentOutput
    from mirofish.contracts.scenario import ScenarioOutput
    from mirofish.core.config import get_config

    cfg = config or get_config()

    decision = ctx.optional("decision_intelligence", DecisionOutput)
    explanation = ctx.optional("explanation", ExplanationOutput)
    consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
    scenario = ctx.optional("mirofish_scenario", ScenarioOutput)
    regime = ctx.optional("market_regime", MarketRegimeOutput)
    risk = ctx.optional("risk_assessment", RiskAssessmentOutput)
    synthetic = ctx.synthetic_agents

    lines: list[str] = []
    lines.append(f"# MiroFish — {ctx.as_of}")
    lines.append("")
    lines.append(
        f"Run `{ctx.run_id}` · generated "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} · "
        f"MiroFish v{__version__}"
    )
    lines.append("")

    if "market_data" in synthetic:
        lines.append(
            "> **SYNTHETIC MARKET DATA.** Prices in this run were generated, "
            "not observed. This report demonstrates the pipeline end to end "
            "and says nothing about the real market."
        )
        lines.append("")
    elif synthetic:
        lines.append(
            f"> **Rule-based fallback used for:** {', '.join(synthetic)}. "
            f"Market data itself is real; only these agents' reasoning is a "
            f"deterministic stand-in rather than an LLM judgement."
        )
        lines.append("")

    lines.append(
        "> **Descriptive research output, not advice.** Nothing here is a "
        "recommendation to buy, sell or hold. The directional reads have not "
        "been shown to beat a plain 12-month momentum baseline; see "
        "`mirofish backtest`."
    )
    lines.append("")

    if consensus and not consensus.is_calibrated:
        lines.append(
            "> **Confidence is uncalibrated.** Figures below are the swarm's "
            "self-assessment, not a fitted probability. Run `mirofish backtest` "
            "to calibrate."
        )
        lines.append("")

    lines.append("## Market read (descriptive)")
    lines.append("")
    if decision:
        lines.append(f"- **Market stance:** {decision.market_stance.value} ({decision.conviction:.0%} conviction)")
        lines.append(
            f"- **Confidence used:** {decision.confidence_used:.0%} "
            f"({decision.confidence_source}"
            f"{', uncalibrated' if consensus and not consensus.is_calibrated else ''})"
        )
        if regime:
            lines.append(f"- **Regime:** {regime.regime.value} ({regime.confidence:.0%} confidence)")
        if risk:
            lines.append(f"- **Risk level:** {risk.risk_level}")
        lines.append("")
        if decision.acted:
            if decision.risk_overlay_note:
                lines.append(f"_{decision.risk_overlay_note}_")
            stronger = [v for v in decision.sector_views if v.lean.value == "STRONGER"]
            weaker = [v for v in decision.sector_views if v.lean.value == "WEAKER"]
            if stronger:
                lines.append("")
                lines.append("**Stronger than the market:** " + ", ".join(
                    f"{v.sector} ({v.conviction:.0%})" for v in stronger
                ))
            if weaker:
                lines.append("")
                lines.append("**Weaker than the market:** " + ", ".join(
                    f"{v.sector} ({v.conviction:.0%})" for v in weaker
                ))
            if decision.watch_items:
                lines.append("")
                lines.append("**What to monitor:**")
                for w in decision.watch_items:
                    lines.append(f"- {w}")
        else:
            lines.append(f"**No directional view stated.** {decision.stand_aside_reason}")
            for w in decision.watch_items:
                lines.append(f"- Monitor: {w}")
    else:
        lines.append("No decision was produced this run.")
    lines.append("")

    if scenario and scenario.scenarios:
        lines.append("## Scenarios")
        lines.append("")
        lines.append("| Scenario | Probability | Direction | Expected move |")
        lines.append("|---|---|---|---|")
        for s in scenario.scenarios:
            base = " (base case)" if s.name == scenario.base_case else ""
            lines.append(
                f"| {s.name}{base} | {s.probability:.0%} | {s.market_direction} "
                f"| {s.expected_move_pct:+.1f}% |"
            )
        lines.append("")
        if scenario.expected_value_move_pct is not None:
            lines.append(f"Probability-weighted expected move: **{scenario.expected_value_move_pct:+.2f}%**")
            lines.append("")

    if consensus and consensus.votes:
        lines.append("## Swarm votes")
        lines.append("")
        lines.append("| Participant | View | Conviction | Weight | Contribution |")
        lines.append("|---|---|---|---|---|")
        for v in consensus.votes:
            lines.append(
                f"| {v.author} | {v.direction} | {v.conviction:.0%} | "
                f"{v.weight} | {v.contribution:+.3f} |"
            )
        lines.append("")

    if explanation:
        lines.append("## Explanation")
        lines.append("")
        lines.append(f"**{explanation.headline}**")
        lines.append("")
        lines.append(explanation.executive_summary)
        lines.append("")
        for s in explanation.sections:
            lines.append(f"### {s.heading}")
            lines.append("")
            for row in s.body.split("\n"):
                if row.strip():
                    lines.append(f"- {row.lstrip('- ').strip()}")
            lines.append("")
        if explanation.caveats:
            lines.append("### Caveats")
            lines.append("")
            for c in explanation.caveats:
                lines.append(f"- {c}")
            lines.append("")

    stats_line = (
        f"{len(ctx.succeeded)} agents ok · {ctx.duration_seconds():.1f}s · "
        f"{ctx.llm_calls} LLM calls · ${ctx.llm_cost_usd:.4f}"
    )
    if ctx.failed:
        stats_line += f" · failed: {', '.join(sorted(ctx.failed))}"
    lines.append("---")
    lines.append("")
    lines.append(stats_line)
    lines.append("")

    lines.extend(_render_all_agents_appendix(ctx))

    lines.append("---")
    lines.append("")
    lines.append(f"*{_full_disclaimer(cfg.disclaimer)}*")

    return "\n".join(lines)


# -- full per-agent appendix, for presentations / audit trail -----------------
_SKIP_FIELDS = {"agent_name", "agent_id", "produced_at", "quality", "warnings", "evidence"}


def _render_all_agents_appendix(ctx: Any) -> list[str]:
    """Every one of the 18 agents, full output, grouped by layer.

    This is the presentation-ready appendix: for each agent, what it actually
    produced (every field, not just what feeds the headline decision), its
    data quality tag, every warning it raised, and every piece of evidence it
    cited. Agents that failed or were skipped are listed too, with the reason,
    so the report is an honest record of the whole run, not just the parts
    that worked.
    """
    from mirofish.core.registry import catalog

    lines: list[str] = []
    lines.append("## Full Agent-by-Agent Output")
    lines.append("")
    lines.append(
        "Every agent in the 18-agent swarm, in execution order. This section "
        "exists so the run can be audited or presented without re-running it."
    )
    lines.append("")

    rows = catalog()
    by_layer: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_layer.setdefault(row["layer"], []).append(row)

    for layer in sorted(by_layer):
        lines.append(f"### Layer {layer}")
        lines.append("")
        for row in sorted(by_layer[layer], key=lambda r: r["id"]):
            name = row["name"]
            lines.append(f"#### {row['id']}. {name}  ")
            lines.append(f"*{row['kind']} · {row['output']} · {row['description']}*")
            lines.append("")

            if name in ctx.failed:
                lines.append(f"**FAILED:** {ctx.failed[name]}")
                lines.append("")
                continue
            if name in ctx.skipped:
                lines.append(f"**SKIPPED:** {ctx.skipped[name]}")
                lines.append("")
                continue

            out = ctx.get(name)
            if out is None:
                lines.append("_No output recorded for this agent in this run._")
                lines.append("")
                continue

            lines.append(f"- **Data quality:** {out.quality.value if hasattr(out.quality, 'value') else out.quality}")

            dumped = out.model_dump(mode="json")
            for field, value in dumped.items():
                if field in _SKIP_FIELDS:
                    continue
                lines.extend(_render_field(field, value, indent=0))

            if out.warnings:
                lines.append("- **Warnings:**")
                for w in out.warnings:
                    lines.append(f"  - {w}")

            if out.evidence:
                lines.append("- **Evidence:**")
                for ev in out.evidence:
                    prov = ev.provenance.value if hasattr(ev.provenance, "value") else ev.provenance
                    lines.append(f"  - [{ev.source_agent}] {ev.claim}: {ev.value} _(source: {prov})_")

            lines.append("")

    return lines


_OHLCV_KEYS = {"symbol", "d", "open", "high", "low", "close", "volume"}
_MAX_SCALAR_LIST = 5    # show at most this many scalar samples, then stop
_MAX_DICT_LIST = 3      # show at most this many dict-list samples, then stop


def _summarise_bars(bars: list[dict[str, Any]]) -> str:
    """One-line summary for a list of OHLCVBar dicts instead of dumping every
    row - a 3-year daily series is ~750 bars, which was blowing reports up to
    multiple megabytes and making them unreadable.
    """
    closes = [b["close"] for b in bars if b.get("close") is not None]
    vols = [b["volume"] for b in bars if b.get("volume") is not None]
    d0, d1 = bars[0].get("d"), bars[-1].get("d")
    parts = [f"{len(bars)} bars, {d0} -> {d1}"]
    if closes:
        parts.append(
            f"close {closes[0]:.2f} -> {closes[-1]:.2f} "
            f"(range {min(closes):.2f}-{max(closes):.2f})"
        )
    if vols:
        parts.append(f"avg volume {sum(vols) / len(vols):,.0f}")
    return ", ".join(parts)


def _render_field(field: str, value: Any, indent: int) -> list[str]:
    """Render one output field as nested markdown bullets, for arbitrary
    (possibly nested) Pydantic-dumped JSON - dicts, lists, scalars alike.

    Long lists are summarised rather than dumped in full: raw OHLCV bar
    series collapse to one stats line, and any other long list (of dicts or
    scalars) is truncated with a "... N more ..." marker. Full detail is
    still available by re-running the pipeline; this appendix is for
    audit/presentation, not a data export.
    """
    pad = "  " * indent
    label = field.replace("_", " ")

    if value is None or value == "":
        return [f"{pad}- **{label}:** _n/a_"]

    if isinstance(value, dict):
        lines = [f"{pad}- **{label}:**"]
        for k, v in value.items():
            lines.extend(_render_field(k, v, indent + 1))
        return lines

    if isinstance(value, list):
        if not value:
            return [f"{pad}- **{label}:** _none_"]

        if all(isinstance(v, (str, int, float, bool)) or v is None for v in value):
            if len(value) > _MAX_SCALAR_LIST:
                shown = ", ".join(str(v) for v in value[:_MAX_SCALAR_LIST])
                return [f"{pad}- **{label}:** {shown} (+{len(value) - _MAX_SCALAR_LIST} more, {len(value)} total)"]
            return [f"{pad}- **{label}:** {', '.join(str(v) for v in value)}"]

        if (
            all(isinstance(v, dict) for v in value)
            and value
            and set(value[0].keys()) == _OHLCV_KEYS
        ):
            return [f"{pad}- **{label}:** {_summarise_bars(value)}"]

        lines = [f"{pad}- **{label}:**"]
        total = len(value)
        for i, v in enumerate(value, start=1):
            if total > _MAX_DICT_LIST and i > _MAX_DICT_LIST:
                lines.append(f"{pad}  - (+{total - _MAX_DICT_LIST} more, {total} total)")
                break
            if isinstance(v, dict):
                lines.append(f"{pad}  - item {i}:")
                for k2, v2 in v.items():
                    lines.extend(_render_field(k2, v2, indent + 2))
            else:
                lines.append(f"{pad}  - {v}")
        return lines

    return [f"{pad}- **{label}:** {value}"]


def write_markdown_report(ctx: Any, config: Any = None, path: Path | None = None) -> Path:
    from mirofish.core.config import get_config

    cfg = config or get_config()
    md = render_markdown(ctx, cfg)

    if path is None:
        out_dir = cfg.path("run.reports_dir", "./reports")
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{ctx.run_id}.md"

    path.write_text(md, encoding="utf-8")
    log.info("Markdown report -> %s", path)
    return path


def render_text_summary(ctx: Any) -> str:
    """Compact terminal summary printed at the end of `mirofish run`."""
    from mirofish.contracts.consensus import SwarmConsensusOutput
    from mirofish.contracts.decision import DecisionOutput, ExplanationOutput
    from mirofish.contracts.regime import MarketRegimeOutput
    from mirofish.contracts.risk import RiskAssessmentOutput

    decision = ctx.optional("decision_intelligence", DecisionOutput)
    explanation = ctx.optional("explanation", ExplanationOutput)
    consensus = ctx.optional("swarm_consensus", SwarmConsensusOutput)
    regime = ctx.optional("market_regime", MarketRegimeOutput)
    risk = ctx.optional("risk_assessment", RiskAssessmentOutput)

    lines = [
        "",
        "=" * 72,
        f"MiroFish  ·  {ctx.as_of}  ·  {ctx.run_id}",
        "=" * 72,
    ]
    synthetic = ctx.synthetic_agents
    if synthetic:
        # "market_data" going synthetic is the real red flag - it means every
        # downstream agent's numbers are fabricated too. Reasoning agents
        # (economist, market_regime, ...) going synthetic just means they used
        # their rule-based fallback instead of an LLM, which is a smaller,
        # honestly-labelled degradation, not a fake market view.
        if "market_data" in synthetic:
            lines.append("!! SYNTHETIC MARKET DATA - NOT A REAL MARKET VIEW !!")
        else:
            lines.append(
                f"!! {len(synthetic)} agent(s) used synthetic/rule-based fallback: "
                f"{', '.join(synthetic)} !!"
            )
    elif ctx.offline:
        lines.append("(offline mode: LLM calls skipped, real local market data used)")

    if regime:
        lines.append(f"Regime      : {regime.regime.value} ({regime.confidence:.0%})")
    if risk:
        lines.append(f"Risk        : {risk.risk_level}")
    if consensus:
        kind = "calibrated" if consensus.is_calibrated else "RAW/uncalibrated"
        lines.append(
            f"Consensus   : {consensus.direction.value} @ "
            f"{consensus.actionable_confidence:.0%} [{kind}]"
        )
        if consensus.disagreement and consensus.disagreement.is_contested:
            lines.append("              ^ swarm is CONTESTED")

    if decision:
        if decision.acted:
            lines.append(
                f"Market read : {decision.market_stance.value} @ {decision.conviction:.0%} "
                f"(descriptive, not a recommendation)"
            )
            stronger = [v.sector for v in decision.sector_views if v.lean.value == "STRONGER"]
            weaker = [v.sector for v in decision.sector_views if v.lean.value == "WEAKER"]
            if stronger:
                lines.append(f"  Stronger than market: {', '.join(stronger)}")
            if weaker:
                lines.append(f"  Weaker than market  : {', '.join(weaker)}")
            for w in decision.watch_items[:3]:
                lines.append(f"  Monitor: {w}")
        else:
            lines.append("Market read : NO DIRECTIONAL VIEW STATED")
            lines.append(f"              {decision.stand_aside_reason}")
    lines.append("Not investment advice; reads not shown to beat 12-month momentum.")

    if explanation and explanation.headline:
        lines.append("")
        lines.append(explanation.headline)

    if ctx.failed:
        lines.append("")
        lines.append(f"Failed agents : {', '.join(sorted(ctx.failed))}")
    if ctx.skipped:
        lines.append(f"Skipped agents: {', '.join(sorted(ctx.skipped))}")

    lines.append("")
    lines.append(
        f"{len(ctx.succeeded)} agents ok · {ctx.duration_seconds():.1f}s · "
        f"{ctx.llm_calls} LLM calls · ${ctx.llm_cost_usd:.4f}"
    )
    lines.append("=" * 72)
    return "\n".join(lines)
