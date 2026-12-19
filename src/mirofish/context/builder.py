"""Build a ContextBundle: resolve each slice through its fallback chain.

Chain per slice (config/context.yaml): http -> builtin -> fixture, in the configured
order. For each slice the builder walks the chain and takes the first real envelope
that passes the point-in-time checks:

  * Real data (status CONNECTED, from http or builtin) is accepted only if it has an
    as_of, is not dated after the run date, is not older than the slice's
    ``max_age_days`` and is not synthetic. Otherwise it is rejected with a warning
    and the chain moves on (``stale_policy: warn`` keeps a merely stale one, with a
    warning).
  * SAMPLE data never pre-empts a later real adapter; the first SAMPLE seen is used
    only when no real data was found.
  * If nothing usable remains the slice is ``None`` in the bundle (chip NOT_CONNECTED).
    It is never filled with a default.

Why earlier adapters were passed over is recorded as warnings on the envelope that
was finally used, and in ``BuildReport.notes`` (also for slices left ``None``).
Adapter failures never raise.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from mirofish.context._common import rewrite
from mirofish.context.adapters import (
    BuiltinBreadth,
    BuiltinCycle,
    BuiltinForensics,
    BuiltinMacro,
    BuiltinPriceBand,
    FixtureAdapter,
    HttpAdapter,
)
from mirofish.context.config import ContextConfig, SliceConfig, load_context_config
from mirofish.context.ports import ContextPort
from mirofish.contracts.base import DataQuality
from mirofish.contracts.context_in import (
    ConnectionStatus,
    ContextBundle,
    ContextSlice,
    Envelope,
    SourceKind,
)
from mirofish.contracts.scope import Scope

log = logging.getLogger(__name__)


@dataclass
class BuildReport:
    bundle: ContextBundle
    chosen: dict[str, str | None] = field(default_factory=dict)    # slice -> adapter used (None = not connected)
    notes: dict[str, list[str]] = field(default_factory=dict)      # slice -> why other adapters were passed over


def _make_adapter(
    kind: str, slice_: ContextSlice, cfg: ContextConfig, sc: SliceConfig,
    overrides: dict[str, dict[str, ContextPort]], http_client: httpx.Client | None,
) -> ContextPort | None:
    custom = overrides.get(slice_.value, {}).get(kind)
    if custom is not None:
        return custom
    b = cfg.builtin
    if kind == "http":
        enabled = sc.http.enabled if sc.http.enabled is not None else cfg.http.enabled
        if not enabled:
            return None
        return HttpAdapter(
            slice_, sc.http.base_url or cfg.http.base_url,
            sc.http.timeout_s or cfg.http.timeout_s, client=http_client,
        )
    if kind == "builtin":
        if slice_ is ContextSlice.CYCLE:
            return BuiltinCycle(b.cycle_data_dir, b.coverage_file)
        if slice_ is ContextSlice.BREADTH:
            return BuiltinBreadth(panel_dir=b.panel_cache_dir, archive_dir=b.archive_dir,
                                  coverage_file=b.coverage_file, min_stocks=b.breadth_min_stocks)
        if slice_ is ContextSlice.MACRO:
            return BuiltinMacro()
        if slice_ is ContextSlice.PRICE_BAND:
            return BuiltinPriceBand()
        return BuiltinForensics()
    return FixtureAdapter(slice_, cfg.fixtures_path())


def _stamp(env: Envelope, sc: SliceConfig) -> tuple[Envelope, list[str]]:
    """Normalise status and quality so CONNECTED is only ever real data, and apply max age."""
    notes: list[str] = []
    changes: dict[str, Any] = {}
    max_age = sc.max_age_days if env.max_age_days is None else min(env.max_age_days, sc.max_age_days)
    if max_age != env.max_age_days:
        changes["max_age_days"] = max_age
    if env.status is ConnectionStatus.CONNECTED and (
        (env.source is not None and env.source.kind is SourceKind.FIXTURE) or env.quality is DataQuality.SYNTHETIC
    ):
        changes["status"] = ConnectionStatus.SAMPLE.value
        changes["quality"] = DataQuality.SYNTHETIC.value
        notes.append("claimed CONNECTED but is sample or synthetic data; shown as SAMPLE")
    elif env.status is ConnectionStatus.SAMPLE and env.quality is not DataQuality.SYNTHETIC:
        changes["quality"] = DataQuality.SYNTHETIC.value
    return (rewrite(env, **changes) if changes else env), notes


def _resolve(
    slice_: ContextSlice, scope: Scope, as_of: date, cfg: ContextConfig,
    overrides: dict[str, dict[str, ContextPort]], http_client: httpx.Client | None,
) -> tuple[Envelope | None, str | None, list[str]]:
    sc = cfg.slice_config(slice_)
    notes: list[str] = []
    sample: tuple[Envelope, str, list[str]] | None = None

    for kind in sc.chain:
        try:
            adapter = _make_adapter(kind, slice_, cfg, sc, overrides, http_client)
            if adapter is None:          # e.g. http switched off in the config
                continue
            env = adapter.get(scope, as_of)
            if not isinstance(env, Envelope) or env.slice is not slice_:
                notes.append(f"{kind}: returned something other than a {slice_.value} envelope")
                continue
            if env.status is ConnectionStatus.NOT_CONNECTED:
                notes.extend(f"{kind}: {w}" for w in (env.warnings or [env.summary]))
                continue
            env, stamp_notes = _stamp(env, sc)
            notes.extend(f"{kind}: {n}" for n in stamp_notes)
            problems = env.check_point_in_time(as_of)
            stale = [p for p in problems if "days old" in p]
            hard = [p for p in problems if p not in stale]
            if env.status is ConnectionStatus.SAMPLE:
                hard = [p for p in hard if "synthetic data" not in p]
            if hard or (stale and not (sc.stale_policy == "warn" or env.status is ConnectionStatus.SAMPLE)):
                notes.extend(f"{kind}: rejected, {p}" for p in hard + stale)
                continue
            keep_notes = [f"{kind}: kept with a warning, {p}" for p in stale]
            if env.status is ConnectionStatus.SAMPLE:
                if sample is None:
                    sample = (env, kind, keep_notes)
                continue
            return _finish(env, notes + keep_notes), kind, notes + keep_notes
        except Exception as exc:  # noqa: BLE001 - one broken adapter must not break the bundle
            log.warning("context adapter %s for %s failed: %s", kind, slice_.value, exc)
            notes.append(f"{kind}: failed ({type(exc).__name__}: {exc})")

    if sample is not None:
        env, kind, keep_notes = sample
        return _finish(env, notes + keep_notes), kind, notes + keep_notes
    return None, None, notes


def _finish(env: Envelope, notes: list[str]) -> Envelope:
    merged = list(notes) + [w for w in env.warnings if w not in notes]
    return rewrite(env, warnings=merged) if merged != env.warnings else env


def build_context(
    scope: Scope, as_of: date, config_path: Path | str | None = None, *,
    config: ContextConfig | None = None,
    adapters: dict[str, dict[str, ContextPort]] | None = None,
    http_client: httpx.Client | None = None,
) -> BuildReport:
    """Like :func:`build_context_bundle` but also says which adapter served each slice.

    ``adapters`` ({slice: {kind: adapter}}) and ``http_client`` replace the configured
    adapters; they exist for tests and demos.
    """
    cfg = config or load_context_config(config_path)
    overrides = adapters or {}
    fields: dict[str, Envelope | None] = {}
    report = BuildReport(bundle=None)  # type: ignore[arg-type]
    for s in ContextSlice:
        try:
            env, used, notes = _resolve(s, scope, as_of, cfg, overrides, http_client)
        except Exception as exc:  # noqa: BLE001 - last line of defence
            env, used, notes = None, None, [f"builder: failed ({type(exc).__name__}: {exc})"]
        fields[s.value] = env
        report.chosen[s.value] = used
        report.notes[s.value] = notes
    report.bundle = ContextBundle(scope=scope, as_of=as_of, **fields)
    return report


def build_context_bundle(scope: Scope, as_of: date, config_path: Path | str | None = None, **kwargs: Any) -> ContextBundle:
    """Context for ``scope`` at run date ``as_of``, one envelope per slice or ``None``.

    Follows config/context.yaml (``config_path`` overrides the file). Never raises on an
    adapter failure; a bad configuration file does raise ValueError. A slice that could
    not be served is ``None`` (chip NOT_CONNECTED), never a default value.
    """
    return build_context(scope, as_of, config_path, **kwargs).bundle
