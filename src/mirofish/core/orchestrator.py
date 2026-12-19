"""The orchestrator: executes the 18-agent DAG wave by wave.

Responsibilities, and deliberately nothing else:
  * resolve the plan from dag.yaml
  * run each wave concurrently, bounded by max_concurrency
  * skip agents whose dependencies did not materialise (barrier semantics)
  * enforce the LLM cost ceiling
  * persist the run artifact

Business logic lives in agents. Ordering lives in YAML. This file is the only
place that knows how to turn one into the other.
"""

from __future__ import annotations

import asyncio
import json
import logging
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from mirofish.core.config import Config, get_config
from mirofish.core.context import RunContext
from mirofish.core.dag import ExecutionPlan, build_plan
from mirofish.core.exceptions import AgentError
from mirofish.core.manifest import write_manifest
from mirofish.contracts.shock import EventShock
from mirofish.core.registry import build_agent, load_all_agents
from mirofish.core.telemetry import summarise

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(self, config: Config | None = None, plan: ExecutionPlan | None = None):
        self.config = config or get_config()
        load_all_agents()
        self.plan = plan or build_plan(self.config.dag_spec())
        self.max_concurrency = int(self.config.get("run.max_concurrency", 8))
        self.fail_fast = bool(self.config.get("run.fail_fast", False))
        self.cost_ceiling = float(self.config.get("llm.max_run_cost_usd", 2.0))

    # -- public API ----------------------------------------------------------
    async def run(
        self,
        as_of: date | None = None,
        offline: bool | None = None,
        only: list[str] | None = None,
        event: EventShock | dict | None = None,
        llm_when_offline: bool = False,
    ) -> RunContext:
        offline = self.config.offline if offline is None else offline
        if as_of is not None:
            from mirofish.providers import pit

            pit.assert_not_future(as_of)   # fail at the entry, before any agent is built
        if isinstance(event, dict):
            event = EventShock.model_validate(event)
        ctx = RunContext(as_of=as_of, offline=offline, config=self.config, event=event, llm_when_offline=llm_when_offline)

        selected = self._select(only)
        log.info(
            "run %s | as_of=%s | offline=%s | event=%s | %d agents | %d waves",
            ctx.run_id, ctx.as_of, offline,
            ctx.event.title if ctx.event else None, len(selected), len(self.plan.waves),
        )

        sem = asyncio.Semaphore(self.max_concurrency)

        for i, wave in enumerate(self.plan.waves, 1):
            runnable = [n for n in wave if n in selected]
            if not runnable:
                continue

            ready, blocked = self._partition_ready(runnable, ctx)
            for name, reason in blocked.items():
                ctx.mark_skipped(name, reason)
                log.warning("wave %d | SKIP %s: %s", i, name, reason)

            if not ready:
                continue

            log.info("wave %d | running %s", i, ", ".join(ready))
            results = await asyncio.gather(
                *(self._run_one(name, ctx, sem) for name in ready),
                return_exceptions=True,
            )

            for name, result in zip(ready, results, strict=True):
                if isinstance(result, Exception):
                    log.error("wave %d | %s raised: %s", i, name, result)
                    ctx.mark_failed(name, str(result))
                    if self.fail_fast or isinstance(result, AgentError) and self._is_fatal(name):
                        ctx.finished_at = datetime.now(timezone.utc)
                        self._persist(ctx)
                        raise result

            self._check_budget(ctx)

        ctx.finished_at = datetime.now(timezone.utc)
        self._log_summary(ctx)
        if self.config.get("run.persist_run_artifact", True):
            self._persist(ctx)
        return ctx

    def run_sync(self, **kwargs: Any) -> RunContext:
        return asyncio.run(self.run(**kwargs))

    # -- internals -----------------------------------------------------------
    def _select(self, only: list[str] | None) -> set[str]:
        """`only` selects agents plus everything they transitively depend on."""
        if not only:
            return set(self.plan.nodes)

        unknown = [n for n in only if n not in self.plan.nodes]
        if unknown:
            raise AgentError("orchestrator", f"unknown agent(s): {unknown}")

        selected: set[str] = set()
        frontier = list(only)
        while frontier:
            cur = frontier.pop()
            if cur in selected:
                continue
            selected.add(cur)
            frontier.extend(self.plan.nodes[cur].depends_on)
        return selected

    def _partition_ready(
        self, names: list[str], ctx: RunContext
    ) -> tuple[list[str], dict[str, str]]:
        ready: list[str] = []
        blocked: dict[str, str] = {}
        for name in names:
            node = self.plan.nodes[name]
            missing = [d for d in node.depends_on if not ctx.has(d)]
            if not missing:
                ready.append(name)
            elif node.barrier:
                blocked[name] = f"barrier unmet, missing: {', '.join(missing)}"
            else:
                # Non-barrier agents may proceed degraded on partial input.
                ctx.note(f"{name} proceeding without: {', '.join(missing)}")
                ready.append(name)
        return ready, blocked

    async def _run_one(self, name: str, ctx: RunContext, sem: asyncio.Semaphore) -> None:
        async with sem:
            agent = build_agent(name, config=self.config)
            output = await agent.execute(ctx)
            if output is not None:
                ctx.put(name, output)

    def _is_fatal(self, name: str) -> bool:
        return self.config.agent_config(name).get("fail_policy") == "fail_run"

    def _check_budget(self, ctx: RunContext) -> None:
        if not ctx.budget_exhausted and ctx.llm_cost_usd >= self.cost_ceiling:
            ctx.budget_exhausted = True
            msg = (
                f"LLM cost ceiling reached (${ctx.llm_cost_usd:.4f} >= "
                f"${self.cost_ceiling:.2f}); remaining reasoning agents will use "
                f"rule-based fallbacks"
            )
            log.warning(msg)
            ctx.note(msg)

    def _log_summary(self, ctx: RunContext) -> None:
        stats = summarise(ctx.telemetry)
        log.info(
            "run %s complete in %.1fs | ok=%d degraded=%d failed=%d skipped=%d | "
            "llm_calls=%d cost=$%.4f",
            ctx.run_id, ctx.duration_seconds(), stats["ok"], stats["degraded"],
            stats["failed"], len(ctx.skipped), stats["llm_calls"],
            stats["estimated_cost_usd"],
        )

    def _persist(self, ctx: RunContext) -> Path | None:
        try:
            out_dir = self.config.path("run.artifact_dir", "./data/runs")
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{ctx.run_id}.json"
            payload = ctx.to_dict()
            payload["telemetry_summary"] = summarise(ctx.telemetry)
            payload["execution_plan"] = self.plan.waves
            try:
                _, entry = write_manifest(ctx, path, self.config)
                payload["summary"]["manifest"] = entry   # file name and top hash
            except Exception as exc:  # noqa: BLE001 - a manifest problem must not lose the run
                log.error("could not write run manifest: %s", exc)
            path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
            log.info("run artifact -> %s", path)
            return path
        except Exception as exc:  # noqa: BLE001 - persistence must not fail the run
            log.error("could not persist run artifact: %s", exc)
            return None


def simulate_event(
    event: EventShock | dict,
    as_of: date | None = None,
    offline: bool | None = None,
    only: list[str] | None = None,
    config: Config | None = None,
) -> RunContext:
    """Stable synchronous entry point for UIs: run the pipeline conditioned on an event.

    ``event`` is an :class:`EventShock` or a dict with the same fields
    (title, description, event_type, event_date, symbols, sectors, severity).
    ``as_of`` defaults to today; pass an earlier date for a point-in-time replay.
    The returned :class:`RunContext` holds every agent output (``ctx.get(name)``,
    ``ctx.require(name, Model)``) plus ``ctx.event``. Safe to call from a thread
    that already runs an event loop (e.g. Streamlit): the run then happens on a
    worker thread.
    """
    if isinstance(event, dict):
        event = EventShock.model_validate(event)
    orchestrator = Orchestrator(config)
    kwargs: dict[str, Any] = {"as_of": as_of, "offline": offline, "only": only, "event": event}

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(orchestrator.run(**kwargs))

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(orchestrator.run(**kwargs))).result()
