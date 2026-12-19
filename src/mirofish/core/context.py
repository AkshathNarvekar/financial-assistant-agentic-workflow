"""RunContext - the shared blackboard every agent reads from and writes to.

Agents never call each other directly. They declare dependencies in dag.yaml,
the orchestrator guarantees those dependencies have completed, and the agent
pulls typed outputs out of the context. This is what makes the system
inspectable: at any point you can serialise the context and see exactly what
each of the 18 agents saw and produced.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any, TypeVar

from mirofish.contracts.base import AgentOutput, Evidence, Telemetry
from mirofish.contracts.shock import EventShock
from mirofish.core.exceptions import DependencyMissing

T = TypeVar("T", bound=AgentOutput)


class RunContext:
    """Mutable, append-only record of a single pipeline run."""

    def __init__(
        self,
        as_of: date | None = None,
        offline: bool = False,
        run_id: str | None = None,
        config: Any = None,
        event: EventShock | None = None,
        llm_when_offline: bool = False,
    ):
        self.run_id = run_id or f"run_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{uuid.uuid4().hex[:6]}"
        # Point-in-time guard: a run cannot be dated after today. Imported here so the
        # providers package is not pulled in when this module is merely imported.
        from mirofish.providers import pit

        self.as_of = pit.assert_not_future(as_of) if as_of is not None else pit.today()
        self.offline = offline
        #: Demo hybrid: local/synthetic data (offline) but the language model is still used when a key exists.
        self.llm_when_offline = llm_when_offline
        self.config = config
        #: Optional what-if event the run is conditioned on (event simulation).
        self.event: EventShock | None = event
        #: Optional scope key (set by callers that scope a run, e.g. a stock or sector
        #: view). Recorded in the run manifest when present.
        self.scope_key: str | None = None
        self.started_at = datetime.now(timezone.utc)
        self.finished_at: datetime | None = None

        self._outputs: dict[str, AgentOutput] = {}
        self._telemetry: list[Telemetry] = []
        self._failed: dict[str, str] = {}
        self._skipped: dict[str, str] = {}
        self.notes: list[str] = []

        # LLM budget tracking, enforced by the orchestrator
        self.llm_cost_usd: float = 0.0
        self.llm_calls: int = 0
        self.budget_exhausted: bool = False

    # -- writes --------------------------------------------------------------
    def put(self, name: str, output: AgentOutput) -> None:
        self._outputs[name] = output

    def record_telemetry(self, t: Telemetry) -> None:
        self._telemetry.append(t)
        self.llm_cost_usd += t.estimated_cost_usd
        self.llm_calls += t.llm_calls

    def mark_failed(self, name: str, reason: str) -> None:
        self._failed[name] = reason

    def mark_skipped(self, name: str, reason: str) -> None:
        self._skipped[name] = reason

    def note(self, msg: str) -> None:
        self.notes.append(msg)

    # -- reads ---------------------------------------------------------------
    def has(self, name: str) -> bool:
        return name in self._outputs

    def get(self, name: str) -> AgentOutput | None:
        return self._outputs.get(name)

    def require(self, name: str, expected: type[T], requester: str = "?") -> T:
        """Fetch a dependency or fail loudly with a useful message."""
        out = self._outputs.get(name)
        if out is None:
            raise DependencyMissing(
                requester,
                f"required upstream output '{name}' is missing "
                f"(failed={name in self._failed}, skipped={name in self._skipped})",
            )
        if not isinstance(out, expected):
            raise DependencyMissing(
                requester,
                f"'{name}' is {type(out).__name__}, expected {expected.__name__}",
            )
        return out

    def optional(self, name: str, expected: type[T]) -> T | None:
        out = self._outputs.get(name)
        return out if isinstance(out, expected) else None

    # -- aggregate views -----------------------------------------------------
    @property
    def outputs(self) -> dict[str, AgentOutput]:
        return dict(self._outputs)

    @property
    def telemetry(self) -> list[Telemetry]:
        return list(self._telemetry)

    @property
    def failed(self) -> dict[str, str]:
        return dict(self._failed)

    @property
    def skipped(self) -> dict[str, str]:
        return dict(self._skipped)

    @property
    def succeeded(self) -> list[str]:
        return sorted(self._outputs.keys())

    @property
    def synthetic_agents(self) -> list[str]:
        """Agents whose output is genuinely fabricated data, not just LLM-less.

        `offline` used to be treated as synonymous with "everything in this
        report is synthetic" - but offline only means Vertex/OpenAI weren't
        called. Deterministic agents backed by the local price archive are
        real data regardless of offline. This is the actual, per-agent truth
        the report banners should be built from instead of the blanket flag.
        """
        from mirofish.contracts.base import DataQuality

        return sorted(
            name for name, out in self._outputs.items()
            if getattr(out, "quality", None) == DataQuality.SYNTHETIC
        )

    def collect_evidence(self) -> list[Evidence]:
        """Flatten every piece of evidence produced anywhere in the run."""
        items: list[Evidence] = []
        for out in self._outputs.values():
            items.extend(out.evidence)
        return items

    def duration_seconds(self) -> float:
        end = self.finished_at or datetime.now(timezone.utc)
        return (end - self.started_at).total_seconds()

    # -- serialisation -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "as_of": self.as_of.isoformat(),
            "offline": self.offline,
            "llm_when_offline": self.llm_when_offline,
            "event": self.event.model_dump(mode="json") if self.event else None,
            "started_at": self.started_at.isoformat(),
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
            "duration_seconds": round(self.duration_seconds(), 2),
            "agents_succeeded": self.succeeded,
            "agents_failed": self.failed,
            "agents_skipped": self.skipped,
            "llm_calls": self.llm_calls,
            "llm_cost_usd": round(self.llm_cost_usd, 4),
            "budget_exhausted": self.budget_exhausted,
            "notes": self.notes,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary(),
            "telemetry": [t.model_dump(mode="json") for t in self._telemetry],
            "outputs": {
                name: out.model_dump(mode="json") for name, out in self._outputs.items()
            },
        }

    def __repr__(self) -> str:
        return (
            f"<RunContext {self.run_id} as_of={self.as_of} "
            f"ok={len(self._outputs)} failed={len(self._failed)}>"
        )
