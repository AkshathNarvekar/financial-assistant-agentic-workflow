"""Pydantic data contracts - the typed interfaces between all 18 agents."""

from mirofish.contracts.base import (
    AgentOutput,
    DataQuality,
    Direction,
    Evidence,
    LabelledEnum,
    Opinion,
    Stance,
    StrictModel,
    Telemetry,
    utcnow,
)
from mirofish.contracts.consensus import (
    ConsensusJudgement,
    DisagreementReport,
    SwarmConsensusOutput,
    WeightedVote,
)
from mirofish.contracts.decision import (
    DecisionGuidance,
    DecisionOutput,
    ExplanationDraft,
    ExplanationOutput,
    ExplanationSection,
    SectorAllocation,
)
from mirofish.contracts.base import Lean
from mirofish.contracts.decision import SectorView, find_forbidden_language
from mirofish.contracts.events import CorporateEvent, CorporateEventsOutput, EventType
from mirofish.contracts.market_cycle import (
    MarketCycleOutput,
    SectorCycleSummary,
    SymbolCycleRow,
)
from mirofish.contracts.shock import (
    AnalogueStat,
    EventAnalogueOutput,
    EventShock,
    ShockType,
)
from mirofish.contracts.features import FeatureEngineeringOutput, FeatureVector
from mirofish.contracts.macro import MacroDataOutput, MacroPoint, MacroSeries
from mirofish.contracts.market import (
    BreadthOutput,
    IndicatorSet,
    MarketDataOutput,
    OHLCVBar,
    SectorRotationOutput,
    SectorStrength,
    SymbolSeries,
    TechnicalAnalysisOutput,
)
from mirofish.contracts.news import (
    NewsArticle,
    NewsSentimentOutput,
    ScoredArticle,
    SentimentBatchResponse,
)
from mirofish.contracts.regime import MarketRegimeOutput, Regime, RegimeAssessment
from mirofish.contracts.risk import (
    DrawdownStats,
    LiquidityStats,
    RiskAssessmentOutput,
    VaRResult,
)
from mirofish.contracts.scenario import (
    ExpertOpinionOutput,
    Scenario,
    ScenarioOutput,
    ScenarioSet,
)

from mirofish.contracts.scope import Scope, ScopeKind
from mirofish.contracts.context_in import (
    ConnectionStatus,
    ContextBundle,
    ContextSlice,
    Envelope,
    Source,
    SourceKind,
)
from mirofish.contracts.scenario_view import (
    AnalogueLine,
    BandPoint,
    Bar,
    Basis,
    LevelPoint,
    ScenarioView,
    Subject,
    SubjectKind,
)

__all__ = [
    "AgentOutput", "DataQuality", "Direction", "Evidence", "Opinion", "Stance",
    "StrictModel", "LabelledEnum", "Telemetry", "utcnow",
    "OHLCVBar", "SymbolSeries", "MarketDataOutput", "IndicatorSet",
    "TechnicalAnalysisOutput", "BreadthOutput", "SectorStrength", "SectorRotationOutput",
    "EventType", "CorporateEvent", "CorporateEventsOutput",
    "MacroPoint", "MacroSeries", "MacroDataOutput",
    "NewsArticle", "ScoredArticle", "SentimentBatchResponse", "NewsSentimentOutput",
    "FeatureVector", "FeatureEngineeringOutput",
    "Regime", "RegimeAssessment", "MarketRegimeOutput",
    "VaRResult", "DrawdownStats", "LiquidityStats", "RiskAssessmentOutput",
    "Scenario", "ScenarioSet", "ScenarioOutput", "ExpertOpinionOutput",
    "WeightedVote", "DisagreementReport", "ConsensusJudgement", "SwarmConsensusOutput",
    "SectorAllocation", "DecisionGuidance", "DecisionOutput",
    "ExplanationSection", "ExplanationDraft", "ExplanationOutput",
    "Lean", "SectorView", "find_forbidden_language",
    "MarketCycleOutput", "SymbolCycleRow", "SectorCycleSummary",
    "EventShock", "ShockType", "AnalogueStat", "EventAnalogueOutput",
    "Scope", "ScopeKind",
    "ContextSlice", "SourceKind", "ConnectionStatus", "Source", "Envelope", "ContextBundle",
    "Basis", "SubjectKind", "Subject", "Bar", "LevelPoint", "BandPoint", "AnalogueLine",
    "ScenarioView",
]
