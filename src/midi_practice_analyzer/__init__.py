"""midi-practice-analyzer: CLI-first MIDI piano practice analysis."""

from .align import (
    AlignedNote,
    DTWConfig,
    OnsetCluster,
    ReferenceScore,
    ScoreAlignment,
    ScoreNote,
    align_to_score,
    cluster_onsets,
    compute_iois,
    compute_local_bpm,
    load_reference_score,
)
from .metrics import (
    AnalysisConfig,
    AnalysisReport,
    BarStats,
    ProblemBarWeights,
    ScoreSummary,
    analyze_midi,
)
from .parser import (
    NoteEvent,
    ParsedMidi,
    PedalEvent,
    TempoEvent,
    TimeSignatureEvent,
    parse_midi,
)
from .record import RecordedEvent, write_recorded_events
from .report import render_html_report, write_html_report
from .store import BarDiff, PracticeStore, StoredBarStats, TakeComparison, TakeRecord

__version__ = "0.3.0"

__all__ = [
    "__version__",
    "AlignedNote",
    "AnalysisConfig",
    "AnalysisReport",
    "BarDiff",
    "BarStats",
    "DTWConfig",
    "NoteEvent",
    "OnsetCluster",
    "ParsedMidi",
    "PedalEvent",
    "PracticeStore",
    "ProblemBarWeights",
    "RecordedEvent",
    "ReferenceScore",
    "ScoreAlignment",
    "ScoreNote",
    "ScoreSummary",
    "StoredBarStats",
    "TakeComparison",
    "TakeRecord",
    "TempoEvent",
    "TimeSignatureEvent",
    "align_to_score",
    "analyze_midi",
    "cluster_onsets",
    "compute_iois",
    "compute_local_bpm",
    "load_reference_score",
    "parse_midi",
    "render_html_report",
    "write_html_report",
    "write_recorded_events",
]
