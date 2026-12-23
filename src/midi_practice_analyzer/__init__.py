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
from .report import render_html_report, write_html_report

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AlignedNote",
    "AnalysisConfig",
    "AnalysisReport",
    "BarStats",
    "DTWConfig",
    "NoteEvent",
    "OnsetCluster",
    "ParsedMidi",
    "PedalEvent",
    "ProblemBarWeights",
    "ReferenceScore",
    "ScoreAlignment",
    "ScoreNote",
    "ScoreSummary",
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
]
