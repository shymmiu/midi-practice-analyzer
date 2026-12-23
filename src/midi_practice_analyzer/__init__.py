"""midi-practice-analyzer: CLI-first MIDI piano practice analysis."""

from .align import OnsetCluster, cluster_onsets, compute_iois, compute_local_bpm
from .metrics import AnalysisConfig, AnalysisReport, analyze_midi
from .parser import (
    NoteEvent,
    ParsedMidi,
    PedalEvent,
    TempoEvent,
    TimeSignatureEvent,
    parse_midi,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AnalysisConfig",
    "AnalysisReport",
    "NoteEvent",
    "OnsetCluster",
    "ParsedMidi",
    "PedalEvent",
    "TempoEvent",
    "TimeSignatureEvent",
    "analyze_midi",
    "cluster_onsets",
    "compute_iois",
    "compute_local_bpm",
    "parse_midi",
]
