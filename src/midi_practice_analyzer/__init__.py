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
from .audio import (
    TranscribeConfig,
    TranscribedNote,
    transcribe_audio_dsp,
    transcribe_wav_to_midi,
)
from .metrics import (
    AnalysisConfig,
    AnalysisReport,
    BarStats,
    BarTempoSummary,
    ProblemBarWeights,
    ScoreSummary,
    analyze_midi,
    summarize_bar_tempo,
)
from .musicxml import load_musicxml_score
from .parser import (
    NoteEvent,
    ParsedMidi,
    PedalEvent,
    TempoEvent,
    TimeSignatureEvent,
    parse_midi,
)
from .recommend import (
    ReferenceLibrary,
    ScoreRecommendation,
    discover_reference_scores,
    recommend_references,
)
from .record import RecordedEvent, write_recorded_events
from .report import render_html_report, write_html_report
from .store import BarDiff, PracticeStore, StoredBarStats, TakeComparison, TakeRecord

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "AlignedNote",
    "AnalysisConfig",
    "AnalysisReport",
    "BarDiff",
    "BarStats",
    "BarTempoSummary",
    "DTWConfig",
    "NoteEvent",
    "OnsetCluster",
    "ParsedMidi",
    "PedalEvent",
    "PracticeStore",
    "ProblemBarWeights",
    "RecordedEvent",
    "ReferenceLibrary",
    "ReferenceScore",
    "ScoreAlignment",
    "ScoreNote",
    "ScoreRecommendation",
    "ScoreSummary",
    "StoredBarStats",
    "TakeComparison",
    "TakeRecord",
    "TempoEvent",
    "TimeSignatureEvent",
    "TranscribeConfig",
    "TranscribedNote",
    "align_to_score",
    "analyze_midi",
    "cluster_onsets",
    "compute_iois",
    "compute_local_bpm",
    "load_musicxml_score",
    "load_reference_score",
    "parse_midi",
    "recommend_references",
    "render_html_report",
    "summarize_bar_tempo",
    "transcribe_audio_dsp",
    "transcribe_wav_to_midi",
    "write_html_report",
    "write_recorded_events",
]
