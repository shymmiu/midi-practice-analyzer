"""Shared core data models and small formatting/parsing helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import mido

_BAR_RANGE_RE = re.compile(r"^\d+(?:-\d+)?$")


def fmt_opt(value: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    """Format an optional float or return ``'n/a'``."""
    return "n/a" if value is None else f"{format(value, fmt)}{suffix}"


def parse_bar_range(raw: str) -> tuple[int, int]:
    """Parse a 1-based inclusive bar range like ``'4'`` or ``'1-8'``."""
    text = raw.strip()
    if not _BAR_RANGE_RE.match(text):
        raise ValueError(f"Invalid bar range '{raw}' (expected e.g. '1-8' or '4')")
    parts = text.split("-")
    start_m = int(parts[0])
    end_m = int(parts[1]) if len(parts) == 2 else start_m
    if start_m < 1 or end_m < start_m:
        raise ValueError(f"Invalid bar range '{raw}' (expected 1 <= start <= end)")
    return start_m, end_m


@dataclass(frozen=True, slots=True)
class TempoEvent:
    """A MIDI set_tempo meta event."""

    tick: int
    time_s: float
    tempo_us_per_beat: int

    @property
    def bpm(self) -> float:
        return mido.tempo2bpm(self.tempo_us_per_beat)


@dataclass(frozen=True, slots=True)
class TimeSignatureEvent:
    """A MIDI time_signature meta event."""

    tick: int
    time_s: float
    numerator: int
    denominator: int


@dataclass(frozen=True, slots=True)
class ScoreNote:
    """A reference score note mapped to ``(measure, beat)`` and optional hand."""

    index: int
    pitch: int
    onset_s: float
    duration_s: float
    measure: int
    beat: float
    track: int
    channel: int
    hand: str | None = None  # "RH", "LH", or None


@dataclass(frozen=True, slots=True)
class ReferenceScore:
    """Loaded reference score ready for DTW alignment."""

    path: str | None
    duration_s: float
    notes: list[ScoreNote]
    measure_bounds_s: list[tuple[int, float, float]]  # (measure, start_s, end_s)
    time_signatures: list[TimeSignatureEvent]
    has_track_hands: bool
    baseline_bpm: float
    measure_quarter_beats: dict[int, float] = field(default_factory=dict)
