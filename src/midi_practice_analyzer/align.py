"""Tier 1 (score-free) onset clustering, IOI extraction, and local BPM tracking.

Tier 2 (score-aligned DTW against a reference score) will be added here in Phase 2.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .parser import NoteEvent


@dataclass(frozen=True, slots=True)
class OnsetCluster:
    """A group of near-simultaneous note onsets (single note or chord)."""

    index: int
    onset_s: float
    end_onset_s: float
    spread_ms: float
    notes: tuple[NoteEvent, ...]
    mean_velocity: float
    is_wide_roll: bool

    @property
    def is_chord(self) -> bool:
        return len(self.notes) >= 2

    @property
    def pitches(self) -> tuple[int, ...]:
        return tuple(sorted(n.pitch for n in self.notes))


def cluster_onsets(
    notes: list[NoteEvent],
    *,
    tolerance_ms: float = 40.0,
    max_span_ms: float = 180.0,
    wide_roll_ms: float = 100.0,
) -> list[OnsetCluster]:
    """Group near-simultaneous notes into onset clusters.

    Uses consecutive-gap chaining (``next_onset - prev_onset <= tolerance_ms``)
    bounded by ``max_span_ms`` so sloppy chords (e.g. 4 notes spanning 85 ms)
    stay grouped together without swallowing fast running passages.
    """
    if not notes:
        return []

    ordered = sorted(notes, key=lambda n: (n.onset_s, n.pitch))
    tolerance_s = tolerance_ms / 1000.0
    max_span_s = max_span_ms / 1000.0

    groups: list[list[NoteEvent]] = [[ordered[0]]]
    for note in ordered[1:]:
        current = groups[-1]
        gap_s = note.onset_s - current[-1].onset_s
        span_s = note.onset_s - current[0].onset_s
        if gap_s <= tolerance_s and span_s <= max_span_s:
            current.append(note)
        else:
            groups.append([note])

    clusters: list[OnsetCluster] = []
    for idx, grp in enumerate(groups):
        onset_s = grp[0].onset_s
        end_onset_s = grp[-1].onset_s
        spread_ms = (end_onset_s - onset_s) * 1000.0
        mean_vel = float(np.mean([n.velocity for n in grp]))
        clusters.append(
            OnsetCluster(
                index=idx,
                onset_s=onset_s,
                end_onset_s=end_onset_s,
                spread_ms=spread_ms,
                notes=tuple(grp),
                mean_velocity=mean_vel,
                is_wide_roll=len(grp) >= 2 and spread_ms > wide_roll_ms,
            )
        )
    return clusters


def compute_iois(clusters: list[OnsetCluster]) -> list[float]:
    """Return consecutive inter-onset intervals in seconds between clusters."""
    if len(clusters) < 2:
        return []
    return [
        max(0.0, clusters[i + 1].onset_s - clusters[i].onset_s)
        for i in range(len(clusters) - 1)
    ]


def compute_local_bpm(
    clusters: list[OnsetCluster],
    *,
    window_size: int = 8,
    subdivision: float = 1.0,
) -> list[tuple[float, float]]:
    """Compute a sliding-window local BPM curve from onset clusters.

    Parameters
    ----------
    clusters:
        Onset clusters sorted in ascending time.
    window_size:
        Number of consecutive IOIs per window. Clamped automatically when the
        piece is shorter than ``window_size``.
    subdivision:
        Expected number of onset clusters per beat (``1.0`` = quarter notes,
        ``2.0`` = eighths, ``4.0`` = sixteenths).

    Returns
    -------
    list[tuple[float, float]]
        ``(window_center_time_s, bpm)`` points.
    """
    iois = compute_iois(clusters)
    if not iois or subdivision <= 0:
        return []

    win = max(1, min(window_size, len(iois)))
    arr = np.asarray(iois, dtype=float)
    points: list[tuple[float, float]] = []

    for start in range(len(iois) - win + 1):
        seg = arr[start : start + win]
        positive = seg[seg > 1e-6]
        if positive.size == 0:
            continue
        median_ioi = float(np.median(positive))
        bpm = 60.0 / (median_ioi * subdivision)
        t_center = 0.5 * (clusters[start].onset_s + clusters[start + win].onset_s)
        points.append((t_center, bpm))

    return points
