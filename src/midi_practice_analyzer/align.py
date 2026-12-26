"""Tier 1 (score-free) onset clustering/IOI tracking and Tier 2 (score-aligned) DTW."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
import re

import mido
import numpy as np

from .parser import (
    DEFAULT_TEMPO_US_PER_BEAT,
    NoteEvent,
    ParsedMidi,
    TimeSignatureEvent,
    parse_midi,
)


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


# ---------------------------------------------------------------------------
# Tier 2 — Reference score loading & constrained DTW alignment
# ---------------------------------------------------------------------------

_RH_TRACK_RE = re.compile(r"\b(rh|r\.h\.|right|treble|soprano|melody)\b", re.IGNORECASE)
_LH_TRACK_RE = re.compile(r"\b(lh|l\.h\.|left|bass|accomp|accompaniment)\b", re.IGNORECASE)
_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitch_name(pitch: int) -> str:
    """Format a MIDI pitch number as e.g. ``C4`` or ``F#4``."""
    return f"{_NOTE_NAMES[pitch % 12]}{(pitch // 12) - 1}"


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


_BAR_RANGE_RE = re.compile(r"^\d+(?:-\d+)?$")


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
class DTWConfig:
    """Parameters controlling Tier 2 constrained DTW alignment."""

    frame_s: float = 0.025
    band_ratio: float = 0.25
    min_band_frames: int = 16
    onset_weight: float = 2.0
    sustain_weight: float = 0.8
    match_window_s: float = 0.25
    wrong_note_window_s: float = 0.22
    chord_rescue_window_s: float = 1.25
    single_rescue_window_s: float = 0.55
    chord_group_tol_s: float = 0.06
    perf_chord_group_tol_s: float = 0.12

    def __post_init__(self) -> None:
        if self.frame_s <= 0:
            raise ValueError("DTWConfig.frame_s must be > 0")
        if not (0.0 < self.band_ratio <= 1.0):
            raise ValueError("DTWConfig.band_ratio must be in (0, 1]")
        if self.min_band_frames < 1:
            raise ValueError("DTWConfig.min_band_frames must be >= 1")
        if self.match_window_s <= 0:
            raise ValueError("DTWConfig.match_window_s must be > 0")
        if self.wrong_note_window_s <= 0:
            raise ValueError("DTWConfig.wrong_note_window_s must be > 0")


@dataclass(frozen=True, slots=True)
class AlignedNote:
    """Classification of a performed or missed reference note against the score."""

    status: str  # "matched", "wrong", "extra", "missed"
    measure: int
    beat: float
    hand: str | None
    score_pitch: int | None
    perf_pitch: int | None
    score_onset_s: float | None
    perf_onset_s: float | None
    perf_velocity: int | None
    timing_offset_ms: float | None  # local bar-internal offset (+ late, - early)
    global_drift_ms: float | None = None  # cumulative drift vs global linear pace


@dataclass(frozen=True, slots=True)
class ScoreAlignment:
    """Result of aligning a performed take to a reference score via DTW."""

    reference_path: str | None
    has_track_hands: bool
    measure_count: int
    matched_count: int
    wrong_count: int
    extra_count: int
    missed_count: int
    accuracy_pct: float
    tempo_ratio: float  # performed duration / reference duration (e.g. 0.87 = 15% faster)
    mean_abs_timing_ms: float  # mean |local bar-internal timing offset|
    aligned_notes: list[AlignedNote]
    measure_bounds_s: list[tuple[int, float, float]]
    warp_path: list[tuple[float, float]] = field(default_factory=list)  # (ref_s, perf_s)
    frame_s: float = 0.025
    is_excerpt: bool = False
    total_score_measures: int = 0
    aligned_measure_range: tuple[int, int] = (0, 0)
    mean_abs_global_drift_ms: float = 0.0


def _infer_track_hands(
    parsed: ParsedMidi,
    track_names: dict[int, str],
) -> tuple[dict[int, str], bool]:
    """Infer RH/LH assignment per track when a score separates hands across tracks."""
    pitches_by_track: dict[int, list[int]] = defaultdict(list)
    for note in parsed.notes:
        pitches_by_track[note.track].append(note.pitch)

    note_tracks = sorted(pitches_by_track.keys())
    if len(note_tracks) < 2:
        return {}, False

    assigned: dict[int, str] = {}
    for trk in note_tracks:
        name = track_names.get(trk, "")
        if _RH_TRACK_RE.search(name):
            assigned[trk] = "RH"
        elif _LH_TRACK_RE.search(name):
            assigned[trk] = "LH"

    if len(assigned) == len(note_tracks) and set(assigned.values()) == {"RH", "LH"}:
        return assigned, True

    if len(note_tracks) == 2:
        t0, t1 = note_tracks
        m0 = float(np.mean(pitches_by_track[t0]))
        m1 = float(np.mean(pitches_by_track[t1]))
        if m0 >= m1:
            return {t0: "RH", t1: "LH"}, True
        return {t0: "LH", t1: "RH"}, True

    return assigned, (len(assigned) >= 2 and set(assigned.values()) == {"RH", "LH"})


def _build_measure_timeline(
    mid: mido.MidiFile,
    duration_s: float,
) -> tuple[
    list[tuple[int, float, float]],
    list[tuple[float, int, float, int, int]],
    dict[int, float],
]:
    """Compute measure boundaries in seconds, time-sig segments, and quarter-beats per bar.

    Returns
    -------
    measure_bounds_s:
        List of ``(measure_num, start_s, end_s)`` (1-indexed).
    segments:
        List of ``(start_s, start_measure, beat_duration_s, numerator, denominator)``
        for exact mapping of any ``onset_s`` to ``(measure, beat)``.
    measure_quarter_beats:
        Mapping ``measure_num -> exact quarter-note beats`` (independent of any
        tempo changes encoded inside the reference MIDI).
    """
    tpb = mid.ticks_per_beat or 480

    # Collect tempo and time-signature events in tick order.
    meta_events: list[tuple[int, int, mido.BaseMessage]] = []
    max_tick = 0
    seq = 0
    for track in mid.tracks:
        abs_tick = 0
        for msg in track:
            abs_tick += msg.time
            if msg.is_meta and msg.type in ("set_tempo", "time_signature"):
                meta_events.append((abs_tick, seq, msg))
                seq += 1
        if abs_tick > max_tick:
            max_tick = abs_tick

    meta_events.sort(key=lambda item: (item[0], 0 if item[2].type == "set_tempo" else 1, item[1]))

    tempo_us = DEFAULT_TEMPO_US_PER_BEAT
    num, den = 4, 4
    cur_tick = 0
    cur_s = 0.0
    cur_measure = 1
    beats_in_measure = 0.0
    measure_ticks = 0.0

    measure_bounds: list[tuple[int, float, float]] = []
    measure_quarter_beats: dict[int, float] = {}
    measure_start_s = 0.0
    segments: list[tuple[float, int, float, int, int]] = [(0.0, 1, 0.5 * (4.0 / den), num, den)]

    def _advance_ticks(delta_ticks: int) -> None:
        nonlocal cur_tick, cur_s, cur_measure, beats_in_measure, measure_start_s, measure_ticks
        if delta_ticks <= 0:
            return
        beat_unit_ticks = tpb * (4.0 / den)
        remaining = float(delta_ticks)
        while remaining > 1e-9:
            to_bar_end = (num - beats_in_measure) * beat_unit_ticks
            if remaining + 1e-6 >= to_bar_end:
                dt = mido.tick2second(to_bar_end, tpb, tempo_us)
                cur_s += dt
                cur_tick += int(round(to_bar_end))
                measure_ticks += to_bar_end
                measure_bounds.append((cur_measure, measure_start_s, cur_s))
                measure_quarter_beats[cur_measure] = measure_ticks / tpb
                cur_measure += 1
                measure_start_s = cur_s
                beats_in_measure = 0.0
                measure_ticks = 0.0
                remaining -= to_bar_end
            else:
                dt = mido.tick2second(remaining, tpb, tempo_us)
                cur_s += dt
                cur_tick += int(round(remaining))
                measure_ticks += remaining
                beats_in_measure += remaining / beat_unit_ticks
                remaining = 0.0

    for abs_tick, _seq, msg in meta_events:
        _advance_ticks(abs_tick - cur_tick)
        cur_tick = abs_tick
        if msg.type == "set_tempo":
            tempo_us = msg.tempo
        elif msg.type == "time_signature":
            if beats_in_measure > 1e-6:
                measure_bounds.append((cur_measure, measure_start_s, cur_s))
                measure_quarter_beats[cur_measure] = measure_ticks / tpb
                cur_measure += 1
                measure_start_s = cur_s
                beats_in_measure = 0.0
                measure_ticks = 0.0
            num, den = msg.numerator, msg.denominator
        beat_dur_s = mido.tick2second(tpb * (4.0 / den), tpb, tempo_us)
        segments.append((cur_s, cur_measure, beat_dur_s, num, den))

    _advance_ticks(max_tick - cur_tick)
    if cur_s < duration_s:
        _advance_ticks(int(round(mido.second2tick(duration_s - cur_s, tpb, tempo_us))))

    if beats_in_measure > 1e-6 or not measure_bounds:
        end_s = max(duration_s, cur_s)
        if end_s > measure_start_s or not measure_bounds:
            measure_bounds.append((cur_measure, measure_start_s, end_s))
            measure_quarter_beats[cur_measure] = (
                measure_ticks / tpb if measure_ticks > 0 else num * (4.0 / den)
            )

    return measure_bounds, segments, measure_quarter_beats


def _time_to_measure_beat(
    onset_s: float,
    measure_bounds: list[tuple[int, float, float]],
    segments: list[tuple[float, int, float, int, int]],
) -> tuple[int, float]:
    """Map an absolute score time in seconds to 1-indexed ``(measure, beat)``."""
    if not measure_bounds:
        return 1, 1.0

    # Locate active measure (with small epsilon for exact bar-line notes).
    eps = 1e-4
    measure = measure_bounds[-1][0]
    m_start = measure_bounds[-1][1]
    for m_num, s0, s1 in measure_bounds:
        if onset_s < s1 - eps:
            measure = m_num
            m_start = s0
            break

    # Find active beat duration from segments.
    beat_dur_s = 0.5
    num = 4
    for seg_s, _seg_m, seg_bd, seg_num, _seg_den in segments:
        if seg_s <= onset_s + eps:
            beat_dur_s = seg_bd
            num = seg_num
        else:
            break

    beat_offset = max(0.0, onset_s - m_start) / max(beat_dur_s, 1e-6)
    beat = min(float(num) + 0.999, 1.0 + beat_offset)
    return measure, round(beat, 3)


def load_reference_score(path: str | Path) -> ReferenceScore:
    """Load a reference score from ``.mid`` / ``.midi`` or MusicXML (``.xml``, ``.musicxml``, ``.mxl``)."""
    score_path = Path(path)
    suffix = score_path.suffix.lower()
    if suffix in (".xml", ".mxl", ".musicxml"):
        from .musicxml import load_musicxml_score

        return load_musicxml_score(score_path)

    mid = mido.MidiFile(str(score_path))
    parsed = parse_midi(score_path)
    track_names: dict[int, str] = {}
    for idx, track in enumerate(mid.tracks):
        for msg in track:
            if msg.is_meta and msg.type == "track_name":
                track_names[idx] = msg.name
                break

    hand_map, has_track_hands = _infer_track_hands(parsed, track_names)
    measure_bounds, segments, measure_quarter_beats = _build_measure_timeline(mid, parsed.duration_s)

    score_notes: list[ScoreNote] = []
    for i, n in enumerate(parsed.notes):
        measure, beat = _time_to_measure_beat(n.onset_s, measure_bounds, segments)
        score_notes.append(
            ScoreNote(
                index=i,
                pitch=n.pitch,
                onset_s=n.onset_s,
                duration_s=n.duration_s,
                measure=measure,
                beat=beat,
                track=n.track,
                channel=n.channel,
                hand=hand_map.get(n.track) if has_track_hands else None,
            )
        )

    bpms = [te.bpm for te in parsed.tempo_events if te.bpm > 0]
    baseline_bpm = float(np.median(bpms)) if bpms else 120.0

    return ReferenceScore(
        path=str(score_path),
        duration_s=parsed.duration_s,
        notes=score_notes,
        measure_bounds_s=measure_bounds,
        time_signatures=parsed.time_signatures,
        has_track_hands=has_track_hands,
        baseline_bpm=baseline_bpm,
        measure_quarter_beats=measure_quarter_beats,
    )


def slice_reference_score(
    score: ReferenceScore,
    start_measure: int,
    end_measure: int,
) -> ReferenceScore:
    """Slice a ``ReferenceScore`` to inclusive measures ``[start_measure, end_measure]``.

    Preserves original measure numbers while rebasing timestamps to start at 0.0 s.
    """
    if start_measure > end_measure:
        raise ValueError(f"start_measure ({start_measure}) must be <= end_measure ({end_measure})")

    kept_bounds = [
        (m, s0, s1)
        for m, s0, s1 in score.measure_bounds_s
        if start_measure <= m <= end_measure
    ]
    if not kept_bounds:
        raise ValueError(
            f"No measures in range {start_measure}-{end_measure} "
            f"(score has {len(score.measure_bounds_s)} measures)"
        )

    offset_s = kept_bounds[0][1]
    rebased_bounds = [(m, max(0.0, s0 - offset_s), max(0.0, s1 - offset_s)) for m, s0, s1 in kept_bounds]
    duration_s = rebased_bounds[-1][2]
    end_s = offset_s + duration_s

    # Filter and rebase time signatures to [offset_s, end_s], carrying forward active meter at 0.0.
    active_ts: TimeSignatureEvent | None = None
    rebased_ts: list[TimeSignatureEvent] = []
    for ts in sorted(score.time_signatures, key=lambda t: t.time_s):
        if ts.time_s <= offset_s + 1e-6:
            active_ts = ts
        elif ts.time_s < end_s - 1e-6:
            rebased_ts.append(
                TimeSignatureEvent(
                    tick=0,
                    time_s=max(0.0, ts.time_s - offset_s),
                    numerator=ts.numerator,
                    denominator=ts.denominator,
                )
            )
    if active_ts is not None:
        rebased_ts.insert(
            0,
            TimeSignatureEvent(
                tick=0,
                time_s=0.0,
                numerator=active_ts.numerator,
                denominator=active_ts.denominator,
            ),
        )
    elif not rebased_ts:
        rebased_ts.append(TimeSignatureEvent(tick=0, time_s=0.0, numerator=4, denominator=4))

    kept_notes: list[ScoreNote] = []
    for n in score.notes:
        if start_measure <= n.measure <= end_measure:
            kept_notes.append(
                ScoreNote(
                    index=len(kept_notes),
                    pitch=n.pitch,
                    onset_s=max(0.0, n.onset_s - offset_s),
                    duration_s=n.duration_s,
                    measure=n.measure,
                    beat=n.beat,
                    track=n.track,
                    channel=n.channel,
                    hand=n.hand,
                )
            )

    return ReferenceScore(
        path=score.path,
        duration_s=duration_s,
        notes=kept_notes,
        measure_bounds_s=rebased_bounds,
        time_signatures=rebased_ts,
        has_track_hands=score.has_track_hands,
        baseline_bpm=score.baseline_bpm,
        measure_quarter_beats={
            m: score.measure_quarter_beats[m]
            for m, _, _ in rebased_bounds
            if m in score.measure_quarter_beats
        },
    )


def _extract_chroma_frames(
    notes: list[tuple[int, float, float]],
    duration_s: float,
    cfg: DTWConfig,
) -> np.ndarray:
    """Build frame-level L2-normalised 12-bin pitch-chroma vectors with onset emphasis."""
    n_frames = max(1, int(np.ceil(max(duration_s, cfg.frame_s) / cfg.frame_s)) + 1)
    feats = np.zeros((n_frames, 12), dtype=np.float32)

    for pitch, onset_s, dur_s in notes:
        pc = pitch % 12
        i0 = max(0, min(n_frames - 1, int(round(onset_s / cfg.frame_s))))
        i1 = max(i0 + 1, min(n_frames, int(np.ceil((onset_s + max(dur_s, cfg.frame_s)) / cfg.frame_s))))
        feats[i0:i1, pc] += cfg.sustain_weight
        # Emphasise note attack across 2 frames to anchor timing tightly.
        feats[i0, pc] += cfg.onset_weight
        if i0 + 1 < n_frames:
            feats[i0 + 1, pc] += cfg.onset_weight * 0.5

    norms = np.linalg.norm(feats, axis=1, keepdims=True)
    nonzero = norms[:, 0] > 1e-8
    feats[nonzero] /= norms[nonzero]
    return feats


def _downsample_chroma(feats: np.ndarray, factor: int) -> np.ndarray:
    n = feats.shape[0]
    n_out = max(1, (n + factor - 1) // factor)
    out = np.zeros((n_out, feats.shape[1]), dtype=np.float32)
    for k in range(n_out):
        blk = feats[k * factor : min(n, (k + 1) * factor)]
        out[k] = np.mean(blk, axis=0)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    nz = norms[:, 0] > 1e-8
    out[nz] /= norms[nz]
    return out


def _dtw_sakoe_chiba_corridor(
    ref_feats: np.ndarray,
    perf_feats: np.ndarray,
    j_starts: np.ndarray,
    j_ends: np.ndarray,
) -> list[tuple[int, int]]:
    """Run banded Sakoe-Chiba DTW over an explicit per-row column corridor."""
    n_ref = ref_feats.shape[0]
    n_perf = perf_feats.shape[0]
    ref_active = np.linalg.norm(ref_feats, axis=1) > 1e-8
    perf_active = np.linalg.norm(perf_feats, axis=1) > 1e-8

    inf = np.float64(np.inf)
    step_pen = np.float64(1e-4)
    prev_cost = np.full(n_perf, inf, dtype=np.float64)
    curr_cost = np.full(n_perf, inf, dtype=np.float64)
    ptrs: list[tuple[int, np.ndarray]] = []

    for i in range(n_ref):
        js = int(j_starts[i])
        je = int(j_ends[i])
        width = je - js
        dots = perf_feats[js:je].astype(np.float64, copy=False) @ ref_feats[i].astype(np.float64, copy=False)
        cost = 1.0 - dots
        p_act = perf_active[js:je]
        if not ref_active[i]:
            cost = np.where(p_act, 0.7, 0.0)
        else:
            cost = np.where(p_act, cost, 0.7)
        local_cost = cost

        row_ptr = np.zeros(width, dtype=np.uint8)
        curr_cost.fill(inf)

        if i == 0:
            # First row can only move horizontally from (0, 0).
            if js == 0 and width > 0:
                acc = np.cumsum(local_cost + step_pen, dtype=np.float64) - step_pen
                curr_cost[js:je] = acc
                row_ptr[1:] = 2
        else:
            # Vectorized vertical (from i-1, j) and diagonal (from i-1, j-1) candidates.
            up = prev_cost[js:je] + step_pen
            diag = np.full(width, inf, dtype=np.float64)
            if js > 0:
                diag[:] = prev_cost[js - 1 : je - 1]
            elif width > 1:
                diag[1:] = prev_cost[0 : je - 1]

            use_up = up < diag
            best = np.where(use_up, up, diag)
            move = np.where(use_up, np.uint8(1), np.uint8(0))
            curr_slice = best + local_cost

            # Sequential left-to-right pass only checks horizontal relaxation.
            prev_val = float(curr_slice[0])
            c_list = curr_slice.tolist()
            lc_list = local_cost.tolist()
            m_list = move.tolist()
            pen = float(step_pen)
            for k in range(1, width):
                cand_left = prev_val + pen + lc_list[k]
                if cand_left < c_list[k]:
                    c_list[k] = cand_left
                    m_list[k] = 2
                    prev_val = cand_left
                else:
                    prev_val = c_list[k]
            curr_cost[js:je] = np.asarray(c_list, dtype=np.float64)
            row_ptr = np.asarray(m_list, dtype=np.uint8)

        ptrs.append((js, row_ptr))
        prev_cost, curr_cost = curr_cost, prev_cost

    path: list[tuple[int, int]] = []
    i = n_ref - 1
    j = n_perf - 1
    while True:
        path.append((i, j))
        if i == 0 and j == 0:
            break
        js, row_ptr = ptrs[i]
        col = j - js
        if col < 0 or col >= len(row_ptr):
            raise RuntimeError(
                f"Sakoe-Chiba backtrack out of band at i={i}, j={j}, js={js}, width={len(row_ptr)}"
            )
        move = int(row_ptr[col])
        if move == 0:
            i -= 1
            j -= 1
        elif move == 1:
            i -= 1
        else:
            j -= 1

    path.reverse()
    return path


def _dtw_sakoe_chiba(
    ref_feats: np.ndarray,
    perf_feats: np.ndarray,
    *,
    band_ratio: float = 0.25,
    min_band_frames: int = 16,
) -> list[tuple[int, int]]:
    """Compute a constrained Sakoe-Chiba DTW path between two chroma matrices.

    Uses coarse-to-fine refinement when ``max(n_ref, n_perf) > 600`` so multi-minute
    repertoire aligns >10x faster while keeping full accuracy.
    """
    n_ref = ref_feats.shape[0]
    n_perf = perf_feats.shape[0]
    if n_ref == 0 or n_perf == 0:
        return []
    if n_ref == 1 and n_perf == 1:
        return [(0, 0)]

    if max(n_ref, n_perf) > 1500:
        factor = 4
        r_coarse = _downsample_chroma(ref_feats, factor)
        p_coarse = _downsample_chroma(perf_feats, factor)
        coarse_path = _dtw_sakoe_chiba(
            r_coarse,
            p_coarse,
            band_ratio=band_ratio,
            min_band_frames=max(8, min_band_frames // 2),
        )
        # Project coarse path onto fine row bounds with a generous ±48-frame (~1.2s) corridor.
        fine_pad = max(48, min_band_frames * 3)
        row_min = np.full(n_ref, n_perf, dtype=int)
        row_max = np.full(n_ref, -1, dtype=int)
        for ri_c, pi_c in coarse_path:
            r0 = ri_c * factor
            r1 = min(n_ref, (ri_c + 1) * factor)
            p0 = pi_c * factor
            p1 = min(n_perf - 1, (pi_c + 1) * factor - 1)
            row_min[r0:r1] = np.minimum(row_min[r0:r1], p0)
            row_max[r0:r1] = np.maximum(row_max[r0:r1], p1)
        # Forward-fill any uncovered trailing rows
        last_lo, last_hi = 0, 0
        for r in range(n_ref):
            if row_max[r] >= 0:
                last_lo, last_hi = row_min[r], row_max[r]
            else:
                row_min[r], row_max[r] = last_lo, last_hi
        j_starts = np.maximum(0, row_min - fine_pad)
        j_ends = np.minimum(n_perf, row_max + fine_pad + 1)
        # Guarantee endpoints (0, 0) and (n_ref - 1, n_perf - 1) are always inside the corridor.
        j_starts[0] = 0
        j_ends[-1] = n_perf
        return _dtw_sakoe_chiba_corridor(ref_feats, perf_feats, j_starts, j_ends)

    half_band = max(min_band_frames, int(round(max(n_ref, n_perf) * band_ratio)))
    scale = (n_perf - 1) / max(1, n_ref - 1)
    j_centers = np.rint(np.arange(n_ref) * scale).astype(int)
    j_starts = np.maximum(0, j_centers - half_band)
    j_ends = np.minimum(n_perf, j_centers + half_band + 1)
    return _dtw_sakoe_chiba_corridor(ref_feats, perf_feats, j_starts, j_ends)


def _dtw_subsequence(
    ref_feats: np.ndarray,
    perf_feats: np.ndarray,
) -> list[tuple[int, int]]:
    """Vectorised subsequence DTW finding where a practice excerpt sits inside the score.

    Uses step set ``{(1,1), (1,2), (2,1), (1,3), (3,1)}`` (supporting 0.33x to 3.0x
    tempo relative to the reference) with zero intra-column dependencies, so each
    column evaluates in a single vectorised NumPy pass.
    """
    n_ref = ref_feats.shape[0]
    n_perf = perf_feats.shape[0]
    if n_ref == 0 or n_perf == 0:
        return []
    if n_perf == 1:
        # Match single frame to best chroma frame.
        dots = ref_feats @ perf_feats[0]
        return [(int(np.argmax(dots)), 0)]

    ref_active = np.linalg.norm(ref_feats, axis=1) > 1e-8
    perf_active = np.linalg.norm(perf_feats, axis=1) > 1e-8

    # Cost matrix C[i, j] (shape n_ref x n_perf, float32).
    dots = ref_feats @ perf_feats.T
    cost = (1.0 - dots).astype(np.float32)
    both_silent = (~ref_active)[:, None] & (~perf_active)[None, :]
    one_silent = ref_active[:, None] ^ perf_active[None, :]
    cost[both_silent] = 0.0
    cost[one_silent] = 0.7

    inf = np.float32(np.inf)
    # Keep a 4-column ring buffer of accumulated cost for step offsets dj in {0, 1, 2, 3}.
    dp = np.full((n_ref, 4), inf, dtype=np.float32)
    # Backpointer code: 0=(1,1), 1=(1,2), 2=(2,1), 3=(1,3), 4=(3,1), 5=(0,1)
    ptr = np.zeros((n_ref, n_perf), dtype=np.uint8)

    # Free start anywhere along the reference at j = 0, with a tiny tie-break
    # preferring earlier occurrences (e.g. m.1 over an identical written-out repeat at m.33).
    early_bias = np.linspace(0.0, 0.02, n_ref, dtype=np.float32)
    dp[:, 0] = cost[:, 0] + early_bias
    allow_horiz_fallback = n_perf > 3 * max(0, n_ref - 1) + 1

    for j in range(1, n_perf):
        c_col = cost[:, j]
        col_j = j & 3
        col_j1 = (j - 1) & 3
        col_j2 = (j - 2) & 3
        col_j3 = (j - 3) & 3

        # Candidate 0: (i-1, j-1) — weight 1.0
        best_code = np.zeros(n_ref, dtype=np.uint8)

        cand0 = np.empty(n_ref, dtype=np.float32)
        cand0[0] = inf
        cand0[1:] = dp[:-1, col_j1] + c_col[1:]
        best = cand0

        # Candidate 2: (i-2, j-1) — faster than ref (up to 2x).
        # Pay full cost for every traversed reference frame so DTW cannot
        # cheaply teleport across a mismatched bar during an expressive pause.
        if n_ref >= 3:
            cand2 = np.full(n_ref, inf, dtype=np.float32)
            cand2[2:] = dp[:-2, col_j1] + cost[1:-1, j] + c_col[2:] + np.float32(0.01)
            mask = cand2 < best
            best = np.where(mask, cand2, best)
            best_code = np.where(mask, np.uint8(2), best_code)

        # Candidate 4: (i-3, j-1) — up to 3x
        if n_ref >= 4:
            cand4 = np.full(n_ref, inf, dtype=np.float32)
            cand4[3:] = (
                dp[:-3, col_j1]
                + cost[1:-2, j]
                + cost[2:-1, j]
                + c_col[3:]
                + np.float32(0.025)
            )
            mask = cand4 < best
            best = np.where(mask, cand4, best)
            best_code = np.where(mask, np.uint8(4), best_code)

        # Candidate 1: (i-1, j-2) — slower than ref (down to 0.5x)
        if j >= 2:
            cand1 = np.full(n_ref, inf, dtype=np.float32)
            cand1[1:] = dp[:-1, col_j2] + cost[1:, j - 1] + c_col[1:] + np.float32(0.01)
            mask = cand1 < best
            best = np.where(mask, cand1, best)
            best_code = np.where(mask, np.uint8(1), best_code)

        # Candidate 3: (i-1, j-3) — slower than ref (down to 0.33x)
        if j >= 3:
            cand3 = np.full(n_ref, inf, dtype=np.float32)
            cand3[1:] = (
                dp[:-1, col_j3]
                + cost[1:, j - 2]
                + cost[1:, j - 1]
                + c_col[1:]
                + np.float32(0.025)
            )
            mask = cand3 < best
            best = np.where(mask, cand3, best)
            best_code = np.where(mask, np.uint8(3), best_code)

        # Candidate 5: (i, j-1) high-penalty horizontal fallback when perf exceeds 3x ref length
        # so ultra-slow short excerpts never collapse dp[:, last] to all-inf.
        if allow_horiz_fallback:
            cand5 = dp[:, col_j1] + c_col + np.float32(0.5)
            mask = cand5 < best
            best = np.where(mask, cand5, best)
            best_code = np.where(mask, np.uint8(5), best_code)

        dp[:, col_j] = best
        ptr[:, j] = best_code

    # Free end: pick best reference frame at the end of the performance.
    i = int(np.argmin(dp[:, (n_perf - 1) & 3]))
    j = n_perf - 1
    path: list[tuple[int, int]] = []
    step_deltas = ((1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (0, 1))

    while j > 0:
        path.append((i, j))
        di, dj = step_deltas[int(ptr[i, j])]
        ni = max(0, i - di)
        nj = max(0, j - dj)
        if i == 0 and di > 0:
            break
        # Fill intermediate steps cleanly so interpolation maps stay dense.
        if dj > 1:
            for k in range(1, dj):
                path.append((i, j - k))
        elif di > 1:
            for k in range(1, di):
                path.append((i - k, j))
        i, j = ni, nj

    path.append((i, j))
    path.reverse()
    return path


def _build_warp_maps(
    path: list[tuple[int, int]],
    frame_s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build monotonic 1D interpolation arrays for ref<->perf time mapping."""
    ref_to_perf_vals: dict[int, list[int]] = defaultdict(list)
    perf_to_ref_vals: dict[int, list[int]] = defaultdict(list)
    for ri, pi in path:
        ref_to_perf_vals[ri].append(pi)
        perf_to_ref_vals[pi].append(ri)

    r_keys = np.array(sorted(ref_to_perf_vals.keys()), dtype=float) * frame_s
    r_vals = np.array([np.mean(ref_to_perf_vals[int(k)]) for k in sorted(ref_to_perf_vals.keys())], dtype=float) * frame_s

    p_keys = np.array(sorted(perf_to_ref_vals.keys()), dtype=float) * frame_s
    p_vals = np.array([np.mean(perf_to_ref_vals[int(k)]) for k in sorted(perf_to_ref_vals.keys())], dtype=float) * frame_s
    return r_keys, r_vals, p_keys, p_vals


def align_to_score(
    parsed: ParsedMidi,
    score: ReferenceScore,
    config: DTWConfig | None = None,
    *,
    excerpt: bool | str = "auto",
) -> ScoreAlignment:
    """Align a performed ``ParsedMidi`` against a ``ReferenceScore`` via DTW.

    Parameters
    ----------
    excerpt:
        ``"auto"`` (default) uses subsequence DTW when the take has fewer than
        75% of the reference score's notes (a partial practice excerpt), and
        full-piece Sakoe-Chiba DTW otherwise. Pass ``True`` or ``False`` to
        override explicitly.
    """
    cfg = config or DTWConfig()
    total_measures = len(score.measure_bounds_s)
    if not score.notes or not parsed.notes:
        return ScoreAlignment(
            reference_path=score.path,
            has_track_hands=score.has_track_hands,
            measure_count=total_measures,
            matched_count=0,
            wrong_count=0,
            extra_count=len(parsed.notes),
            missed_count=len(score.notes),
            accuracy_pct=100.0 if (not score.notes and not parsed.notes) else 0.0,
            tempo_ratio=1.0,
            mean_abs_timing_ms=0.0,
            aligned_notes=[],
            measure_bounds_s=list(score.measure_bounds_s),
            frame_s=cfg.frame_s,
            is_excerpt=False,
            total_score_measures=total_measures,
            aligned_measure_range=(
                (score.measure_bounds_s[0][0], score.measure_bounds_s[-1][0])
                if score.measure_bounds_s
                else (0, 0)
            ),
        )

    # Trim leading/trailing silence before DTW so dead air after hitting Record
    # never distorts the start or end of the warp path.
    # Include pedal_release_s (capped +2s past key release) so early-released pedaled
    # final whole notes keep their musical endpoint.
    ref_t0 = score.notes[0].onset_s
    ref_t1 = max(n.onset_s + n.duration_s for n in score.notes)
    perf_t0 = parsed.notes[0].onset_s
    perf_t1 = max(
        max(n.key_release_s, min(n.pedal_release_s, n.key_release_s + 2.0))
        for n in parsed.notes
    )

    ref_tuples = [(n.pitch, n.onset_s - ref_t0, n.duration_s) for n in score.notes]
    perf_tuples = [
        (n.pitch, n.onset_s - perf_t0, min(n.effective_duration_s, n.duration_s + 2.0))
        for n in parsed.notes
    ]

    ref_feats = _extract_chroma_frames(ref_tuples, max(cfg.frame_s, ref_t1 - ref_t0), cfg)
    perf_feats = _extract_chroma_frames(perf_tuples, max(cfg.frame_s, perf_t1 - perf_t0), cfg)

    if excerpt == "auto":
        # Count distinct onset clusters (~40 ms) so simultaneous overtone extras
        # in acoustic-transcribed MIDI don't mask a partial practice excerpt.
        def _count_onsets(onsets: list[float], tol: float = 0.04) -> int:
            if not onsets:
                return 0
            cnt = 1
            prev = onsets[0]
            for t in onsets[1:]:
                if t - prev > tol:
                    cnt += 1
                    prev = t
            return cnt

        ref_onsets = _count_onsets([n.onset_s for n in score.notes])
        perf_onsets = _count_onsets([n.onset_s for n in parsed.notes])
        if total_measures >= 2 and (
            len(parsed.notes) < 0.75 * len(score.notes)
            or (ref_onsets > 0 and perf_onsets < 0.75 * ref_onsets)
        ):
            use_excerpt = True
        elif total_measures >= 3 and (
            len(parsed.notes) < 0.92 * len(score.notes)
            or len(parsed.notes) > 1.18 * len(score.notes)
        ):
            # Coarse subsequence probe catches 75–92% excerpts (e.g. bars 2–4 of 4)
            # and short mid-piece restarts where note-count ratio alone misses.
            r_c = _downsample_chroma(ref_feats, 4)
            p_c = _downsample_chroma(perf_feats, 4)
            if r_c.shape[0] >= 2 and p_c.shape[0] >= 2:
                c_path = _dtw_subsequence(r_c, p_c)
                if c_path:
                    span_ratio = (c_path[-1][0] - c_path[0][0] + 1) / float(r_c.shape[0])
                    use_excerpt = span_ratio < 0.85
                else:
                    use_excerpt = False
            else:
                use_excerpt = False
        else:
            use_excerpt = False
    else:
        use_excerpt = bool(excerpt)

    if use_excerpt:
        path = _dtw_subsequence(ref_feats, perf_feats)
    else:
        path = _dtw_sakoe_chiba(
            ref_feats,
            perf_feats,
            band_ratio=cfg.band_ratio,
            min_band_frames=cfg.min_band_frames,
        )
    r_keys, r_vals, p_keys, p_vals = _build_warp_maps(path, cfg.frame_s)
    r_keys = r_keys + ref_t0
    r_vals = r_vals + perf_t0
    p_keys = p_keys + perf_t0
    p_vals = p_vals + ref_t0

    # Restrict candidate reference notes & measure bounds when aligning an excerpt.
    if use_excerpt and r_keys.size >= 2:
        ref_win_start = float(r_keys[0]) - 0.06
        ref_win_end = float(r_keys[-1]) + 0.05
        # If warp reached past 60% of the final reached measure, extend ref_win_end to just
        # before the next measure's downbeat so dropped trailing beats count as missed notes.
        for _m, b0, b1 in score.measure_bounds_s:
            if b0 <= ref_win_end < b1 and (ref_win_end - b0) >= 0.6 * max(0.05, b1 - b0):
                ref_win_end = b1 - 1e-4
                break
        active_score_notes = [
            n for n in score.notes if ref_win_start <= n.onset_s <= ref_win_end
        ]
        if not active_score_notes:
            active_score_notes = list(score.notes)
        m_min = min(n.measure for n in active_score_notes)
        m_max = max(n.measure for n in active_score_notes)
        active_bounds = [
            b for b in score.measure_bounds_s if m_min <= b[0] <= m_max
        ]
    else:
        active_score_notes = list(score.notes)
        active_bounds = list(score.measure_bounds_s)

    # Estimate global tempo ratio (perf duration / ref duration) across aligned span.
    ref_span = (
        max(0.0, active_score_notes[-1].onset_s - active_score_notes[0].onset_s)
        if len(active_score_notes) >= 2
        else 0.0
    )
    perf_span = (
        max(0.0, parsed.notes[-1].onset_s - parsed.notes[0].onset_s)
        if len(parsed.notes) >= 2
        else 0.0
    )
    tempo_ratio = (perf_span / ref_span) if ref_span > 1e-3 and perf_span > 1e-3 else 1.0

    # Estimated score time for every performed note via DTW warp.
    perf_est_ref_s = [
        float(np.interp(n.onset_s, p_keys, p_vals)) for n in parsed.notes
    ]

    # Sort performed indices by estimated reference time for O(N log N) bisect window scans.
    perf_by_est = sorted(range(len(parsed.notes)), key=lambda pi: perf_est_ref_s[pi])
    perf_est_sorted = [perf_est_ref_s[pi] for pi in perf_by_est]
    ref_onsets_sorted = [rn.onset_s for rn in active_score_notes]
    bound_starts = [b[1] for b in active_bounds]

    def _measure_for_ref_time(t_s: float) -> int | None:
        if not active_bounds:
            return None
        idx = bisect_right(bound_starts, t_s) - 1
        if 0 <= idx < len(active_bounds):
            m, b0, b1 = active_bounds[idx]
            if b0 - 0.05 <= t_s <= b1 + 0.05:
                return m
        return None

    # Stage 1: Exact-pitch one-to-one matching within match_window_s.
    exact_candidates: list[tuple[float, int, int]] = []
    for ri, r in enumerate(active_score_notes):
        lo = bisect_left(perf_est_sorted, r.onset_s - cfg.match_window_s)
        hi = bisect_right(perf_est_sorted, r.onset_s + cfg.match_window_s)
        for pos in range(lo, hi):
            pi = perf_by_est[pos]
            if r.pitch != parsed.notes[pi].pitch:
                continue
            err = abs(perf_est_sorted[pos] - r.onset_s)
            exact_candidates.append((err, ri, pi))
    exact_candidates.sort(key=lambda item: item[0])

    matched_ref: dict[int, int] = {}
    matched_perf: dict[int, int] = {}
    for _err, ri, pi in exact_candidates:
        if ri in matched_ref or pi in matched_perf:
            continue
        matched_ref[ri] = pi
        matched_perf[pi] = ri

    # Stage 1b: Anchor-bounded exact-pitch rescue for shifted/rolled block chords
    # (and pause-adjacent notes) that sit cleanly between matched neighbours.
    def _anchor_perf_bounds(ref_onset_s: float) -> tuple[float, float]:
        lo = -np.inf
        hi = np.inf
        for m_ri, m_pi in matched_ref.items():
            mr_s = active_score_notes[m_ri].onset_s
            mp_s = parsed.notes[m_pi].onset_s
            if mr_s < ref_onset_s - 0.05:
                if mp_s > lo:
                    lo = mp_s
            elif mr_s > ref_onset_s + 0.05:
                if mp_s < hi:
                    hi = mp_s
        return lo, hi

    def _group_unmatched_by_onset(
        indices: list[int],
        get_onset,
        tol_s: float,
    ) -> list[list[int]]:
        if not indices:
            return []
        ordered = sorted(indices, key=get_onset)
        groups: list[list[int]] = [[ordered[0]]]
        for idx in ordered[1:]:
            if get_onset(idx) - get_onset(groups[-1][-1]) <= tol_s:
                groups[-1].append(idx)
            else:
                groups.append([idx])
        return groups

    unmatched_ref_idxs = [ri for ri in range(len(active_score_notes)) if ri not in matched_ref]
    unmatched_perf_idxs = [pi for pi in range(len(parsed.notes)) if pi not in matched_perf]

    ref_groups = _group_unmatched_by_onset(
        unmatched_ref_idxs,
        lambda ri: active_score_notes[ri].onset_s,
        cfg.chord_group_tol_s,
    )
    perf_groups = _group_unmatched_by_onset(
        unmatched_perf_idxs,
        lambda pi: parsed.notes[pi].onset_s,
        cfg.perf_chord_group_tol_s,
    )

    # First rescue matching block/rolled chords (2+ shared pitches within anchor bracket).
    chord_pairs: list[tuple[int, float, int, int]] = []
    for rgi, rg in enumerate(ref_groups):
        if len(rg) < 2:
            continue
        r_onset = float(np.mean([active_score_notes[ri].onset_s for ri in rg]))
        lo_p, hi_p = _anchor_perf_bounds(r_onset)
        r_pitches: dict[int, int] = defaultdict(int)
        for ri in rg:
            r_pitches[active_score_notes[ri].pitch] += 1

        for pgi, pg in enumerate(perf_groups):
            if len(pg) < 2:
                continue
            p_min_s = parsed.notes[pg[0]].onset_s
            p_max_s = parsed.notes[pg[-1]].onset_s
            if p_max_s < lo_p - 0.12 or p_min_s > hi_p + 0.12:
                continue
            p_est_ref = float(np.mean([perf_est_ref_s[pi] for pi in pg]))
            time_err = abs(p_est_ref - r_onset)
            if time_err > cfg.chord_rescue_window_s:
                continue
            p_pitches: dict[int, int] = defaultdict(int)
            for pi in pg:
                p_pitches[parsed.notes[pi].pitch] += 1
            shared = sum(min(cnt, p_pitches.get(pt, 0)) for pt, cnt in r_pitches.items())
            if shared >= 2:
                chord_pairs.append((-shared, time_err, rgi, pgi))

    chord_pairs.sort(key=lambda item: (item[0], item[1]))
    used_rg: set[int] = set()
    used_pg: set[int] = set()
    for _neg_shared, _err, rgi, pgi in chord_pairs:
        if rgi in used_rg or pgi in used_pg:
            continue
        used_rg.add(rgi)
        used_pg.add(pgi)
        rg = ref_groups[rgi]
        pg = perf_groups[pgi]
        # Pair identical pitches 1-to-1 inside the matched chord pair.
        perf_by_pitch: dict[int, list[int]] = defaultdict(list)
        for pi in pg:
            if pi not in matched_perf:
                perf_by_pitch[parsed.notes[pi].pitch].append(pi)
        for ri in rg:
            if ri in matched_ref:
                continue
            cands = perf_by_pitch.get(active_score_notes[ri].pitch)
            if cands:
                pi = cands.pop(0)
                matched_ref[ri] = pi
                matched_perf[pi] = ri

    # Bounded single-note exact-pitch rescue inside strict anchor bracket and same measure.
    single_rescue: list[tuple[float, int, int]] = []
    for ri, r in enumerate(active_score_notes):
        if ri in matched_ref:
            continue
        lo_p, hi_p = _anchor_perf_bounds(r.onset_s)
        lo_i = bisect_left(perf_est_sorted, r.onset_s - cfg.single_rescue_window_s)
        hi_i = bisect_right(perf_est_sorted, r.onset_s + cfg.single_rescue_window_s)
        for pos in range(lo_i, hi_i):
            pi = perf_by_est[pos]
            p = parsed.notes[pi]
            if pi in matched_perf or r.pitch != p.pitch:
                continue
            if p.onset_s < lo_p - 0.05 or p.onset_s > hi_p + 0.05:
                continue
            est_m = _measure_for_ref_time(perf_est_sorted[pos])
            if est_m is not None and est_m != r.measure:
                continue
            err = abs(perf_est_sorted[pos] - r.onset_s)
            single_rescue.append((err, ri, pi))
    single_rescue.sort(key=lambda item: item[0])
    for _err, ri, pi in single_rescue:
        if ri in matched_ref or pi in matched_perf:
            continue
        matched_ref[ri] = pi
        matched_perf[pi] = ri

    # Stage 2: Wrong-pitch matching among leftover notes within wrong_note_window_s.
    wrong_candidates: list[tuple[float, int, int, int]] = []
    for ri, r in enumerate(active_score_notes):
        if ri in matched_ref:
            continue
        lo_i = bisect_left(perf_est_sorted, r.onset_s - cfg.wrong_note_window_s)
        hi_i = bisect_right(perf_est_sorted, r.onset_s + cfg.wrong_note_window_s)
        for pos in range(lo_i, hi_i):
            pi = perf_by_est[pos]
            if pi in matched_perf:
                continue
            err = abs(perf_est_sorted[pos] - r.onset_s)
            wrong_candidates.append((err, abs(parsed.notes[pi].pitch - r.pitch), ri, pi))
    wrong_candidates.sort(key=lambda item: (item[0], item[1]))

    wrong_ref: dict[int, int] = {}
    wrong_perf: dict[int, int] = {}
    for _err, _pdiff, ri, pi in wrong_candidates:
        if ri in wrong_ref or pi in wrong_perf:
            continue
        wrong_ref[ri] = pi
        wrong_perf[pi] = ri

    # Global linear anchor (informational cumulative drift across the take).
    if matched_ref:
        offsets = [
            parsed.notes[pi].onset_s - active_score_notes[ri].onset_s * tempo_ratio
            for ri, pi in matched_ref.items()
        ]
        anchor_shift_s = float(np.median(offsets))
    else:
        anchor_shift_s = 0.0

    # Per-bar local linear model (local slope + median anchor) so cumulative drift
    # from an earlier pause or rubato never punishes spotless downstream bars.
    matched_by_measure: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for ri, pi in matched_ref.items():
        r = active_score_notes[ri]
        p = parsed.notes[pi]
        matched_by_measure[r.measure].append((r.onset_s, p.onset_s))

    bar_local_model: dict[int, tuple[float, float]] = {}  # measure -> (slope, intercept)
    for m_num, pairs in matched_by_measure.items():
        # Group simultaneous score onsets by median performed time for robust slope.
        by_r: dict[int, list[float]] = defaultdict(list)
        for rs, ps in pairs:
            by_r[int(round(rs * 1000.0))].append(ps)
        distinct_r = np.array(sorted(by_r.keys()), dtype=float) / 1000.0
        distinct_p = np.array([float(np.median(by_r[k])) for k in sorted(by_r.keys())], dtype=float)

        if distinct_r.size >= 3 and (distinct_r[-1] - distinct_r[0]) > 0.05:
            # Robust pairwise (Theil-Sen) median slope across non-adjacent points.
            slopes: list[float] = []
            for idx_a in range(distinct_r.size):
                for idx_b in range(idx_a + 1, distinct_r.size):
                    dr = distinct_r[idx_b] - distinct_r[idx_a]
                    if dr > 0.04:
                        slopes.append((distinct_p[idx_b] - distinct_p[idx_a]) / dr)
            if slopes:
                bar_slope = float(np.clip(np.median(slopes), 0.25, 4.0))
            else:
                bar_slope = tempo_ratio
        elif distinct_r.size == 2 and (distinct_r[1] - distinct_r[0]) > 0.05:
            bar_slope = float(np.clip((distinct_p[1] - distinct_p[0]) / (distinct_r[1] - distinct_r[0]), 0.25, 4.0))
        else:
            bar_slope = tempo_ratio

        bar_intercept = float(np.median([ps - bar_slope * rs for rs, ps in pairs]))
        bar_local_model[m_num] = (bar_slope, bar_intercept)

    # Helper for projecting extra notes onto nearest active score (measure, beat) in O(log N).
    def _nearest_score_pos(est_ref_s: float) -> tuple[int, float]:
        pos = bisect_left(ref_onsets_sorted, est_ref_s)
        best_ri = max(0, min(len(active_score_notes) - 1, pos))
        if pos > 0:
            left_d = abs(ref_onsets_sorted[pos - 1] - est_ref_s)
            right_d = abs(ref_onsets_sorted[best_ri] - est_ref_s)
            if left_d <= right_d:
                best_ri = pos - 1
        best_r = active_score_notes[best_ri]
        return best_r.measure, best_r.beat

    aligned: list[AlignedNote] = []
    abs_local_timings: list[float] = []
    abs_global_drifts: list[float] = []

    for ri, r in enumerate(active_score_notes):
        if ri in matched_ref:
            p = parsed.notes[matched_ref[ri]]
            global_expected_s = r.onset_s * tempo_ratio + anchor_shift_s
            global_drift_ms = (p.onset_s - global_expected_s) * 1000.0
            bar_slope, bar_intercept = bar_local_model.get(r.measure, (tempo_ratio, anchor_shift_s))
            local_expected_s = r.onset_s * bar_slope + bar_intercept
            local_offset_ms = (p.onset_s - local_expected_s) * 1000.0

            abs_local_timings.append(abs(local_offset_ms))
            abs_global_drifts.append(abs(global_drift_ms))
            aligned.append(
                AlignedNote(
                    status="matched",
                    measure=r.measure,
                    beat=r.beat,
                    hand=r.hand,
                    score_pitch=r.pitch,
                    perf_pitch=p.pitch,
                    score_onset_s=r.onset_s,
                    perf_onset_s=p.onset_s,
                    perf_velocity=p.velocity,
                    timing_offset_ms=local_offset_ms,
                    global_drift_ms=global_drift_ms,
                )
            )
        elif ri in wrong_ref:
            p = parsed.notes[wrong_ref[ri]]
            global_expected_s = r.onset_s * tempo_ratio + anchor_shift_s
            global_drift_ms = (p.onset_s - global_expected_s) * 1000.0
            bar_slope, bar_intercept = bar_local_model.get(r.measure, (tempo_ratio, anchor_shift_s))
            local_expected_s = r.onset_s * bar_slope + bar_intercept
            local_offset_ms = (p.onset_s - local_expected_s) * 1000.0
            aligned.append(
                AlignedNote(
                    status="wrong",
                    measure=r.measure,
                    beat=r.beat,
                    hand=r.hand,
                    score_pitch=r.pitch,
                    perf_pitch=p.pitch,
                    score_onset_s=r.onset_s,
                    perf_onset_s=p.onset_s,
                    perf_velocity=p.velocity,
                    timing_offset_ms=local_offset_ms,
                    global_drift_ms=global_drift_ms,
                )
            )
        else:
            aligned.append(
                AlignedNote(
                    status="missed",
                    measure=r.measure,
                    beat=r.beat,
                    hand=r.hand,
                    score_pitch=r.pitch,
                    perf_pitch=None,
                    score_onset_s=r.onset_s,
                    perf_onset_s=None,
                    perf_velocity=None,
                    timing_offset_ms=None,
                    global_drift_ms=None,
                )
            )

    for pi, p in enumerate(parsed.notes):
        if pi in matched_perf or pi in wrong_perf:
            continue
        est_ref_s = perf_est_ref_s[pi]
        measure, beat = _nearest_score_pos(est_ref_s)
        aligned.append(
            AlignedNote(
                status="extra",
                measure=measure,
                beat=beat,
                hand=None,
                score_pitch=None,
                perf_pitch=p.pitch,
                score_onset_s=None,
                perf_onset_s=p.onset_s,
                perf_velocity=p.velocity,
                timing_offset_ms=None,
                global_drift_ms=None,
            )
        )

    aligned.sort(
        key=lambda a: (
            a.measure,
            a.beat,
            a.score_onset_s if a.score_onset_s is not None else (a.perf_onset_s or 0.0),
            a.status,
        )
    )

    matched_count = len(matched_ref)
    wrong_count = len(wrong_ref)
    missed_count = len(active_score_notes) - matched_count - wrong_count
    extra_count = len(parsed.notes) - matched_count - wrong_count
    accuracy_pct = (
        (matched_count / len(active_score_notes)) * 100.0 if active_score_notes else 100.0
    )
    mean_abs_timing_ms = float(np.mean(abs_local_timings)) if abs_local_timings else 0.0
    mean_abs_global_drift_ms = float(np.mean(abs_global_drifts)) if abs_global_drifts else 0.0

    warp_path = [(float(rk), float(rv)) for rk, rv in zip(r_keys, r_vals)]
    measure_range = (
        (active_bounds[0][0], active_bounds[-1][0]) if active_bounds else (0, 0)
    )

    return ScoreAlignment(
        reference_path=score.path,
        has_track_hands=score.has_track_hands,
        measure_count=len(active_bounds),
        matched_count=matched_count,
        wrong_count=wrong_count,
        extra_count=extra_count,
        missed_count=missed_count,
        accuracy_pct=accuracy_pct,
        tempo_ratio=tempo_ratio,
        mean_abs_timing_ms=mean_abs_timing_ms,
        aligned_notes=aligned,
        measure_bounds_s=active_bounds,
        warp_path=warp_path,
        frame_s=cfg.frame_s,
        is_excerpt=use_excerpt,
        total_score_measures=total_measures,
        aligned_measure_range=measure_range,
        mean_abs_global_drift_ms=mean_abs_global_drift_ms,
    )

