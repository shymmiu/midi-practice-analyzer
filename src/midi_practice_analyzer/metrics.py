"""Practice metrics for Phase 1 (score-free) and Phase 2 (score-aligned).

Measures raw quantitative indicators alongside configurable thresholds rather
than issuing rigid pass/fail grades.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .align import (
    AlignedNote,
    DTWConfig,
    OnsetCluster,
    ReferenceScore,
    ScoreAlignment,
    align_to_score,
    cluster_onsets,
    compute_iois,
    compute_local_bpm,
    pitch_name,
)
from .parser import ParsedMidi


@dataclass(frozen=True, slots=True)
class ProblemBarWeights:
    """Transparent weights for ranking per-bar practice priorities."""

    wrong_note: float = 3.0
    missed_note: float = 3.0
    extra_note: float = 1.5
    timing_per_10pct: float = 1.0
    timing_deadband_pct: float = 5.0
    timing_offset_per_25ms: float = 0.75
    timing_offset_deadband_ms: float = 20.0
    evenness_per_5_vel_std: float = 0.5
    evenness_deadband_vel_std: float = 10.0


@dataclass(frozen=True, slots=True)
class AnalysisConfig:
    """Configurable thresholds and analysis parameters."""

    onset_tolerance_ms: float = 40.0
    max_cluster_span_ms: float = 180.0
    wide_roll_ms: float = 100.0
    tight_chord_ms: float = 20.0
    sloppy_chord_ms: float = 45.0
    split_pitch: int = 60  # C4 / middle C fallback for score-free hand balance
    bpm_window_iois: int = 4
    evenness_window_notes: int = 8
    target_bpm: float | None = None
    subdivision: float = 1.0  # clusters per beat (1=quarter, 2=eighth, 4=sixteenth)
    rush_threshold_pct: float = 8.0
    drag_threshold_pct: float = 8.0
    imbalance_threshold_diff: float = 12.0
    velocity_evenness_threshold_std: float = 10.0
    ioi_evenness_threshold_cv: float = 0.08
    ioi_pause_multiplier: float = 2.5
    pedal_bleed_min_overlap_s: float = 0.10
    pedal_bleed_min_new_pcs: int = 2
    dtw: DTWConfig = field(default_factory=DTWConfig)
    problem_weights: ProblemBarWeights = field(default_factory=ProblemBarWeights)

    def __post_init__(self) -> None:
        if self.subdivision <= 0:
            raise ValueError("AnalysisConfig.subdivision must be > 0")
        if self.bpm_window_iois < 1:
            raise ValueError("AnalysisConfig.bpm_window_iois must be >= 1")
        if self.evenness_window_notes < 2:
            raise ValueError("AnalysisConfig.evenness_window_notes must be >= 2")
        if self.onset_tolerance_ms <= 0:
            raise ValueError("AnalysisConfig.onset_tolerance_ms must be > 0")
        if self.sloppy_chord_ms <= 0:
            raise ValueError("AnalysisConfig.sloppy_chord_ms must be > 0")
        if self.wide_roll_ms <= 0:
            raise ValueError("AnalysisConfig.wide_roll_ms must be > 0")
        if self.target_bpm is not None and self.target_bpm <= 0:
            raise ValueError("AnalysisConfig.target_bpm must be > 0")


@dataclass(frozen=True, slots=True)
class TempoDeviationWindow:
    start_s: float
    end_s: float
    bpm: float
    delta_pct: float
    kind: str  # "rush" or "drag"


@dataclass(frozen=True, slots=True)
class TempoMetrics:
    baseline_bpm: float
    baseline_source: str  # "target" or "median"
    median_bpm: float
    min_bpm: float
    max_bpm: float
    max_rush_pct: float
    max_drag_pct: float
    deviation_windows: list[TempoDeviationWindow]


@dataclass(frozen=True, slots=True)
class EvennessMetrics:
    ioi_mean_s: float
    ioi_std_s: float
    ioi_cv: float
    worst_window_ioi_cv: float
    velocity_mean: float
    velocity_std: float
    velocity_cv: float
    worst_window_velocity_std: float
    note_count: int
    ioi_median_s: float = 0.0
    ioi_iqr_s: float = 0.0
    ioi_filtered_cv: float = 0.0
    worst_window_filtered_ioi_cv: float = 0.0
    ioi_pause_count: int = 0
    rh_velocity_std: float | None = None
    lh_velocity_std: float | None = None


@dataclass(frozen=True, slots=True)
class BalanceMetrics:
    split_pitch: int
    lh_count: int
    rh_count: int
    lh_mean_velocity: float | None
    rh_mean_velocity: float | None
    lh_std_velocity: float | None
    rh_std_velocity: float | None
    lh_minus_rh: float | None
    lh_to_rh_ratio: float | None
    source: str = "pitch_split"  # "pitch_split" or "score_tracks"


@dataclass(frozen=True, slots=True)
class ChordIssue:
    index: int
    onset_s: float
    spread_ms: float
    pitches: list[int]


@dataclass(frozen=True, slots=True)
class ChordMetrics:
    chord_count: int
    tight_count: int
    acceptable_count: int
    sloppy_count: int
    wide_roll_count: int
    mean_spread_ms: float
    median_spread_ms: float
    max_spread_ms: float
    sloppy_chords: list[ChordIssue]


@dataclass(frozen=True, slots=True)
class PedalBleedEvent:
    pedal_onset_s: float
    pedal_release_s: float
    change_s: float
    overlap_s: float
    prev_bass_pc: int
    new_bass_pc: int
    new_pitch_classes: list[int]


@dataclass(frozen=True, slots=True)
class PedalMetrics:
    pedal_event_count: int
    total_pedal_s: float
    pedal_coverage_pct: float
    bleed_events: list[PedalBleedEvent]
    soft_pedal_event_count: int = 0
    total_soft_pedal_s: float = 0.0
    soft_pedal_coverage_pct: float = 0.0
    sostenuto_event_count: int = 0


@dataclass(frozen=True, slots=True)
class BarStats:
    measure: int
    matched_count: int
    wrong_count: int
    missed_count: int
    extra_count: int
    bar_bpm: float | None
    bpm_delta_pct: float | None
    mean_abs_timing_ms: float | None  # local bar-internal timing error
    velocity_std: float | None
    problem_score: float
    reasons: list[str]
    mean_global_drift_ms: float | None = None  # informational cumulative drift


@dataclass(frozen=True, slots=True)
class ScoreSummary:
    reference_path: str | None
    has_track_hands: bool
    measure_count: int
    matched_count: int
    wrong_count: int
    extra_count: int
    missed_count: int
    accuracy_pct: float
    tempo_ratio: float
    mean_abs_timing_ms: float  # mean |local bar-internal timing offset|
    bar_stats: list[BarStats]
    problem_bars: list[BarStats]
    is_excerpt: bool = False
    total_score_measures: int = 0
    aligned_measure_range: tuple[int, int] = (0, 0)
    measure_bounds_s: list[tuple[int, float, float]] = field(default_factory=list)
    aligned_notes: list[AlignedNote] = field(default_factory=list)
    mean_abs_global_drift_ms: float = 0.0
    warp_path: list[tuple[float, float]] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class AnalysisReport:
    path: str | None
    duration_s: float
    note_count: int
    cluster_count: int
    dangling_notes: int
    dangling_pedals: int
    config: AnalysisConfig
    tempo: TempoMetrics
    evenness: EvennessMetrics
    balance: BalanceMetrics
    chords: ChordMetrics
    pedal: PedalMetrics
    observations: list[str] = field(default_factory=list)
    score_alignment: ScoreSummary | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compute_tempo_metrics(
    clusters: list[OnsetCluster],
    cfg: AnalysisConfig,
) -> TempoMetrics:
    iois = [i for i in compute_iois(clusters) if i > 1e-6]
    if not iois:
        return TempoMetrics(
            baseline_bpm=0.0,
            baseline_source="target" if cfg.target_bpm is not None else "median",
            median_bpm=0.0,
            min_bpm=0.0,
            max_bpm=0.0,
            max_rush_pct=0.0,
            max_drag_pct=0.0,
            deviation_windows=[],
        )

    median_ioi = float(np.median(iois))
    median_bpm = 60.0 / (median_ioi * cfg.subdivision)
    if cfg.target_bpm is not None:
        baseline_bpm = float(cfg.target_bpm)
        baseline_source = "target"
    else:
        baseline_bpm = median_bpm
        baseline_source = "median"

    curve = compute_local_bpm(
        clusters,
        window_size=cfg.bpm_window_iois,
        subdivision=cfg.subdivision,
    )
    if not curve:
        curve = [(clusters[0].onset_s, median_bpm)]

    bpms = [b for _, b in curve]
    min_bpm = min(bpms)
    max_bpm = max(bpms)

    win = max(1, min(cfg.bpm_window_iois, len(iois)))
    raw_windows: list[TempoDeviationWindow] = []
    max_rush_pct = 0.0
    max_drag_pct = 0.0

    for idx, (_t_center, bpm) in enumerate(curve):
        delta_pct = ((bpm - baseline_bpm) / baseline_bpm) * 100.0 if baseline_bpm > 0 else 0.0
        if delta_pct > max_rush_pct:
            max_rush_pct = delta_pct
        if delta_pct < max_drag_pct:
            max_drag_pct = delta_pct

        if delta_pct >= cfg.rush_threshold_pct:
            kind = "rush"
        elif delta_pct <= -cfg.drag_threshold_pct:
            kind = "drag"
        else:
            continue

        start_s = clusters[idx].onset_s
        end_s = clusters[min(idx + win, len(clusters) - 1)].onset_s
        raw_windows.append(
            TempoDeviationWindow(
                start_s=start_s,
                end_s=end_s,
                bpm=bpm,
                delta_pct=delta_pct,
                kind=kind,
            )
        )

    # Merge contiguous/overlapping deviation windows of the same kind.
    merged: list[TempoDeviationWindow] = []
    for item in raw_windows:
        if merged and merged[-1].kind == item.kind and item.start_s <= merged[-1].end_s + 0.01:
            prev = merged[-1]
            keep_peak = item if abs(item.delta_pct) > abs(prev.delta_pct) else prev
            merged[-1] = TempoDeviationWindow(
                start_s=prev.start_s,
                end_s=max(prev.end_s, item.end_s),
                bpm=keep_peak.bpm,
                delta_pct=keep_peak.delta_pct,
                kind=prev.kind,
            )
        else:
            merged.append(item)

    return TempoMetrics(
        baseline_bpm=baseline_bpm,
        baseline_source=baseline_source,
        median_bpm=median_bpm,
        min_bpm=min_bpm,
        max_bpm=max_bpm,
        max_rush_pct=max_rush_pct,
        max_drag_pct=max_drag_pct,
        deviation_windows=merged,
    )


def _compute_evenness_metrics(
    clusters: list[OnsetCluster],
    notes: list,
    cfg: AnalysisConfig,
    alignment: ScoreAlignment | None = None,
) -> EvennessMetrics:
    iois = np.asarray([i for i in compute_iois(clusters) if i > 1e-6], dtype=float)
    if iois.size > 0:
        ioi_mean = float(np.mean(iois))
        ioi_std = float(np.std(iois))
        ioi_cv = ioi_std / ioi_mean if ioi_mean > 0 else 0.0
        ioi_median = float(np.median(iois))
        q75, q25 = np.percentile(iois, [75, 25])
        ioi_iqr = float(q75 - q25)

        w = max(2, min(cfg.evenness_window_notes, iois.size))
        worst_ioi_cv = max(
            float(np.std(iois[i : i + w]) / np.mean(iois[i : i + w]))
            for i in range(iois.size - w + 1)
            if np.mean(iois[i : i + w]) > 0
        ) if iois.size >= 2 else ioi_cv

        # Pause-filtered IOI CV: exclude inter-phrase pauses exceeding pause_multiplier * median,
        # and evaluate sliding windows within contiguous non-pause segments so pauses aren't stitched.
        pause_cutoff = ioi_median * cfg.ioi_pause_multiplier
        filtered = iois[iois <= pause_cutoff]
        pause_count = int(iois.size - filtered.size)
        if filtered.size >= 2 and np.mean(filtered) > 0:
            ioi_filtered_cv = float(np.std(filtered) / np.mean(filtered))
            segments: list[list[float]] = []
            cur_seg: list[float] = []
            for v in iois.tolist():
                if v <= pause_cutoff:
                    cur_seg.append(v)
                elif cur_seg:
                    segments.append(cur_seg)
                    cur_seg = []
            if cur_seg:
                segments.append(cur_seg)
            seg_cvs: list[float] = []
            for seg in segments:
                if len(seg) < 2:
                    continue
                arr = np.asarray(seg, dtype=float)
                wf = max(2, min(cfg.evenness_window_notes, arr.size))
                for i in range(arr.size - wf + 1):
                    win_mean = float(np.mean(arr[i : i + wf]))
                    if win_mean > 0:
                        seg_cvs.append(float(np.std(arr[i : i + wf]) / win_mean))
            worst_filtered_ioi_cv = max(seg_cvs) if seg_cvs else ioi_filtered_cv
        else:
            ioi_filtered_cv = ioi_cv
            worst_filtered_ioi_cv = worst_ioi_cv
    else:
        ioi_mean = ioi_std = ioi_cv = worst_ioi_cv = 0.0
        ioi_median = ioi_iqr = ioi_filtered_cv = worst_filtered_ioi_cv = 0.0
        pause_count = 0

    vels = np.asarray([n.velocity for n in notes], dtype=float)
    if vels.size > 0:
        vel_mean = float(np.mean(vels))
        vel_std = float(np.std(vels))
        vel_cv = vel_std / vel_mean if vel_mean > 0 else 0.0
        w = max(2, min(cfg.evenness_window_notes, vels.size))
        worst_vel_std = max(
            float(np.std(vels[i : i + w]))
            for i in range(vels.size - w + 1)
        ) if vels.size >= 2 else vel_std
    else:
        vel_mean = vel_std = vel_cv = worst_vel_std = 0.0

    # Per-hand velocity evenness prevents expressive RH-over-LH voicing from firing false warnings.
    rh_vels: list[int] = []
    lh_vels: list[int] = []
    if alignment is not None and alignment.has_track_hands:
        rh_vels = [a.perf_velocity for a in alignment.aligned_notes if a.hand == "RH" and a.perf_velocity is not None]
        lh_vels = [a.perf_velocity for a in alignment.aligned_notes if a.hand == "LH" and a.perf_velocity is not None]
    else:
        rh_vels = [n.velocity for n in notes if n.pitch >= cfg.split_pitch]
        lh_vels = [n.velocity for n in notes if n.pitch < cfg.split_pitch]
    rh_vel_std = float(np.std(rh_vels)) if len(rh_vels) >= 2 else None
    lh_vel_std = float(np.std(lh_vels)) if len(lh_vels) >= 2 else None

    return EvennessMetrics(
        ioi_mean_s=ioi_mean,
        ioi_std_s=ioi_std,
        ioi_cv=ioi_cv,
        worst_window_ioi_cv=worst_ioi_cv,
        velocity_mean=vel_mean,
        velocity_std=vel_std,
        velocity_cv=vel_cv,
        worst_window_velocity_std=worst_vel_std,
        note_count=len(notes),
        ioi_median_s=ioi_median,
        ioi_iqr_s=ioi_iqr,
        ioi_filtered_cv=ioi_filtered_cv,
        worst_window_filtered_ioi_cv=worst_filtered_ioi_cv,
        ioi_pause_count=pause_count,
        rh_velocity_std=rh_vel_std,
        lh_velocity_std=lh_vel_std,
    )


def _compute_balance_from_hands(
    lh_vels: list[int],
    rh_vels: list[int],
    *,
    split_pitch: int,
    source: str,
) -> BalanceMetrics:
    lh_mean = float(np.mean(lh_vels)) if lh_vels else None
    rh_mean = float(np.mean(rh_vels)) if rh_vels else None
    lh_std = float(np.std(lh_vels)) if lh_vels else None
    rh_std = float(np.std(rh_vels)) if rh_vels else None

    if lh_mean is not None and rh_mean is not None:
        diff = lh_mean - rh_mean
        ratio = lh_mean / rh_mean if rh_mean > 0 else None
    else:
        diff = None
        ratio = None

    return BalanceMetrics(
        split_pitch=split_pitch,
        lh_count=len(lh_vels),
        rh_count=len(rh_vels),
        lh_mean_velocity=lh_mean,
        rh_mean_velocity=rh_mean,
        lh_std_velocity=lh_std,
        rh_std_velocity=rh_std,
        lh_minus_rh=diff,
        lh_to_rh_ratio=ratio,
        source=source,
    )


def _compute_balance_metrics(
    notes: list,
    cfg: AnalysisConfig,
    alignment: ScoreAlignment | None = None,
) -> BalanceMetrics:
    if alignment is not None and alignment.has_track_hands:
        lh = [
            a.perf_velocity
            for a in alignment.aligned_notes
            if a.hand == "LH" and a.perf_velocity is not None
        ]
        rh = [
            a.perf_velocity
            for a in alignment.aligned_notes
            if a.hand == "RH" and a.perf_velocity is not None
        ]
        if lh or rh:
            return _compute_balance_from_hands(
                lh, rh, split_pitch=cfg.split_pitch, source="score_tracks"
            )

    lh = [n.velocity for n in notes if n.pitch < cfg.split_pitch]
    rh = [n.velocity for n in notes if n.pitch >= cfg.split_pitch]
    return _compute_balance_from_hands(
        lh, rh, split_pitch=cfg.split_pitch, source="pitch_split"
    )


def _compute_chord_metrics(
    clusters: list[OnsetCluster],
    cfg: AnalysisConfig,
    alignment: ScoreAlignment | None = None,
) -> ChordMetrics:
    chords = [c for c in clusters if c.is_chord]
    if not chords:
        return ChordMetrics(
            chord_count=0,
            tight_count=0,
            acceptable_count=0,
            sloppy_count=0,
            wide_roll_count=0,
            mean_spread_ms=0.0,
            median_spread_ms=0.0,
            max_spread_ms=0.0,
            sloppy_chords=[],
        )

    # Index matched performed onset -> score onset so sequential ornaments aren't flagged as sloppy chords.
    perf_to_score_onset: dict[tuple[int, int], float] = {}
    if alignment is not None:
        for a in alignment.aligned_notes:
            if a.status == "matched" and a.perf_pitch is not None and a.perf_onset_s is not None and a.score_onset_s is not None:
                perf_to_score_onset[(a.perf_pitch, int(round(a.perf_onset_s * 1000.0)))] = a.score_onset_s

    spreads = [c.spread_ms for c in chords]
    tight_count = 0
    acceptable_count = 0
    sloppy_count = 0
    wide_roll_count = 0
    sloppy_chords: list[ChordIssue] = []

    for c in chords:
        # Check if score says these notes were actually sequential (e.g. fast ornament/arpeggio).
        if perf_to_score_onset:
            matched_score_onsets = [
                perf_to_score_onset.get((n.pitch, int(round(n.onset_s * 1000.0))))
                for n in c.notes
            ]
            valid_onsets = [t for t in matched_score_onsets if t is not None]
            if len(valid_onsets) >= 2 and (max(valid_onsets) - min(valid_onsets)) > 0.06:
                continue

        if c.spread_ms > cfg.sloppy_chord_ms and (not c.is_wide_roll or cfg.sloppy_chord_ms >= cfg.wide_roll_ms):
            sloppy_count += 1
            sloppy_chords.append(
                ChordIssue(
                    index=c.index,
                    onset_s=c.onset_s,
                    spread_ms=c.spread_ms,
                    pitches=list(c.pitches),
                )
            )
        elif c.is_wide_roll:
            wide_roll_count += 1
        elif c.spread_ms <= cfg.tight_chord_ms:
            tight_count += 1
        else:
            acceptable_count += 1

    return ChordMetrics(
        chord_count=len(chords),
        tight_count=tight_count,
        acceptable_count=acceptable_count,
        sloppy_count=sloppy_count,
        wide_roll_count=wide_roll_count,
        mean_spread_ms=float(np.mean(spreads)),
        median_spread_ms=float(np.median(spreads)),
        max_spread_ms=float(np.max(spreads)),
        sloppy_chords=sloppy_chords,
    )


def _compute_pedal_metrics(
    parsed: ParsedMidi,
    clusters: list[OnsetCluster],
    cfg: AnalysisConfig,
) -> PedalMetrics:
    total_pedal_s = sum(p.duration_s for p in parsed.pedals)
    coverage_pct = (
        (total_pedal_s / parsed.duration_s) * 100.0 if parsed.duration_s > 0 else 0.0
    )

    bleed_events: list[PedalBleedEvent] = []
    # Small look-back tolerance so notes struck right at pedal press count as the
    # initial harmony held by that pedal interval.
    lookback_s = 0.03

    for pedal in parsed.pedals:
        inside = [
            c
            for c in clusters
            if (pedal.onset_s - lookback_s) <= c.onset_s < pedal.release_s
        ]
        if len(inside) < 2:
            continue

        anchor = inside[0]
        anchor_pcs = {n.pitch % 12 for n in anchor.notes}
        anchor_bass_pitch = min(n.pitch for n in anchor.notes)
        anchor_bass_pc = anchor_bass_pitch % 12
        held_pcs = set(anchor_pcs)

        for cand in inside[1:]:
            overlap_s = pedal.release_s - cand.onset_s
            if overlap_s < cfg.pedal_bleed_min_overlap_s:
                continue
            cand_pcs = {n.pitch % 12 for n in cand.notes}
            cand_bass_pitch = min(n.pitch for n in cand.notes)
            cand_bass_pc = cand_bass_pitch % 12
            new_pcs = sorted(cand_pcs - held_pcs)
            # Distinguish true harmonic bass shifts (e.g. C3->G2 or C3->A2) from broken-chord /
            # Alberti accompaniment figures where upper voices oscillate above the held bass tone.
            is_bass_shift = cand_bass_pc != anchor_bass_pc and cand_bass_pitch <= anchor_bass_pitch + 2
            new_bass_harmony = is_bass_shift and (cand_bass_pc not in held_pcs)
            if is_bass_shift and (len(new_pcs) >= cfg.pedal_bleed_min_new_pcs or (new_bass_harmony and len(new_pcs) >= 1)):
                bleed_events.append(
                    PedalBleedEvent(
                        pedal_onset_s=pedal.onset_s,
                        pedal_release_s=pedal.release_s,
                        change_s=cand.onset_s,
                        overlap_s=overlap_s,
                        prev_bass_pc=anchor_bass_pc,
                        new_bass_pc=cand_bass_pc,
                        new_pitch_classes=new_pcs,
                    )
                )
                # Update anchor to the new harmony so subsequent distinct shifts
                # inside the same long pedal hold are also reported.
                anchor = cand
                anchor_pcs = cand_pcs
                anchor_bass_pitch = cand_bass_pitch
                anchor_bass_pc = cand_bass_pc
                held_pcs = set(cand_pcs)
            else:
                held_pcs.update(cand_pcs)

    total_soft_s = sum(p.duration_s for p in parsed.soft_pedals)
    soft_coverage_pct = (
        (total_soft_s / parsed.duration_s) * 100.0 if parsed.duration_s > 0 else 0.0
    )

    return PedalMetrics(
        pedal_event_count=len(parsed.pedals),
        total_pedal_s=total_pedal_s,
        pedal_coverage_pct=coverage_pct,
        bleed_events=bleed_events,
        soft_pedal_event_count=len(parsed.soft_pedals),
        total_soft_pedal_s=total_soft_s,
        soft_pedal_coverage_pct=soft_coverage_pct,
        sostenuto_event_count=len(parsed.sostenuto_pedals),
    )


def _compute_score_summary(
    alignment: ScoreAlignment,
    score: ReferenceScore,
    cfg: AnalysisConfig,
) -> ScoreSummary:
    w = cfg.problem_weights
    by_bar: dict[int, list] = defaultdict(list)
    for note in alignment.aligned_notes:
        by_bar[note.measure].append(note)

    # Interpolate performed time at measure bounds from warp path for bar BPM.
    warp_r = np.array([p[0] for p in alignment.warp_path], dtype=float) if alignment.warp_path else None
    warp_p = np.array([p[1] for p in alignment.warp_path], dtype=float) if alignment.warp_path else None

    # Compute true performed BPM per bar directly from musical quarter-beats in each
    # measure (independent of any baked-in tempo changes inside the reference MIDI).
    bar_bpms: dict[int, float] = {}
    for m_num, s0, s1 in alignment.measure_bounds_s:
        ref_dur = s1 - s0
        if ref_dur > 0.05 and warp_r is not None and warp_p is not None and warp_r.size >= 2:
            cov_s0 = max(s0, float(warp_r[0]))
            cov_s1 = min(s1, float(warp_r[-1]))
            cov_ref_dur = cov_s1 - cov_s0
            # Only compute bar BPM when at least half of the measure was actually played.
            if cov_ref_dur >= 0.5 * ref_dur and cov_ref_dur > 0.05:
                p0 = float(np.interp(cov_s0, warp_r, warp_p))
                p1 = float(np.interp(cov_s1, warp_r, warp_p))
                perf_dur = p1 - p0
                if perf_dur > 0.05:
                    qbeats = score.measure_quarter_beats.get(m_num)
                    if qbeats is not None and qbeats > 0:
                        cov_qbeats = qbeats * (cov_ref_dur / ref_dur)
                        bar_bpms[m_num] = (cov_qbeats / perf_dur) * 60.0
                    else:
                        bar_bpms[m_num] = score.baseline_bpm * (cov_ref_dur / perf_dur)

    # Per-bar score-notated BPM so intentional score tempo changes (e.g. 120->60->120)
    # are never misclassified as rush/drag when target_bpm is None.
    score_bar_bpms: dict[int, float] = {}
    for m_num, s0, s1 in score.measure_bounds_s:
        ref_dur = s1 - s0
        if ref_dur > 0.05:
            qbeats = score.measure_quarter_beats.get(m_num)
            if qbeats is not None and qbeats > 0:
                score_bar_bpms[m_num] = (qbeats / ref_dur) * 60.0
            else:
                score_bar_bpms[m_num] = score.baseline_bpm

    pace_scale = 1.0
    use_score_tempo_map = False
    if cfg.target_bpm is None and bar_bpms:
        ratios = [
            bar_bpms[m] / score_bar_bpms[m]
            for m in bar_bpms
            if m in score_bar_bpms and score_bar_bpms[m] > 0
        ]
        bpms_vals = list(bar_bpms.values())
        if len(ratios) >= 2 and np.mean(ratios) > 0 and np.mean(bpms_vals) > 0:
            ratio_cv = float(np.std(ratios) / np.mean(ratios))
            bpm_cv = float(np.std(bpms_vals) / np.mean(bpms_vals))
            if ratio_cv < bpm_cv:
                use_score_tempo_map = True
                pace_scale = float(np.median(ratios))

    if cfg.target_bpm is not None:
        fallback_ref_bpm = float(cfg.target_bpm)
    elif bar_bpms:
        fallback_ref_bpm = float(np.median(list(bar_bpms.values())))
    else:
        fallback_ref_bpm = (
            score.baseline_bpm / alignment.tempo_ratio
            if alignment.tempo_ratio > 1e-3
            else score.baseline_bpm
        )

    bar_stats: list[BarStats] = []
    for m_num, _s0, _s1 in alignment.measure_bounds_s:
        items = by_bar.get(m_num, [])
        matched = [a for a in items if a.status == "matched"]
        wrong = [a for a in items if a.status == "wrong"]
        missed = [a for a in items if a.status == "missed"]
        extra = [a for a in items if a.status == "extra"]

        bar_bpm = bar_bpms.get(m_num)
        if cfg.target_bpm is not None:
            ref_pace_bpm = float(cfg.target_bpm)
        elif use_score_tempo_map and m_num in score_bar_bpms and score_bar_bpms[m_num] > 0:
            ref_pace_bpm = score_bar_bpms[m_num] * pace_scale
        else:
            ref_pace_bpm = fallback_ref_bpm
        bpm_delta_pct = (
            ((bar_bpm - ref_pace_bpm) / ref_pace_bpm) * 100.0
            if bar_bpm is not None and ref_pace_bpm > 0
            else None
        )

        abs_offsets = [abs(a.timing_offset_ms) for a in matched if a.timing_offset_ms is not None]
        mean_abs_timing_ms = float(np.mean(abs_offsets)) if abs_offsets else None

        global_drifts = [a.global_drift_ms for a in matched if a.global_drift_ms is not None]
        mean_global_drift_ms = float(np.mean(global_drifts)) if global_drifts else None

        # Evaluate per-hand velocity std when both hands are present (using track hands
        # when available, or split_pitch fallback) so expressive voicing isn't penalized.
        rh_pvels = [
            a.perf_velocity
            for a in items
            if a.perf_velocity is not None
            and (a.hand == "RH" or (a.hand is None and a.perf_pitch is not None and a.perf_pitch >= cfg.split_pitch))
        ]
        lh_pvels = [
            a.perf_velocity
            for a in items
            if a.perf_velocity is not None
            and (a.hand == "LH" or (a.hand is None and a.perf_pitch is not None and a.perf_pitch < cfg.split_pitch))
        ]
        played_vels = [a.perf_velocity for a in items if a.perf_velocity is not None]
        if len(rh_pvels) >= 2 and len(lh_pvels) >= 2:
            vel_std: float | None = max(float(np.std(rh_pvels)), float(np.std(lh_pvels)))
        elif len(played_vels) >= 2:
            vel_std = float(np.std(played_vels))
        else:
            vel_std = None

        score_val = 0.0
        reasons: list[str] = []

        if wrong:
            score_val += len(wrong) * w.wrong_note
            examples = ", ".join(
                f"{pitch_name(a.score_pitch)}->{pitch_name(a.perf_pitch)}"
                for a in wrong[:3]
                if a.score_pitch is not None and a.perf_pitch is not None
            )
            reasons.append(f"{len(wrong)} wrong ({examples})")

        if missed:
            score_val += len(missed) * w.missed_note
            examples = ", ".join(
                pitch_name(a.score_pitch)
                for a in missed[:3]
                if a.score_pitch is not None
            )
            reasons.append(f"{len(missed)} missed ({examples})")

        if extra:
            score_val += len(extra) * w.extra_note
            examples = ", ".join(
                pitch_name(a.perf_pitch)
                for a in extra[:3]
                if a.perf_pitch is not None
            )
            reasons.append(f"{len(extra)} extra ({examples})" if examples else f"{len(extra)} extra")

        if bpm_delta_pct is not None and abs(bpm_delta_pct) > w.timing_deadband_pct:
            excess_pct = abs(bpm_delta_pct) - w.timing_deadband_pct
            score_val += (excess_pct / 10.0) * w.timing_per_10pct
            direction = "rushed" if bpm_delta_pct > 0 else "dragged"
            reasons.append(f"{direction} {bpm_delta_pct:+.1f}%")

        if mean_abs_timing_ms is not None and mean_abs_timing_ms > w.timing_offset_deadband_ms:
            excess_ms = mean_abs_timing_ms - w.timing_offset_deadband_ms
            score_val += (excess_ms / 25.0) * w.timing_offset_per_25ms
            reasons.append(f"local timing offset {mean_abs_timing_ms:.0f} ms")

        if vel_std is not None and vel_std > w.evenness_deadband_vel_std:
            excess_std = vel_std - w.evenness_deadband_vel_std
            score_val += (excess_std / 5.0) * w.evenness_per_5_vel_std
            reasons.append(f"velocity std {vel_std:.1f}")

        bar_stats.append(
            BarStats(
                measure=m_num,
                matched_count=len(matched),
                wrong_count=len(wrong),
                missed_count=len(missed),
                extra_count=len(extra),
                bar_bpm=bar_bpm,
                bpm_delta_pct=bpm_delta_pct,
                mean_abs_timing_ms=mean_abs_timing_ms,
                velocity_std=vel_std,
                problem_score=round(score_val, 3),
                reasons=reasons,
                mean_global_drift_ms=mean_global_drift_ms,
            )
        )

    problem_bars = sorted(
        [b for b in bar_stats if b.problem_score > 0],
        key=lambda b: (-b.problem_score, b.measure),
    )

    return ScoreSummary(
        reference_path=alignment.reference_path,
        has_track_hands=alignment.has_track_hands,
        measure_count=alignment.measure_count,
        matched_count=alignment.matched_count,
        wrong_count=alignment.wrong_count,
        extra_count=alignment.extra_count,
        missed_count=alignment.missed_count,
        accuracy_pct=alignment.accuracy_pct,
        tempo_ratio=alignment.tempo_ratio,
        mean_abs_timing_ms=alignment.mean_abs_timing_ms,
        bar_stats=bar_stats,
        problem_bars=problem_bars,
        is_excerpt=alignment.is_excerpt,
        total_score_measures=alignment.total_score_measures,
        aligned_measure_range=alignment.aligned_measure_range,
        measure_bounds_s=list(alignment.measure_bounds_s),
        aligned_notes=list(alignment.aligned_notes),
        mean_abs_global_drift_ms=alignment.mean_abs_global_drift_ms,
        warp_path=list(alignment.warp_path),
    )


def _build_observations(
    tempo: TempoMetrics,
    evenness: EvennessMetrics,
    balance: BalanceMetrics,
    chords: ChordMetrics,
    pedal: PedalMetrics,
    cfg: AnalysisConfig,
    score_summary: ScoreSummary | None = None,
) -> list[str]:
    obs: list[str] = []

    if score_summary is not None and score_summary.problem_bars:
        for rank, top in enumerate(score_summary.problem_bars[:3]):
            label = "Top problem bar" if rank == 0 else f"Problem bar #{rank + 1}"
            obs.append(
                f"{label}: m.{top.measure} (score {top.problem_score:.2f}: "
                f"{'; '.join(top.reasons)})"
            )

    # Suppress score-free fixed-subdivision IOI rush/evenness alerts when score-aligned
    # (mixed rhythms and trills produce false alarms without score context).
    if score_summary is None:
        for win in tempo.deviation_windows:
            sign = "+" if win.delta_pct >= 0 else ""
            obs.append(
                f"Tempo {win.kind}: {win.bpm:.1f} BPM ({sign}{win.delta_pct:.1f}% vs "
                f"{tempo.baseline_bpm:.1f} BPM {tempo.baseline_source}) at "
                f"{win.start_s:.2f}s-{win.end_s:.2f}s"
            )

    has_per_hand_vel = evenness.rh_velocity_std is not None and evenness.lh_velocity_std is not None
    vel_check = (
        max(evenness.rh_velocity_std, evenness.lh_velocity_std)
        if has_per_hand_vel and evenness.rh_velocity_std is not None and evenness.lh_velocity_std is not None
        else evenness.worst_window_velocity_std
    )
    if vel_check >= cfg.velocity_evenness_threshold_std:
        if has_per_hand_vel:
            obs.append(
                f"Velocity unevenness: std {evenness.velocity_std:.1f} overall "
                f"(RH {evenness.rh_velocity_std:.1f}, LH {evenness.lh_velocity_std:.1f}, "
                f"threshold {cfg.velocity_evenness_threshold_std:.1f})"
            )
        else:
            obs.append(
                f"Velocity unevenness: std {evenness.velocity_std:.1f} overall "
                f"(worst window {evenness.worst_window_velocity_std:.1f}, "
                f"threshold {cfg.velocity_evenness_threshold_std:.1f})"
            )

    if score_summary is None and evenness.worst_window_filtered_ioi_cv >= cfg.ioi_evenness_threshold_cv:
        pause_note = (
            f" (excl. {evenness.ioi_pause_count} pauses; raw CV {evenness.ioi_cv * 100:.1f}%)"
            if evenness.ioi_pause_count > 0
            else ""
        )
        obs.append(
            f"Timing unevenness: IOI CV {evenness.ioi_filtered_cv * 100:.1f}%{pause_note}, "
            f"worst window {evenness.worst_window_filtered_ioi_cv * 100:.1f}% "
            f"(threshold {cfg.ioi_evenness_threshold_cv * 100:.1f}%)"
        )

    if balance.lh_minus_rh is not None and abs(balance.lh_minus_rh) >= cfg.imbalance_threshold_diff:
        heavier = "LH" if balance.lh_minus_rh > 0 else "RH"
        src = "score tracks" if balance.source == "score_tracks" else f"split MIDI {balance.split_pitch}"
        obs.append(
            f"Hand balance ({heavier} heavier): LH {balance.lh_mean_velocity:.1f} vs "
            f"RH {balance.rh_mean_velocity:.1f} (diff {balance.lh_minus_rh:+.1f} vel, {src})"
        )

    for chord in chords.sloppy_chords:
        obs.append(
            f"Sloppy chord at {chord.onset_s:.2f}s: {chord.spread_ms:.1f} ms spread "
            f"(pitches {chord.pitches})"
        )

    for bleed in pedal.bleed_events:
        obs.append(
            f"Pedal bleed at {bleed.change_s:.2f}s: held {bleed.overlap_s:.2f}s past "
            f"bass shift pc {bleed.prev_bass_pc}->{bleed.new_bass_pc} "
            f"(new pcs {bleed.new_pitch_classes})"
        )

    return obs


@dataclass(frozen=True, slots=True)
class BarTempoSummary:
    """Headline tempo stats derived from score-aligned per-bar BPMs."""

    baseline_bpm: float
    baseline_source: str  # "target" or "median bar"
    median_bpm: float
    min_bpm: float
    max_bpm: float
    max_rush_pct: float
    max_drag_pct: float
    bar_count: int


def summarize_bar_tempo(report: AnalysisReport) -> BarTempoSummary | None:
    """Return bar-aligned headline tempo stats when ``score_alignment`` has bar BPMs."""
    sa = report.score_alignment
    if sa is None:
        return None
    bpms = [b.bar_bpm for b in sa.bar_stats if b.bar_bpm is not None]
    if not bpms:
        return None

    median_bpm = float(np.median(bpms))
    if report.config.target_bpm is not None:
        baseline_bpm = float(report.config.target_bpm)
        baseline_source = "target"
    else:
        baseline_bpm = median_bpm
        baseline_source = "median bar"

    deltas = (
        [((bpm - baseline_bpm) / baseline_bpm) * 100.0 for bpm in bpms]
        if baseline_bpm > 0
        else [0.0]
    )
    return BarTempoSummary(
        baseline_bpm=baseline_bpm,
        baseline_source=baseline_source,
        median_bpm=median_bpm,
        min_bpm=min(bpms),
        max_bpm=max(bpms),
        max_rush_pct=max(0.0, max(deltas)),
        max_drag_pct=min(0.0, min(deltas)),
        bar_count=len(bpms),
    )


def analyze_midi(
    parsed: ParsedMidi,
    config: AnalysisConfig | None = None,
    *,
    score: ReferenceScore | None = None,
    excerpt: bool | str = "auto",
) -> AnalysisReport:
    """Run the score-free (Phase 1) and optional score-aligned (Phase 2) pipeline."""
    cfg = config or AnalysisConfig()
    clusters = cluster_onsets(
        parsed.notes,
        tolerance_ms=cfg.onset_tolerance_ms,
        max_span_ms=cfg.max_cluster_span_ms,
        wide_roll_ms=cfg.wide_roll_ms,
    )

    alignment: ScoreAlignment | None = None
    score_summary: ScoreSummary | None = None
    if score is not None:
        alignment = align_to_score(parsed, score, cfg.dtw, excerpt=excerpt)
        score_summary = _compute_score_summary(alignment, score, cfg)

    tempo = _compute_tempo_metrics(clusters, cfg)
    evenness = _compute_evenness_metrics(clusters, parsed.notes, cfg, alignment=alignment)
    balance = _compute_balance_metrics(parsed.notes, cfg, alignment=alignment)
    chords = _compute_chord_metrics(clusters, cfg, alignment=alignment)
    pedal = _compute_pedal_metrics(parsed, clusters, cfg)
    observations = _build_observations(
        tempo, evenness, balance, chords, pedal, cfg, score_summary=score_summary
    )

    return AnalysisReport(
        path=parsed.path,
        duration_s=parsed.duration_s,
        note_count=len(parsed.notes),
        cluster_count=len(clusters),
        dangling_notes=parsed.dangling_notes,
        dangling_pedals=parsed.dangling_pedals,
        config=cfg,
        tempo=tempo,
        evenness=evenness,
        balance=balance,
        chords=chords,
        pedal=pedal,
        observations=observations,
        score_alignment=score_summary,
    )
