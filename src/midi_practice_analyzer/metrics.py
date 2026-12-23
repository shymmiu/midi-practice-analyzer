"""Score-free practice metrics for Phase 1.

Measures raw quantitative indicators alongside configurable thresholds rather
than issuing rigid pass/fail grades.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from .align import OnsetCluster, cluster_onsets, compute_iois, compute_local_bpm
from .parser import ParsedMidi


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
    pedal_bleed_min_overlap_s: float = 0.10
    pedal_bleed_min_new_pcs: int = 2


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
) -> EvennessMetrics:
    iois = np.asarray([i for i in compute_iois(clusters) if i > 1e-6], dtype=float)
    if iois.size > 0:
        ioi_mean = float(np.mean(iois))
        ioi_std = float(np.std(iois))
        ioi_cv = ioi_std / ioi_mean if ioi_mean > 0 else 0.0
        w = max(2, min(cfg.evenness_window_notes, iois.size))
        worst_ioi_cv = max(
            float(np.std(iois[i : i + w]) / np.mean(iois[i : i + w]))
            for i in range(iois.size - w + 1)
            if np.mean(iois[i : i + w]) > 0
        ) if iois.size >= 2 else ioi_cv
    else:
        ioi_mean = ioi_std = ioi_cv = worst_ioi_cv = 0.0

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
    )


def _compute_balance_metrics(notes: list, cfg: AnalysisConfig) -> BalanceMetrics:
    lh = [n.velocity for n in notes if n.pitch < cfg.split_pitch]
    rh = [n.velocity for n in notes if n.pitch >= cfg.split_pitch]

    lh_mean = float(np.mean(lh)) if lh else None
    rh_mean = float(np.mean(rh)) if rh else None
    lh_std = float(np.std(lh)) if lh else None
    rh_std = float(np.std(rh)) if rh else None

    if lh_mean is not None and rh_mean is not None:
        diff = lh_mean - rh_mean
        ratio = lh_mean / rh_mean if rh_mean > 0 else None
    else:
        diff = None
        ratio = None

    return BalanceMetrics(
        split_pitch=cfg.split_pitch,
        lh_count=len(lh),
        rh_count=len(rh),
        lh_mean_velocity=lh_mean,
        rh_mean_velocity=rh_mean,
        lh_std_velocity=lh_std,
        rh_std_velocity=rh_std,
        lh_minus_rh=diff,
        lh_to_rh_ratio=ratio,
    )


def _compute_chord_metrics(
    clusters: list[OnsetCluster],
    cfg: AnalysisConfig,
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

    spreads = [c.spread_ms for c in chords]
    tight_count = 0
    acceptable_count = 0
    sloppy_count = 0
    wide_roll_count = 0
    sloppy_chords: list[ChordIssue] = []

    for c in chords:
        if c.is_wide_roll:
            wide_roll_count += 1
        elif c.spread_ms > cfg.sloppy_chord_ms:
            sloppy_count += 1
            sloppy_chords.append(
                ChordIssue(
                    index=c.index,
                    onset_s=c.onset_s,
                    spread_ms=c.spread_ms,
                    pitches=list(c.pitches),
                )
            )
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
        anchor_bass_pc = min(anchor.notes, key=lambda n: n.pitch).pitch % 12

        for cand in inside[1:]:
            overlap_s = pedal.release_s - cand.onset_s
            if overlap_s < cfg.pedal_bleed_min_overlap_s:
                continue
            cand_pcs = {n.pitch % 12 for n in cand.notes}
            cand_bass_pc = min(cand.notes, key=lambda n: n.pitch).pitch % 12
            new_pcs = sorted(cand_pcs - anchor_pcs)
            if cand_bass_pc != anchor_bass_pc and len(new_pcs) >= cfg.pedal_bleed_min_new_pcs:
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
                anchor_bass_pc = cand_bass_pc

    return PedalMetrics(
        pedal_event_count=len(parsed.pedals),
        total_pedal_s=total_pedal_s,
        pedal_coverage_pct=coverage_pct,
        bleed_events=bleed_events,
    )


def _build_observations(
    tempo: TempoMetrics,
    evenness: EvennessMetrics,
    balance: BalanceMetrics,
    chords: ChordMetrics,
    pedal: PedalMetrics,
    cfg: AnalysisConfig,
) -> list[str]:
    obs: list[str] = []

    for win in tempo.deviation_windows:
        sign = "+" if win.delta_pct >= 0 else ""
        obs.append(
            f"Tempo {win.kind}: {win.bpm:.1f} BPM ({sign}{win.delta_pct:.1f}% vs "
            f"{tempo.baseline_bpm:.1f} BPM {tempo.baseline_source}) at "
            f"{win.start_s:.2f}s-{win.end_s:.2f}s"
        )

    if evenness.worst_window_velocity_std >= cfg.velocity_evenness_threshold_std:
        obs.append(
            f"Velocity unevenness: std {evenness.velocity_std:.1f} overall "
            f"(worst window {evenness.worst_window_velocity_std:.1f}, "
            f"threshold {cfg.velocity_evenness_threshold_std:.1f})"
        )

    if evenness.worst_window_ioi_cv >= cfg.ioi_evenness_threshold_cv:
        obs.append(
            f"Timing unevenness: IOI CV {evenness.ioi_cv * 100:.1f}% overall "
            f"(worst window {evenness.worst_window_ioi_cv * 100:.1f}%, "
            f"threshold {cfg.ioi_evenness_threshold_cv * 100:.1f}%)"
        )

    if balance.lh_minus_rh is not None and abs(balance.lh_minus_rh) >= cfg.imbalance_threshold_diff:
        heavier = "LH" if balance.lh_minus_rh > 0 else "RH"
        obs.append(
            f"Hand balance ({heavier} heavier): LH {balance.lh_mean_velocity:.1f} vs "
            f"RH {balance.rh_mean_velocity:.1f} (diff {balance.lh_minus_rh:+.1f} vel, "
            f"split MIDI {balance.split_pitch})"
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


def analyze_midi(
    parsed: ParsedMidi,
    config: AnalysisConfig | None = None,
) -> AnalysisReport:
    """Run the full Phase 1 score-free analysis pipeline on a ``ParsedMidi``."""
    cfg = config or AnalysisConfig()
    clusters = cluster_onsets(
        parsed.notes,
        tolerance_ms=cfg.onset_tolerance_ms,
        max_span_ms=cfg.max_cluster_span_ms,
        wide_roll_ms=cfg.wide_roll_ms,
    )

    tempo = _compute_tempo_metrics(clusters, cfg)
    evenness = _compute_evenness_metrics(clusters, parsed.notes, cfg)
    balance = _compute_balance_metrics(parsed.notes, cfg)
    chords = _compute_chord_metrics(clusters, cfg)
    pedal = _compute_pedal_metrics(parsed, clusters, cfg)
    observations = _build_observations(tempo, evenness, balance, chords, pedal, cfg)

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
    )
