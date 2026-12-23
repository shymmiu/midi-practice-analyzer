"""Self-contained HTML/SVG visual practice report generator (zero extra deps).

Generates a single inspectable HTML file containing:
1. Summary KPI cards (accuracy, tempo, evenness, hand balance, pedal).
2. Inline SVG Piano-Roll Diff overlay (reference ghost vs. played notes colour-coded
   on-time / early / late / wrong / missed / extra, or LH/RH velocity in score-free mode)
   plus sustain pedal (CC 64) lane.
3. Inline SVG BPM-by-bar (or sliding-window local BPM) plot with target/baseline band.
4. Per-bar problem heatmap tiles and detailed bar breakdown table.
"""

from __future__ import annotations

from html import escape
from pathlib import Path

from .align import ReferenceScore, cluster_onsets, compute_local_bpm, pitch_name
from .metrics import AnalysisReport, BarStats, summarize_bar_tempo
from .parser import ParsedMidi

_BLACK_PCS = frozenset({1, 3, 6, 8, 10})


def _fmt_opt(val: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    return "n/a" if val is None else f"{format(val, fmt)}{suffix}"


def _heat_color(score: float, max_score: float) -> tuple[str, str]:
    """Return ``(bg_css, border_css)`` for a problem-bar heatmap tile."""
    if score <= 0.0:
        return ("rgba(52, 211, 153, 0.14)", "rgba(52, 211, 153, 0.45)")
    ratio = min(1.0, score / max(max_score, 6.0))
    if ratio < 0.35:
        return ("rgba(251, 191, 36, 0.16)", "rgba(251, 191, 36, 0.55)")
    if ratio < 0.70:
        return ("rgba(251, 146, 60, 0.22)", "rgba(251, 146, 60, 0.65)")
    return ("rgba(248, 113, 113, 0.26)", "rgba(248, 113, 113, 0.75)")


def _render_score_aligned_piano_roll(
    report: AnalysisReport,
    score: ReferenceScore | None,
) -> str:
    """Render an inline SVG piano-roll diff aligned to the reference measure grid."""
    sa = report.score_alignment
    assert sa is not None

    notes = sa.aligned_notes
    bounds = sa.measure_bounds_s
    if not notes or not bounds:
        return '<p class="empty">No aligned notes available for piano-roll diff.</p>'

    pitches = [
        p
        for a in notes
        for p in (a.score_pitch, a.perf_pitch)
        if p is not None
    ]
    p_min = max(21, min(pitches) - 2)
    p_max = min(108, max(pitches) + 2)
    n_rows = max(12, p_max - p_min + 1)

    t_start = bounds[0][1]
    t_end = max(bounds[-1][2], t_start + 1.0)
    total_dur = max(0.5, t_end - t_start)

    # Size generously per measure so dense 32nd-note passages stay crystal clear.
    left_pad = 54
    right_pad = 24
    top_pad = 28
    row_h = 11 if n_rows <= 36 else 9
    roll_h = n_rows * row_h
    bottom_pad = 22
    plot_w = max(860, len(bounds) * 210)
    svg_w = left_pad + plot_w + right_pad
    svg_h = top_pad + roll_h + bottom_pad

    def x_of(t_s: float) -> float:
        return left_pad + ((t_s - t_start) / total_dur) * plot_w

    def y_of(pitch: int) -> float:
        return top_pad + (p_max - pitch) * row_h

    # Build duration lookup from ReferenceScore if supplied.
    ref_dur_lookup: dict[tuple[int, float], float] = {}
    if score is not None:
        for sn in score.notes:
            ref_dur_lookup[(sn.pitch, round(sn.onset_s, 3))] = sn.duration_s

    avg_step_s = total_dur / max(1, len(notes))
    default_dur_s = max(0.06, min(0.35, avg_step_s * 0.85))

    parts: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'class="roll-svg" xmlns="http://www.w3.org/2000/svg">'
    ]

    # Pitch row stripes (subtle dark bands for black keys, C-octave lines + labels).
    for p in range(p_min, p_max + 1):
        y = y_of(p)
        fill = "#111824" if (p % 12) in _BLACK_PCS else "#151d2b"
        parts.append(
            f'<rect x="{left_pad}" y="{y:.1f}" width="{plot_w}" height="{row_h}" fill="{fill}"/>'
        )
        if p % 12 == 0:
            parts.append(
                f'<line x1="{left_pad}" y1="{y + row_h:.1f}" x2="{left_pad + plot_w}" '
                f'y2="{y + row_h:.1f}" stroke="#2a374c" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{left_pad - 6}" y="{y + row_h - 2:.1f}" text-anchor="end" '
                f'class="axis-lbl">{pitch_name(p)}</text>'
            )
        elif p == p_min or p == p_max:
            parts.append(
                f'<text x="{left_pad - 6}" y="{y + row_h - 2:.1f}" text-anchor="end" '
                f'class="axis-lbl">{pitch_name(p)}</text>'
            )

    # Measure gridlines & top bar labels.
    for m_num, s0, s1 in bounds:
        x0 = x_of(s0)
        x1 = x_of(s1)
        parts.append(
            f'<line x1="{x0:.1f}" y1="{top_pad}" x2="{x0:.1f}" y2="{top_pad + roll_h}" '
            f'stroke="#33455e" stroke-width="1.2"/>'
        )
        parts.append(
            f'<text x="{x0 + 5:.1f}" y="{top_pad - 9}" class="bar-lbl">m.{m_num}</text>'
        )
        # Subtle mid-bar guide
        xm = 0.5 * (x0 + x1)
        parts.append(
            f'<line x1="{xm:.1f}" y1="{top_pad}" x2="{xm:.1f}" y2="{top_pad + roll_h}" '
            f'stroke="#1f2a3c" stroke-width="1" stroke-dasharray="3,4"/>'
        )
    parts.append(
        f'<line x1="{x_of(t_end):.1f}" y1="{top_pad}" x2="{x_of(t_end):.1f}" '
        f'y2="{top_pad + roll_h}" stroke="#33455e" stroke-width="1.2"/>'
    )

    # Layer 1: Reference score ghost bars.
    for a in notes:
        if a.score_pitch is None or a.score_onset_s is None:
            continue
        dur = ref_dur_lookup.get((a.score_pitch, round(a.score_onset_s, 3)), default_dur_s)
        x = x_of(a.score_onset_s)
        w = max(5.0, ((dur / total_dur) * plot_w) - 1.5)
        y = y_of(a.score_pitch) + 1.0
        h = max(4.0, row_h - 2.0)
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
            f'fill="rgba(148,163,184,0.16)" stroke="rgba(148,163,184,0.45)" stroke-width="0.9"/>'
        )

    # Layer 2: Played / missed / wrong / extra overlay bars with hover tooltips.
    # For extra notes without a score_onset_s, map via measure + beat inside bounds.
    bounds_map = {m: (s0, s1) for m, s0, s1 in bounds}

    def _approx_time_for_extra(measure: int, beat: float) -> float:
        s0, s1 = bounds_map.get(measure, (t_start, t_end))
        frac = max(0.0, min(0.95, (beat - 1.0) / 4.0))
        return s0 + frac * (s1 - s0)

    for a in notes:
        if a.status == "matched" and a.score_pitch is not None and a.score_onset_s is not None:
            dur = ref_dur_lookup.get((a.score_pitch, round(a.score_onset_s, 3)), default_dur_s)
            off_ms = a.timing_offset_ms or 0.0
            # Visually nudge early/late notes subtly while keeping bars readable.
            visual_shift_s = max(-0.08, min(0.08, (off_ms / 1000.0) * 0.25))
            x = x_of(a.score_onset_s + visual_shift_s)
            w = max(5.0, ((dur / total_dur) * plot_w) - 1.5)
            y = y_of(a.score_pitch) + 1.5
            h = max(4.0, row_h - 3.0)
            if abs(off_ms) <= 45.0:
                fill, stroke, tag = "#34d399", "#a7f3d0", "on time"
            elif off_ms < 0:
                fill, stroke, tag = "#38bdf8", "#bae6fd", "early"
            else:
                fill, stroke, tag = "#fbbf24", "#fde68a", "late"
            drift_str = (
                f" · global drift {a.global_drift_ms:+.0f} ms"
                if a.global_drift_ms is not None
                else ""
            )
            tip = (
                f"Matched ({tag}) · {pitch_name(a.score_pitch)} · m.{a.measure} b.{a.beat:.2f} · "
                f"vel {a.perf_velocity} · local offset {off_ms:+.0f} ms{drift_str}"
            )
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
                f'fill="{fill}" fill-opacity="0.88" stroke="{stroke}" stroke-width="0.8">'
                f'<title>{escape(tip)}</title></rect>'
            )

        elif a.status == "wrong" and a.score_pitch is not None and a.perf_pitch is not None and a.score_onset_s is not None:
            dur = ref_dur_lookup.get((a.score_pitch, round(a.score_onset_s, 3)), default_dur_s)
            x = x_of(a.score_onset_s)
            w = max(6.0, ((dur / total_dur) * plot_w) - 1.5)
            y_exp = y_of(a.score_pitch) + row_h / 2.0
            y_play = y_of(a.perf_pitch) + 1.2
            h = max(4.0, row_h - 2.4)
            # Dashed connector from expected score pitch to played wrong pitch.
            parts.append(
                f'<line x1="{x + w / 2:.1f}" y1="{y_exp:.1f}" x2="{x + w / 2:.1f}" '
                f'y2="{y_play + h / 2:.1f}" stroke="#f87171" stroke-width="1.3" stroke-dasharray="2,2"/>'
            )
            tip = (
                f"WRONG PITCH · expected {pitch_name(a.score_pitch)}, played {pitch_name(a.perf_pitch)} · "
                f"m.{a.measure} b.{a.beat:.2f} · vel {a.perf_velocity}"
            )
            parts.append(
                f'<rect x="{x:.1f}" y="{y_play:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
                f'fill="#ef4444" stroke="#fecaca" stroke-width="1.1">'
                f'<title>{escape(tip)}</title></rect>'
            )

        elif a.status == "missed" and a.score_pitch is not None and a.score_onset_s is not None:
            dur = ref_dur_lookup.get((a.score_pitch, round(a.score_onset_s, 3)), default_dur_s)
            x = x_of(a.score_onset_s)
            w = max(6.0, ((dur / total_dur) * plot_w) - 1.5)
            y = y_of(a.score_pitch) + 1.2
            h = max(4.0, row_h - 2.4)
            tip = f"MISSED · {pitch_name(a.score_pitch)} · m.{a.measure} b.{a.beat:.2f}"
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
                f'fill="rgba(251,113,133,0.22)" stroke="#fb7185" stroke-width="1.3" stroke-dasharray="3,2">'
                f'<title>{escape(tip)}</title></rect>'
            )

        elif a.status == "extra" and a.perf_pitch is not None:
            t_ex = _approx_time_for_extra(a.measure, a.beat)
            x = x_of(t_ex)
            w = max(6.0, (default_dur_s / total_dur) * plot_w)
            y = y_of(a.perf_pitch) + 1.2
            h = max(4.0, row_h - 2.4)
            tip = f"EXTRA · {pitch_name(a.perf_pitch)} · near m.{a.measure} b.{a.beat:.2f} · vel {a.perf_velocity}"
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
                f'fill="#c084fc" fill-opacity="0.88" stroke="#f3e8ff" stroke-width="0.9">'
                f'<title>{escape(tip)}</title></rect>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_score_free_piano_roll(parsed: ParsedMidi, report: AnalysisReport) -> str:
    """Render an inline SVG piano-roll + sustain pedal lane for score-free takes."""
    if not parsed.notes:
        return '<p class="empty">No notes in recording.</p>'

    pitches = [n.pitch for n in parsed.notes]
    p_min = max(21, min(pitches) - 2)
    p_max = min(108, max(pitches) + 2)
    n_rows = max(12, p_max - p_min + 1)

    t_start = max(0.0, parsed.notes[0].onset_s - 0.1)
    t_end = max(parsed.duration_s, t_start + 1.0)
    total_dur = max(0.5, t_end - t_start)

    left_pad = 54
    right_pad = 24
    top_pad = 26
    row_h = 11 if n_rows <= 36 else 9
    roll_h = n_rows * row_h
    pedal_h = 20
    bottom_pad = 24
    plot_w = max(860, int(total_dur * 70))
    svg_w = left_pad + plot_w + right_pad
    svg_h = top_pad + roll_h + pedal_h + bottom_pad

    def x_of(t_s: float) -> float:
        return left_pad + ((t_s - t_start) / total_dur) * plot_w

    def y_of(pitch: int) -> float:
        return top_pad + (p_max - pitch) * row_h

    parts: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" width="{svg_w}" height="{svg_h}" '
        f'class="roll-svg" xmlns="http://www.w3.org/2000/svg">'
    ]

    for p in range(p_min, p_max + 1):
        y = y_of(p)
        fill = "#111824" if (p % 12) in _BLACK_PCS else "#151d2b"
        parts.append(
            f'<rect x="{left_pad}" y="{y:.1f}" width="{plot_w}" height="{row_h}" fill="{fill}"/>'
        )
        if p % 12 == 0 or p in (p_min, p_max):
            parts.append(
                f'<text x="{left_pad - 6}" y="{y + row_h - 2:.1f}" text-anchor="end" '
                f'class="axis-lbl">{pitch_name(p)}</text>'
            )

    # Time gridlines every 2 seconds (or 1s for short clips).
    step_s = 1.0 if total_dur <= 15.0 else 2.0
    t_tick = float(int(t_start))
    while t_tick <= t_end:
        if t_tick >= t_start:
            xt = x_of(t_tick)
            parts.append(
                f'<line x1="{xt:.1f}" y1="{top_pad}" x2="{xt:.1f}" y2="{top_pad + roll_h}" '
                f'stroke="#233044" stroke-width="1"/>'
            )
            parts.append(
                f'<text x="{xt + 3:.1f}" y="{top_pad - 8}" class="axis-lbl">{t_tick:.0f}s</text>'
            )
        t_tick += step_s

    split_pitch = report.config.split_pitch
    for n in parsed.notes:
        x = x_of(n.onset_s)
        w = max(4.0, (n.duration_s / total_dur) * plot_w)
        y = y_of(n.pitch) + 1.2
        h = max(4.0, row_h - 2.4)
        is_lh = n.pitch < split_pitch
        alpha = max(0.35, min(0.98, n.velocity / 110.0))
        fill = "#38bdf8" if is_lh else "#fb923c"
        tip = (
            f"{pitch_name(n.pitch)} ({'LH' if is_lh else 'RH'}) · "
            f"{n.onset_s:.2f}s · dur {n.duration_s * 1000:.0f} ms · vel {n.velocity}"
        )
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="2" '
            f'fill="{fill}" fill-opacity="{alpha:.2f}">'
            f'<title>{escape(tip)}</title></rect>'
        )

    # Sustain pedal lane underneath.
    py = top_pad + roll_h + 6
    parts.append(
        f'<text x="{left_pad - 6}" y="{py + 11}" text-anchor="end" class="axis-lbl">Pedal</text>'
    )
    parts.append(
        f'<rect x="{left_pad}" y="{py}" width="{plot_w}" height="12" rx="2" fill="#101622"/>'
    )
    bleed_intervals = [(b.pedal_onset_s, b.pedal_release_s) for b in report.pedal.bleed_events]
    for ped in parsed.pedals:
        x = x_of(max(t_start, ped.onset_s))
        w = max(3.0, ((ped.release_s - max(t_start, ped.onset_s)) / total_dur) * plot_w)
        is_bleed = any(abs(ped.onset_s - bo) < 0.05 for bo, _ in bleed_intervals)
        color = "#f87171" if is_bleed else "#a78bfa"
        tip = f"Sustain CC 64: {ped.onset_s:.2f}s–{ped.release_s:.2f}s ({ped.duration_s:.2f}s){' · BLEED' if is_bleed else ''}"
        parts.append(
            f'<rect x="{x:.1f}" y="{py + 1}" width="{w:.1f}" height="10" rx="2" fill="{color}" fill-opacity="0.8">'
            f'<title>{escape(tip)}</title></rect>'
        )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_bpm_chart(parsed: ParsedMidi, report: AnalysisReport) -> str:
    """Render an inline SVG BPM-by-bar chart (score-aligned) or local BPM curve."""
    sa = report.score_alignment
    points: list[tuple[str, float, float | None]] = []  # (label, bpm, delta_pct)
    baseline_bpm = report.tempo.baseline_bpm

    bar_tempo = summarize_bar_tempo(report)
    if sa is not None and bar_tempo is not None:
        bar_pts = [
            (f"m.{b.measure}", b.bar_bpm, b.bpm_delta_pct)
            for b in sa.bar_stats
            if b.bar_bpm is not None
        ]
        if bar_pts:
            points = bar_pts
            baseline_bpm = bar_tempo.baseline_bpm

    if not points:
        clusters = cluster_onsets(
            parsed.notes,
            tolerance_ms=report.config.onset_tolerance_ms,
            max_span_ms=report.config.max_cluster_span_ms,
            wide_roll_ms=report.config.wide_roll_ms,
        )
        curve = compute_local_bpm(
            clusters,
            window_size=report.config.bpm_window_iois,
            subdivision=report.config.subdivision,
        )
        if not curve:
            return '<p class="empty">Not enough onset clusters to plot BPM.</p>'
        # Downsample if very dense so SVG stays crisp.
        stride = max(1, len(curve) // 60)
        for t_s, bpm in curve[::stride]:
            delta = ((bpm - baseline_bpm) / baseline_bpm * 100.0) if baseline_bpm > 0 else 0.0
            points.append((f"{t_s:.1f}s", bpm, delta))

    bpms = [p[1] for p in points]
    y_min = max(10.0, min(min(bpms), baseline_bpm * 0.85) - 4.0)
    y_max = max(max(bpms), baseline_bpm * 1.15) + 4.0
    if y_max - y_min < 8.0:
        y_min -= 4.0
        y_max += 4.0

    svg_w, svg_h = 880, 220
    lpad, rpad, tpad, bpad = 54, 24, 22, 34
    pw = svg_w - lpad - rpad
    ph = svg_h - tpad - bpad

    def x_at(idx: int) -> float:
        if len(points) == 1:
            return lpad + pw / 2.0
        return lpad + (idx / (len(points) - 1)) * pw

    def y_at(val: float) -> float:
        return tpad + (1.0 - (val - y_min) / (y_max - y_min)) * ph

    parts: list[str] = [
        f'<svg viewBox="0 0 {svg_w} {svg_h}" class="chart-svg" xmlns="http://www.w3.org/2000/svg">',
        f'<rect x="{lpad}" y="{tpad}" width="{pw}" height="{ph}" rx="4" fill="#101722" stroke="#223044"/>',
    ]

    # Shaded ±8% target tolerance band around baseline.
    if baseline_bpm > 0:
        band_hi = min(y_max, baseline_bpm * (1.0 + report.config.rush_threshold_pct / 100.0))
        band_lo = max(y_min, baseline_bpm * (1.0 - report.config.drag_threshold_pct / 100.0))
        yb_top = y_at(band_hi)
        yb_bot = y_at(band_lo)
        parts.append(
            f'<rect x="{lpad}" y="{yb_top:.1f}" width="{pw}" height="{max(1.0, yb_bot - yb_top):.1f}" '
            f'fill="rgba(52,211,153,0.10)"/>'
        )
        y_base = y_at(baseline_bpm)
        parts.append(
            f'<line x1="{lpad}" y1="{y_base:.1f}" x2="{lpad + pw}" y2="{y_base:.1f}" '
            f'stroke="#34d399" stroke-width="1.2" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="{lpad + pw - 4}" y="{y_base - 5:.1f}" text-anchor="end" '
            f'class="axis-lbl" fill="#34d399">baseline {baseline_bpm:.1f} BPM</text>'
        )

    # Y-axis labels (3 ticks).
    for frac in (0.0, 0.5, 1.0):
        val = y_min + frac * (y_max - y_min)
        yy = y_at(val)
        parts.append(
            f'<line x1="{lpad}" y1="{yy:.1f}" x2="{lpad + pw}" y2="{yy:.1f}" stroke="#1c2738" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{lpad - 8}" y="{yy + 3:.1f}" text-anchor="end" class="axis-lbl">{val:.0f}</text>'
        )

    # Polyline + colored dots.
    coords = [(x_at(i), y_at(bpm)) for i, (_, bpm, _) in enumerate(points)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    parts.append(
        f'<polyline fill="none" stroke="#60a5fa" stroke-width="2.2" stroke-linejoin="round" points="{poly}"/>'
    )

    label_stride = max(1, len(points) // 14)
    for i, ((lbl, bpm, delta), (x, y)) in enumerate(zip(points, coords)):
        d = delta or 0.0
        dot_color = (
            "#f87171"
            if abs(d) >= report.config.rush_threshold_pct * 1.5
            else ("#fbbf24" if abs(d) >= report.config.rush_threshold_pct else "#34d399")
        )
        tip = f"{lbl}: {bpm:.1f} BPM ({d:+.1f}% vs baseline)"
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{dot_color}" stroke="#0c1016" stroke-width="1.2">'
            f'<title>{escape(tip)}</title></circle>'
        )
        if i % label_stride == 0 or i == len(points) - 1:
            parts.append(
                f'<text x="{x:.1f}" y="{svg_h - 12}" text-anchor="middle" class="axis-lbl">{escape(lbl)}</text>'
            )

    parts.append("</svg>")
    return "\n".join(parts)


def _render_bar_heatmap_and_table(bars: list[BarStats]) -> str:
    if not bars:
        return ""
    max_score = max((b.problem_score for b in bars), default=1.0)

    tiles: list[str] = []
    for b in bars:
        bg, bd = _heat_color(b.problem_score, max_score)
        issues = b.wrong_count + b.missed_count + b.extra_count
        sub = f"{issues} err" if issues else "clean"
        bpm_str = _fmt_opt(b.bar_bpm, ".0f", " bpm") if b.bar_bpm is not None else "partial"
        tip = f"m.{b.measure}: score {b.problem_score:.2f} — {'; '.join(b.reasons) if b.reasons else 'no issues'}"
        tiles.append(
            f'<div class="tile" style="background:{bg};border-color:{bd}" title="{escape(tip)}">'
            f'<div class="tile-m">m.{b.measure}</div>'
            f'<div class="tile-s">{b.problem_score:.1f}</div>'
            f'<div class="tile-sub">{escape(sub)} · {escape(bpm_str)}</div>'
            f'</div>'
        )

    rows: list[str] = []
    for b in sorted(bars, key=lambda item: (-item.problem_score, item.measure)):
        bpm_cell = _fmt_opt(b.bar_bpm, ".1f")
        if b.bpm_delta_pct is not None:
            bpm_cell += f' <span class="muted">({b.bpm_delta_pct:+.1f}%)</span>'
        reason_html = escape("; ".join(b.reasons)) if b.reasons else '<span class="muted">—</span>'
        row_cls = "row-bad" if b.problem_score >= 10 else ("row-warn" if b.problem_score > 0 else "")
        rows.append(
            f'<tr class="{row_cls}">'
            f'<td><strong>m.{b.measure}</strong></td>'
            f'<td class="num">{b.matched_count}</td>'
            f'<td class="num {"c-bad" if b.wrong_count else ""}">{b.wrong_count}</td>'
            f'<td class="num {"c-bad" if b.missed_count else ""}">{b.missed_count}</td>'
            f'<td class="num {"c-extra" if b.extra_count else ""}">{b.extra_count}</td>'
            f'<td class="num">{bpm_cell}</td>'
            f'<td class="num">{_fmt_opt(b.mean_abs_timing_ms, ".0f", " ms")}</td>'
            f'<td class="num muted">{_fmt_opt(b.mean_global_drift_ms, "+.0f", " ms")}</td>'
            f'<td class="num">{_fmt_opt(b.velocity_std, ".1f")}</td>'
            f'<td class="num"><strong>{b.problem_score:.2f}</strong></td>'
            f'<td>{reason_html}</td>'
            f'</tr>'
        )

    return f"""
    <section class="card">
      <h2>Per-Bar Problem Heatmap</h2>
      <div class="heatmap">{''.join(tiles)}</div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Bar</th><th class="num">Hit</th><th class="num">Wrong</th>
              <th class="num">Missed</th><th class="num">Extra</th>
              <th class="num">Bar BPM</th><th class="num">Local |Offset|</th>
              <th class="num">Global Drift</th><th class="num">Vel Std</th><th class="num">Score</th><th>Details</th>
            </tr>
          </thead>
          <tbody>{''.join(rows)}</tbody>
        </table>
      </div>
    </section>
    """


def render_html_report(
    parsed: ParsedMidi,
    report: AnalysisReport,
    *,
    score: ReferenceScore | None = None,
) -> str:
    """Render a complete, self-contained HTML/SVG visual practice report."""
    take_name = Path(report.path).name if report.path else "recording.mid"
    sa = report.score_alignment

    subtitle_parts = [f"Duration {report.duration_s:.2f}s", f"{report.note_count} notes"]
    if sa is not None:
        ref_name = Path(sa.reference_path).name if sa.reference_path else "reference.mid"
        m0, m1 = sa.aligned_measure_range
        scope = f"excerpt m.{m0}–m.{m1} of {sa.total_score_measures}" if sa.is_excerpt else f"m.{m0}–m.{m1}"
        subtitle_parts.append(f"Aligned vs {ref_name} ({scope})")
    else:
        subtitle_parts.append("Score-free analysis")

    # KPI cards
    kpis: list[tuple[str, str, str]] = []
    if sa is not None:
        kpis.append((
            "Accuracy",
            f"{sa.accuracy_pct:.1f}%",
            f"{sa.matched_count} hit · {sa.wrong_count} wrong · {sa.missed_count} missed · {sa.extra_count} extra",
        ))
    bar_tempo = summarize_bar_tempo(report)
    if bar_tempo is not None:
        kpis.append((
            "Tempo",
            f"{bar_tempo.median_bpm:.1f} BPM",
            f"Bars {bar_tempo.min_bpm:.1f}–{bar_tempo.max_bpm:.1f} · "
            f"rush {bar_tempo.max_rush_pct:+.1f}% / drag {bar_tempo.max_drag_pct:+.1f}% "
            f"(IOI {report.tempo.median_bpm:.1f})",
        ))
    else:
        kpis.append((
            "Tempo",
            f"{report.tempo.median_bpm:.1f} BPM",
            f"Range {report.tempo.min_bpm:.1f}–{report.tempo.max_bpm:.1f} · rush {report.tempo.max_rush_pct:+.1f}% / drag {report.tempo.max_drag_pct:+.1f}%",
        ))
    e = report.evenness
    ev_main = (
        f"{e.ioi_filtered_cv * 100:.1f}% IOI CV"
        if e.ioi_pause_count > 0
        else f"{e.ioi_cv * 100:.1f}% IOI CV"
    )
    ev_pause = (
        f" (raw {e.ioi_cv * 100:.1f}%, {e.ioi_pause_count} pauses)"
        if e.ioi_pause_count > 0
        else ""
    )
    kpis.append((
        "Evenness",
        ev_main,
        f"Med {e.ioi_median_s * 1000:.0f} ms (IQR {e.ioi_iqr_s * 1000:.0f} ms){ev_pause} · vel {e.velocity_mean:.1f} ± {e.velocity_std:.1f}",
    ))
    b = report.balance
    bal_main = _fmt_opt(b.lh_minus_rh, "+.1f", " vel") if b.lh_minus_rh is not None else "n/a"
    bal_src = "score tracks" if b.source == "score_tracks" else f"split {b.split_pitch}"
    kpis.append((
        f"Balance ({bal_src})",
        bal_main,
        f"LH {_fmt_opt(b.lh_mean_velocity)} ({b.lh_count}) vs RH {_fmt_opt(b.rh_mean_velocity)} ({b.rh_count})",
    ))
    soft_txt = (
        f" · soft {report.pedal.soft_pedal_coverage_pct:.0f}%"
        if report.pedal.soft_pedal_event_count > 0
        else ""
    )
    kpis.append((
        "Chords & Pedal",
        f"{report.chords.sloppy_count} sloppy · {len(report.pedal.bleed_events)} bleed",
        f"{report.chords.chord_count} chords · sustain {report.pedal.pedal_coverage_pct:.0f}%{soft_txt}",
    ))

    kpi_html = "".join(
        f'<div class="kpi"><div class="kpi-lbl">{escape(lbl)}</div>'
        f'<div class="kpi-val">{escape(val)}</div>'
        f'<div class="kpi-sub">{escape(sub)}</div></div>'
        for lbl, val, sub in kpis
    )

    if sa is not None:
        roll_svg = _render_score_aligned_piano_roll(report, score)
        legend_html = """
        <div class="legend">
          <span><i style="background:rgba(148,163,184,0.35);border:1px solid #94a3b8"></i>Reference score</span>
          <span><i style="background:#34d399"></i>Matched (on time)</span>
          <span><i style="background:#38bdf8"></i>Early (&lt; -45 ms)</span>
          <span><i style="background:#fbbf24"></i>Late (&gt; +45 ms)</span>
          <span><i style="background:#ef4444"></i>Wrong pitch</span>
          <span><i style="background:rgba(251,113,133,0.25);border:1px dashed #fb7185"></i>Missed</span>
          <span><i style="background:#c084fc"></i>Extra</span>
        </div>
        """
        roll_title = "Piano-Roll Diff Overlay (hover any note for details)"
        bpm_title = "Tempo by Bar (BPM)"
        bar_section = _render_bar_heatmap_and_table(sa.bar_stats)
    else:
        roll_svg = _render_score_free_piano_roll(parsed, report)
        legend_html = """
        <div class="legend">
          <span><i style="background:#38bdf8"></i>Left Hand (&lt; split)</span>
          <span><i style="background:#fb923c"></i>Right Hand (&ge; split)</span>
          <span><i style="background:#a78bfa"></i>Sustain Pedal (CC 64)</span>
          <span><i style="background:#f87171"></i>Pedal Bleed</span>
        </div>
        """
        roll_title = "Piano-Roll & Sustain Pedal (hover any note for details)"
        bpm_title = "Local Tempo Curve (BPM)"
        bar_section = ""

    bpm_svg = _render_bpm_chart(parsed, report)

    obs_items = "".join(f"<li>{escape(o)}</li>" for o in report.observations) or (
        '<li class="muted">No anomalies exceeded the configured thresholds.</li>'
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Practice Report — {escape(take_name)}</title>
<style>
  :root {{
    --bg: #0b1017;
    --card: #121924;
    --border: #233044;
    --text: #e6edf3;
    --muted: #8b9ab0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px;
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    line-height: 1.45;
  }}
  .wrap {{ max-width: 1260px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }}
  header h1 {{ margin: 0 0 4px; font-size: 22px; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 13px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
  .kpi-val {{ font-size: 21px; font-weight: 700; margin: 3px 0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .kpi-sub {{ font-size: 12px; color: var(--muted); }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 16px;
  }}
  .card h2 {{ margin: 0 0 10px; font-size: 15px; font-weight: 600; }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; color: var(--muted);
    margin-bottom: 10px;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 6px; }}
  .legend i {{ display: inline-block; width: 12px; height: 10px; border-radius: 2px; }}
  .scroll-x {{ overflow-x: auto; padding-bottom: 6px; }}
  .roll-svg {{ display: block; border-radius: 6px; background: #0f1520; }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .axis-lbl {{ font-size: 10px; fill: #8b9ab0; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .bar-lbl {{ font-size: 11px; font-weight: 600; fill: #cbd5e1; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .heatmap {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .tile {{
    min-width: 96px; padding: 8px 10px; border-radius: 8px; border: 1px solid;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .tile-m {{ font-size: 11px; color: var(--muted); }}
  .tile-s {{ font-size: 18px; font-weight: 700; }}
  .tile-sub {{ font-size: 11px; color: #cbd5e1; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 7px 10px; border-bottom: 1px solid #1d283a; text-align: left; }}
  th {{ color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  td.num, th.num {{ text-align: right; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
  .row-bad {{ background: rgba(248, 113, 113, 0.07); }}
  .row-warn {{ background: rgba(251, 191, 36, 0.05); }}
  .c-bad {{ color: #f87171; font-weight: 600; }}
  .c-extra {{ color: #c084fc; font-weight: 600; }}
  .muted {{ color: var(--muted); }}
  .obs {{ margin: 0; padding-left: 18px; font-size: 13px; }}
  .obs li {{ margin: 4px 0; }}
  .empty {{ color: var(--muted); font-size: 13px; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>MIDI Practice Report — {escape(take_name)}</h1>
    <div class="subtitle">{escape(' · '.join(subtitle_parts))}</div>
  </header>

  <section class="kpis">{kpi_html}</section>

  <section class="card">
    <h2>{escape(roll_title)}</h2>
    {legend_html}
    <div class="scroll-x">{roll_svg}</div>
  </section>

  <section class="card">
    <h2>{escape(bpm_title)}</h2>
    {bpm_svg}
  </section>

  {bar_section}

  <section class="card">
    <h2>Observations</h2>
    <ul class="obs">{obs_items}</ul>
  </section>
</div>
</body>
</html>
"""


def write_html_report(
    output_path: str | Path,
    parsed: ParsedMidi,
    report: AnalysisReport,
    *,
    score: ReferenceScore | None = None,
) -> Path:
    """Write the self-contained HTML/SVG report to ``output_path``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    html = render_html_report(parsed, report, score=score)
    out.write_text(html, encoding="utf-8")
    return out
