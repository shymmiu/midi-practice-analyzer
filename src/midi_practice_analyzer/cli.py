"""Command-line interface for midi-practice-analyzer."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from . import __version__
from .align import ReferenceScore, load_reference_score, parse_bar_range, slice_reference_score
from .audio import transcribe_wav_to_midi
from .metrics import AnalysisConfig, AnalysisReport, analyze_midi, summarize_bar_tempo
from .parser import parse_midi
from .recommend import ReferenceLibrary
from .record import list_midi_inputs, record_live_take
from .report import write_html_report
from .store import PracticeStore, TakeComparison, TakeRecord, resolve_db_path


def _fmt_opt(value: float | None, fmt: str = ".1f", suffix: str = "") -> str:
    return "n/a" if value is None else f"{format(value, fmt)}{suffix}"


def format_report(report: AnalysisReport, *, top_bars: int = 5) -> str:
    """Format an ``AnalysisReport`` as a concise terminal summary."""
    name = Path(report.path).name if report.path else "<memory>"
    lines: list[str] = [
        f"MIDI Practice Analysis — {name}",
        "=" * 56,
        f"Duration: {report.duration_s:.2f}s | Notes: {report.note_count} | "
        f"Onset clusters: {report.cluster_count}",
    ]
    if report.dangling_notes or report.dangling_pedals:
        lines.append(
            f"Warnings: {report.dangling_notes} dangling note(s), "
            f"{report.dangling_pedals} dangling pedal hold(s) flushed at EOF"
        )

    t = report.tempo
    bar_tempo = summarize_bar_tempo(report)
    if bar_tempo is not None:
        lines.extend(
            [
                "",
                "Tempo & Drift (score-aligned bars)",
                f"  Baseline ({bar_tempo.baseline_source}): {bar_tempo.baseline_bpm:.1f} BPM | "
                f"Median bar: {bar_tempo.median_bpm:.1f} BPM",
                f"  Bar range: {bar_tempo.min_bpm:.1f}–{bar_tempo.max_bpm:.1f} BPM | "
                f"Max rush: {bar_tempo.max_rush_pct:+.1f}% | Max drag: {bar_tempo.max_drag_pct:+.1f}%",
                f"  Cluster IOI median: {t.median_bpm:.1f} BPM (local {t.min_bpm:.1f}–{t.max_bpm:.1f} BPM)",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "Tempo & Drift",
                f"  Baseline ({t.baseline_source}): {t.baseline_bpm:.1f} BPM | "
                f"Median: {t.median_bpm:.1f} BPM",
                f"  Local range: {t.min_bpm:.1f}–{t.max_bpm:.1f} BPM | "
                f"Max rush: {t.max_rush_pct:+.1f}% | Max drag: {t.max_drag_pct:+.1f}%",
            ]
        )

    e = report.evenness
    pause_note = (
        f" | filtered CV {e.ioi_filtered_cv * 100:.1f}% (excl. {e.ioi_pause_count} pauses)"
        if e.ioi_pause_count > 0
        else ""
    )
    lines.extend(
        [
            "",
            "Evenness",
            f"  IOI: median {e.ioi_median_s * 1000:.1f} ms (IQR {e.ioi_iqr_s * 1000:.1f} ms) | "
            f"mean {e.ioi_mean_s * 1000:.1f} ms | raw CV {e.ioi_cv * 100:.1f}%{pause_note}",
            f"  Velocity: mean {e.velocity_mean:.1f} | std {e.velocity_std:.1f} | "
            f"worst window std {e.worst_window_velocity_std:.1f}",
        ]
    )

    b = report.balance
    bal_label = (
        "score tracks LH/RH"
        if b.source == "score_tracks"
        else f"score-free split at MIDI {b.split_pitch}"
    )
    lines.extend(
        [
            "",
            f"Hand Balance ({bal_label})",
            f"  LH: {b.lh_count} notes, mean vel {_fmt_opt(b.lh_mean_velocity)} | "
            f"RH: {b.rh_count} notes, mean vel {_fmt_opt(b.rh_mean_velocity)}",
            f"  LH - RH: {_fmt_opt(b.lh_minus_rh, '+.1f')} vel | "
            f"LH/RH ratio: {_fmt_opt(b.lh_to_rh_ratio, '.2f')}",
        ]
    )

    c = report.chords
    lines.extend(
        [
            "",
            "Chord Synchrony",
            f"  Chords: {c.chord_count} (tight: {c.tight_count}, "
            f"acceptable: {c.acceptable_count}, sloppy: {c.sloppy_count}, "
            f"wide rolls: {c.wide_roll_count})",
            f"  Spread: mean {c.mean_spread_ms:.1f} ms | "
            f"median {c.median_spread_ms:.1f} ms | max {c.max_spread_ms:.1f} ms",
        ]
    )

    p = report.pedal
    pedal_lines = [
        "",
        "Pedals (CC 64 / CC 67)",
        f"  Sustain (CC 64): {p.pedal_event_count} events | Held: {p.total_pedal_s:.2f}s "
        f"({p.pedal_coverage_pct:.1f}%) | Bleed flags: {len(p.bleed_events)}",
    ]
    if p.soft_pedal_event_count > 0:
        pedal_lines.append(
            f"  Soft / Una Corda (CC 67): {p.soft_pedal_event_count} events | "
            f"Held: {p.total_soft_pedal_s:.2f}s ({p.soft_pedal_coverage_pct:.1f}%)"
        )
    if p.sostenuto_event_count > 0:
        pedal_lines.append(f"  Sostenuto (CC 66): {p.sostenuto_event_count} events")
    lines.extend(pedal_lines)

    if report.score_alignment is not None:
        sa = report.score_alignment
        ref_name = Path(sa.reference_path).name if sa.reference_path else "<score>"
        m0, m1 = sa.aligned_measure_range
        scope_txt = (
            f"excerpt m.{m0}-m.{m1} of {sa.total_score_measures}"
            if sa.is_excerpt
            else f"{sa.measure_count} bars (m.{m0}-m.{m1})"
        )
        lines.extend(
            [
                "",
                f"Score Alignment (DTW vs {ref_name} — {scope_txt})",
                f"  Accuracy: {sa.accuracy_pct:.1f}% | Matched: {sa.matched_count} | "
                f"Wrong: {sa.wrong_count} | Missed: {sa.missed_count} | Extra: {sa.extra_count}",
                f"  Pace ratio (perf/ref): {sa.tempo_ratio:.2f}x | "
                f"Mean |local timing|: {sa.mean_abs_timing_ms:.1f} ms | "
                f"Global drift: {sa.mean_abs_global_drift_ms:.0f} ms",
            ]
        )
        if sa.problem_bars:
            lines.append("  Top Problem Bars:")
            for bar in sa.problem_bars[: max(1, top_bars)]:
                bpm_txt = _fmt_opt(bar.bar_bpm, ".1f")
                lines.append(
                    f"    m.{bar.measure:<3d} score={bar.problem_score:5.2f}  "
                    f"bpm={bpm_txt:>5s}  {'; '.join(bar.reasons)}"
                )
        else:
            lines.append("  Top Problem Bars: none flagged.")

    lines.append("")
    lines.append("Observations")
    if report.observations:
        for item in report.observations:
            lines.append(f"  - {item}")
    else:
        lines.append("  - No anomalies exceeded the configured thresholds.")

    return "\n".join(lines)


def format_history(takes: list[TakeRecord]) -> str:
    """Format a list of logged takes as a readable terminal table."""
    if not takes:
        return "No takes logged yet."
    lines = [
        f"{'ID':>4s}  {'Timestamp':<19s}  {'Piece':<16s}  {'Acc%':>6s}  "
        f"{'BPM':>5s}  {'IOI CV':>6s}  {'LH-RH':>6s}  {'Take'}",
        "-" * 86,
    ]
    for t in takes:
        ts = t.recorded_at.replace("T", " ")[:19]
        acc = _fmt_opt(t.accuracy_pct, ".1f", "%")
        bal = _fmt_opt(t.lh_minus_rh, "+.1f")
        fname = Path(t.midi_path).name if t.midi_path else "<memory>"
        note_sfx = f"  [{t.note}]" if t.note else ""
        lines.append(
            f"{t.id:>4d}  {ts:<19s}  {t.piece_id[:16]:<16s}  {acc:>6s}  "
            f"{t.median_bpm:5.1f}  {t.ioi_cv * 100:5.1f}%  {bal:>6s}  {fname}{note_sfx}"
        )
    return "\n".join(lines)


def format_comparison(comp: TakeComparison) -> str:
    """Format a take-over-take comparison with per-bar improvements/regressions."""
    a, b = comp.take_a, comp.take_b
    header_piece = b.piece_id if a.piece_id == b.piece_id else f"{a.piece_id} vs {b.piece_id}"
    lines = [
        f"Practice Comparison — Take #{a.id} -> Take #{b.id} ({header_piece})",
        "=" * 64,
        f"  Take #{a.id}: {Path(a.midi_path).name if a.midi_path else '<take>'} ({a.recorded_at[:19]})",
        f"  Take #{b.id}: {Path(b.midi_path).name if b.midi_path else '<take>'} ({b.recorded_at[:19]})",
    ]
    for w in comp.warnings:
        lines.append(f"  WARNING: {w}")
    lines += [
        "",
        "Summary Deltas (B vs A)",
        f"  Accuracy:     {_fmt_opt(a.accuracy_pct, '.1f', '%')} -> {_fmt_opt(b.accuracy_pct, '.1f', '%')} "
        f"({_fmt_opt(comp.accuracy_delta_pct, '+.1f', ' pp')})",
        f"  Median BPM:   {a.median_bpm:.1f} -> {b.median_bpm:.1f} ({comp.median_bpm_delta:+.1f} BPM)",
        f"  IOI CV:       {a.ioi_cv * 100:.1f}% -> {b.ioi_cv * 100:.1f}% ({comp.ioi_cv_delta * 100:+.1f} pp)",
        f"  Velocity std: {a.velocity_std:.1f} -> {b.velocity_std:.1f} ({comp.velocity_std_delta:+.1f})",
        f"  LH - RH vel:  {_fmt_opt(a.lh_minus_rh, '+.1f')} -> {_fmt_opt(b.lh_minus_rh, '+.1f')} "
        f"({_fmt_opt(comp.lh_minus_rh_delta, '+.1f')})",
        f"  Sloppy/Bleed: {a.sloppy_chords}/{a.pedal_bleeds} -> {b.sloppy_chords}/{b.pedal_bleeds}",
    ]

    if comp.bar_diffs:
        lines.append("")
        lines.append(
            f"Per-Bar Progress (improved: {len(comp.improved_bars)}, regressed: {len(comp.regressed_bars)})"
        )
        for bd in comp.bar_diffs:
            sa = _fmt_opt(bd.score_a, ".1f")
            sb = _fmt_opt(bd.score_b, ".1f")
            sd = _fmt_opt(bd.score_delta, "+.1f")
            tag = {
                "improved": "IMPROVED",
                "regressed": "REGRESSED",
                "unchanged": "steady",
                "only_a": "ONLY A",
                "only_b": "ONLY B",
            }[bd.status]
            ea = "-" if bd.errors_a is None else str(bd.errors_a)
            eb = "-" if bd.errors_b is None else str(bd.errors_b)
            lines.append(
                f"  m.{bd.measure:<3d}  score {sa:>5s} -> {sb:>5s} ({sd:>6s})  [{tag:<9s}]  "
                f"err {ea}->{eb}"
            )

    return "\n".join(lines)


def _add_analysis_flags(cmd: argparse.ArgumentParser) -> None:
    cmd.add_argument(
        "--target-bpm",
        type=float,
        default=None,
        help="Optional target BPM baseline (defaults to take median).",
    )
    cmd.add_argument(
        "--subdivision",
        type=float,
        default=1.0,
        help="Expected onset clusters per beat (1=quarter, 2=eighth, 4=sixteenth, 8=32nd).",
    )
    cmd.add_argument(
        "--split-pitch",
        type=int,
        default=60,
        help="MIDI pitch splitting LH (< split) and RH (>= split). Default: 60 (C4).",
    )
    cmd.add_argument(
        "--onset-tolerance-ms",
        type=float,
        default=40.0,
        help="Max gap in ms between consecutive notes in an onset cluster. Default: 40.",
    )
    cmd.add_argument(
        "--wide-roll-ms",
        type=float,
        default=100.0,
        help="Chord spread above which a chord is treated as a wide roll. Default: 100.",
    )
    cmd.add_argument(
        "--reference",
        default=None,
        help="Optional reference .mid score for Phase 2 DTW alignment and problem-bar ranking.",
    )
    cmd.add_argument(
        "--bars",
        default=None,
        help="Optional measure slice of --reference (e.g. '1-6' or '11-15').",
    )
    cmd.add_argument(
        "--full-score",
        action="store_true",
        help="Force full-score DTW instead of auto-detecting practice excerpts.",
    )
    cmd.add_argument(
        "--top-bars",
        type=int,
        default=5,
        help="Number of top problem bars to show when --reference is given. Default: 5.",
    )
    cmd.add_argument(
        "--html",
        default=None,
        help="Write a self-contained HTML/SVG visual report to this file path.",
    )
    cmd.add_argument(
        "--json",
        action="store_true",
        help="Output the result as JSON.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midi-analyze",
        description="CLI-first MIDI piano practice analyzer.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze_cmd = sub.add_parser("analyze", help="Analyze a recorded .mid take.")
    analyze_cmd.add_argument("midi_file", help="Path to the .mid file to analyze.")
    _add_analysis_flags(analyze_cmd)

    log_cmd = sub.add_parser("log", help="Analyze a take and record it in the SQLite practice log.")
    log_cmd.add_argument("midi_file", help="Path to the .mid file to analyze and log.")
    log_cmd.add_argument("--piece", required=True, help="Piece identifier (e.g. 'bwv-866').")
    log_cmd.add_argument("--note", default=None, help="Optional session note.")
    log_cmd.add_argument("--db", default=None, help="Optional path to SQLite practice DB.")
    _add_analysis_flags(log_cmd)

    hist_cmd = sub.add_parser("history", help="Show logged practice takes.")
    hist_cmd.add_argument("--piece", default=None, help="Filter by piece identifier.")
    hist_cmd.add_argument("--limit", type=int, default=20, help="Max takes to list. Default: 20.")
    hist_cmd.add_argument("--db", default=None, help="Optional path to SQLite practice DB.")
    hist_cmd.add_argument("--json", action="store_true", help="Output as JSON.")

    cmp_cmd = sub.add_parser("compare", help="Compare two logged takes side by side.")
    cmp_cmd.add_argument("take_a", type=int, help="Baseline take ID.")
    cmp_cmd.add_argument("take_b", type=int, help="Newer take ID to compare against take_a.")
    cmp_cmd.add_argument("--db", default=None, help="Optional path to SQLite practice DB.")
    cmp_cmd.add_argument("--json", action="store_true", help="Output as JSON.")

    rec_cmd = sub.add_parser("record", help="Record a live USB-MIDI take (requires python-rtmidi).")
    rec_cmd.add_argument("--piece", default="practice", help="Piece identifier for filename/logging.")
    rec_cmd.add_argument("--out", default=None, help="Output .mid path (defaults to ./<piece>-<ts>.mid).")
    rec_cmd.add_argument("--port", default=None, help="MIDI input port name substring (auto-detects USB-MIDI controllers).")
    rec_cmd.add_argument("--list-ports", action="store_true", help="List available MIDI input ports and exit.")
    rec_cmd.add_argument("--max-seconds", type=float, default=None, help="Optional max recording duration.")
    rec_cmd.add_argument("--idle-stop", type=float, default=None, help="Auto-stop after N seconds of silence.")
    rec_cmd.add_argument("--log", action="store_true", help="Also log the recorded take in SQLite.")
    rec_cmd.add_argument("--note", default=None, help="Optional session note when logging.")
    rec_cmd.add_argument("--db", default=None, help="Optional path to SQLite practice DB.")
    _add_analysis_flags(rec_cmd)

    tr_cmd = sub.add_parser(
        "transcribe",
        help="Transcribe an acoustic piano .wav recording to .mid (prototype).",
    )
    tr_cmd.add_argument("audio_file", help="Path to an acoustic piano .wav file.")
    tr_cmd.add_argument(
        "--out",
        default=None,
        help="Output .mid path (defaults to <audio_stem>.mid alongside input).",
    )
    tr_cmd.add_argument(
        "--backend",
        choices=("auto", "dsp", "basic-pitch"),
        default="auto",
        help="Transcription backend: built-in zero-dep 'dsp', optional 'basic-pitch', or 'auto'.",
    )
    tr_cmd.add_argument(
        "--analyze",
        action="store_true",
        help="Run practice analysis immediately on the transcribed .mid.",
    )
    tr_cmd.add_argument("--log", action="store_true", help="Also log the transcribed take in SQLite.")
    tr_cmd.add_argument("--piece", default=None, help="Piece identifier when logging (defaults to file stem).")
    tr_cmd.add_argument("--note", default=None, help="Optional session note when logging.")
    tr_cmd.add_argument("--db", default=None, help="Optional path to SQLite practice DB.")
    _add_analysis_flags(tr_cmd)

    reco_cmd = sub.add_parser(
        "recommend",
        help="Recommend matching reference scores for a .mid take.",
    )
    reco_cmd.add_argument("midi_file", help="Path to the .mid take to match.")
    reco_cmd.add_argument(
        "--scores-dir",
        action="append",
        required=True,
        help="Directory to scan recursively for candidate reference scores (repeatable).",
    )
    reco_cmd.add_argument("--top-k", type=int, default=3, help="Max recommendations. Default: 3.")
    reco_cmd.add_argument("--json", action="store_true", help="Output as JSON.")

    return parser


def _run_analysis(
    midi_path: Path,
    args: argparse.Namespace,
) -> tuple[object, AnalysisReport, ReferenceScore | None]:
    score: ReferenceScore | None = None
    if args.bars is not None and args.reference is None:
        print("warning: --bars ignored without --reference", file=sys.stderr)
    if args.reference is not None:
        ref_path = Path(args.reference)
        if not ref_path.is_file():
            raise FileNotFoundError(f"reference score not found: {ref_path}")
        score = load_reference_score(ref_path)
        if args.bars is not None:
            start_m, end_m = parse_bar_range(args.bars)
            score = slice_reference_score(score, start_m, end_m)

    cfg = AnalysisConfig(
        target_bpm=args.target_bpm,
        subdivision=args.subdivision,
        split_pitch=args.split_pitch,
        onset_tolerance_ms=args.onset_tolerance_ms,
        wide_roll_ms=args.wide_roll_ms,
    )
    parsed = parse_midi(midi_path)
    excerpt_mode: bool | str = False if (args.full_score or args.bars) else "auto"
    report = analyze_midi(parsed, config=cfg, score=score, excerpt=excerpt_mode)
    return parsed, report, score


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("analyze", "log"):
        midi_path = Path(args.midi_file)
        if not midi_path.is_file():
            print(f"error: file not found: {midi_path}", file=sys.stderr)
            return 2

        try:
            parsed, report, score = _run_analysis(midi_path, args)
        except (FileNotFoundError, ValueError, IndexError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        record: TakeRecord | None = None
        store_db_path: Path | None = None
        if args.command == "log":
            with PracticeStore(args.db) as store:
                record = store.log_take(args.piece, report, note=args.note)
                store_db_path = store.db_path

        if args.html:
            out_path = write_html_report(args.html, parsed, report, score=score)
            print(f"Wrote HTML report: {out_path}", file=sys.stderr if args.json else sys.stdout)

        if args.json:
            payload = report.to_dict()
            if record is not None:
                payload = {"take": asdict(record), "report": payload}
            print(json.dumps(payload, indent=2))
        else:
            if record is not None:
                print(f"Logged Take #{record.id} (piece={record.piece_id}) -> {store_db_path}")
                print()
            print(format_report(report, top_bars=args.top_bars))
        return 0

    if args.command == "history":
        db_resolved = resolve_db_path(args.db)
        if str(db_resolved) != ":memory:" and not db_resolved.exists():
            takes = []
        else:
            with PracticeStore(db_resolved) as store:
                takes = store.list_takes(piece_id=args.piece, limit=args.limit)
        if args.json:
            print(json.dumps([asdict(t) for t in takes], indent=2))
        else:
            print(format_history(takes))
        return 0

    if args.command == "compare":
        db_resolved = resolve_db_path(args.db)
        if str(db_resolved) != ":memory:" and not db_resolved.exists():
            print(f"error: database not found: {db_resolved}", file=sys.stderr)
            return 2
        with PracticeStore(db_resolved) as store:
            try:
                comp = store.compare_takes(args.take_a, args.take_b)
            except KeyError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
        if args.json:
            print(json.dumps(comp.to_dict(), indent=2))
        else:
            print(format_comparison(comp))
        return 0

    if args.command == "record":
        if args.list_ports:
            try:
                ports = list_midi_inputs()
            except RuntimeError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return 2
            if args.json:
                print(json.dumps({"ports": ports}, indent=2))
            else:
                for p in ports:
                    print(p)
            return 0

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_mid = Path(args.out) if args.out else Path(f"{args.piece}-{ts}.mid")
        try:
            saved, n_ev, dur_s = record_live_take(
                out_mid,
                port_name=args.port,
                max_duration_s=args.max_seconds,
                idle_stop_s=args.idle_stop,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        status_stream = sys.stderr if args.json else sys.stdout
        print(f"Saved {saved} ({n_ev} events, {dur_s:.2f}s)", file=status_stream)
        if n_ev == 0:
            if args.json:
                print(
                    json.dumps(
                        {
                            "saved": str(saved),
                            "event_count": 0,
                            "duration_s": 0.0,
                            "report": None,
                        },
                        indent=2,
                    )
                )
            return 0

        try:
            parsed, report, score = _run_analysis(saved, args)
        except (FileNotFoundError, ValueError, IndexError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        rec_logged: TakeRecord | None = None
        if args.log:
            with PracticeStore(args.db) as store:
                rec_logged = store.log_take(args.piece, report, note=args.note)
            print(f"Logged Take #{rec_logged.id} (piece={rec_logged.piece_id})", file=status_stream)

        if args.html:
            out_path = write_html_report(args.html, parsed, report, score=score)
            print(f"Wrote HTML report: {out_path}", file=status_stream)

        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(format_report(report, top_bars=args.top_bars))
        return 0

    if args.command == "transcribe":
        audio_path = Path(args.audio_file)
        if not audio_path.is_file():
            print(f"error: audio file not found: {audio_path}", file=sys.stderr)
            return 2

        out_mid = Path(args.out) if args.out else audio_path.with_suffix(".mid")
        try:
            saved, notes, backend_used = transcribe_wav_to_midi(
                audio_path, out_mid, backend=args.backend
            )
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        if not args.analyze and not args.html and not args.reference and not args.log:
            if args.json:
                print(
                    json.dumps(
                        {
                            "output_midi": str(saved),
                            "backend": backend_used,
                            "note_count": len(notes),
                        },
                        indent=2,
                    )
                )
            else:
                print(f"Transcribed {audio_path.name} -> {saved} ({len(notes)} notes, backend={backend_used})")
            return 0

        try:
            parsed, report, score = _run_analysis(saved, args)
        except (FileNotFoundError, ValueError, IndexError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        rec_tr: TakeRecord | None = None
        if args.log:
            piece_id = args.piece or audio_path.stem
            with PracticeStore(args.db) as store:
                rec_tr = store.log_take(piece_id, report, note=args.note)

        if args.html:
            out_path = write_html_report(args.html, parsed, report, score=score)
            print(f"Wrote HTML report: {out_path}", file=sys.stderr if args.json else sys.stdout)

        if args.json:
            payload_tr: dict[str, object] = {
                "output_midi": str(saved),
                "backend": backend_used,
                "report": report.to_dict(),
            }
            if rec_tr is not None:
                payload_tr["take"] = asdict(rec_tr)
            print(json.dumps(payload_tr, indent=2))
        else:
            print(f"Transcribed {audio_path.name} -> {saved} ({len(notes)} notes, backend={backend_used})")
            if rec_tr is not None:
                print(f"Logged Take #{rec_tr.id} (piece={rec_tr.piece_id})")
            print()
            print(format_report(report, top_bars=args.top_bars))
        return 0

    if args.command == "recommend":
        midi_path = Path(args.midi_file)
        if not midi_path.is_file():
            print(f"error: file not found: {midi_path}", file=sys.stderr)
            return 2
        try:
            parsed = parse_midi(midi_path)
            lib = ReferenceLibrary([Path(d) for d in args.scores_dir])
            recs = lib.recommend(parsed, top_k=args.top_k)
        except (FileNotFoundError, ValueError, OSError, RuntimeError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps({"recommendations": [asdict(r) for r in recs]}, indent=2))
        elif not recs:
            print("No matching reference scores found.")
        else:
            for idx, r in enumerate(recs, start=1):
                print(f"{idx}. {r.name}  ({r.confidence_pct:.1f}% match, {r.measure_count} bars)  {r.path}")
        return 0

    return 1
