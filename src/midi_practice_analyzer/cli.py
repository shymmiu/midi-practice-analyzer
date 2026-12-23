"""Command-line interface for midi-practice-analyzer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .metrics import AnalysisConfig, AnalysisReport, analyze_midi
from .parser import parse_midi


def _fmt_opt(value: float | None, fmt: str = ".1f") -> str:
    return "n/a" if value is None else format(value, fmt)


def format_report(report: AnalysisReport) -> str:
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
    lines.extend(
        [
            "",
            "Evenness",
            f"  IOI: mean {e.ioi_mean_s * 1000:.1f} ms | std {e.ioi_std_s * 1000:.1f} ms | "
            f"CV {e.ioi_cv * 100:.1f}% (worst window {e.worst_window_ioi_cv * 100:.1f}%)",
            f"  Velocity: mean {e.velocity_mean:.1f} | std {e.velocity_std:.1f} | "
            f"worst window std {e.worst_window_velocity_std:.1f}",
        ]
    )

    b = report.balance
    lines.extend(
        [
            "",
            f"Hand Balance (score-free split at MIDI {b.split_pitch})",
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
    lines.extend(
        [
            "",
            "Sustain Pedal (CC 64)",
            f"  Events: {p.pedal_event_count} | Held: {p.total_pedal_s:.2f}s "
            f"({p.pedal_coverage_pct:.1f}%) | Bleed flags: {len(p.bleed_events)}",
        ]
    )

    lines.append("")
    lines.append("Observations")
    if report.observations:
        for item in report.observations:
            lines.append(f"  - {item}")
    else:
        lines.append("  - No anomalies exceeded the configured thresholds.")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="midi-analyze",
        description="CLI-first MIDI piano practice analyzer.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    analyze_cmd = sub.add_parser("analyze", help="Analyze a recorded .mid take (score-free).")
    analyze_cmd.add_argument("midi_file", help="Path to the .mid file to analyze.")
    analyze_cmd.add_argument(
        "--target-bpm",
        type=float,
        default=None,
        help="Optional target BPM baseline (defaults to take median).",
    )
    analyze_cmd.add_argument(
        "--subdivision",
        type=float,
        default=1.0,
        help="Expected onset clusters per beat (1=quarter, 2=eighth, 4=sixteenth).",
    )
    analyze_cmd.add_argument(
        "--split-pitch",
        type=int,
        default=60,
        help="MIDI pitch splitting LH (< split) and RH (>= split). Default: 60 (C4).",
    )
    analyze_cmd.add_argument(
        "--onset-tolerance-ms",
        type=float,
        default=40.0,
        help="Max gap in ms between consecutive notes in an onset cluster. Default: 40.",
    )
    analyze_cmd.add_argument(
        "--wide-roll-ms",
        type=float,
        default=100.0,
        help="Chord spread above which a chord is treated as a wide roll. Default: 100.",
    )
    analyze_cmd.add_argument(
        "--json",
        action="store_true",
        help="Output the full analysis report as JSON.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "analyze":
        midi_path = Path(args.midi_file)
        if not midi_path.exists():
            print(f"error: file not found: {midi_path}", file=sys.stderr)
            return 2

        cfg = AnalysisConfig(
            target_bpm=args.target_bpm,
            subdivision=args.subdivision,
            split_pitch=args.split_pitch,
            onset_tolerance_ms=args.onset_tolerance_ms,
            wide_roll_ms=args.wide_roll_ms,
        )
        parsed = parse_midi(midi_path)
        report = analyze_midi(parsed, config=cfg)

        if args.json:
            print(json.dumps(report.to_dict(), indent=2))
        else:
            print(format_report(report))
        return 0

    return 1
