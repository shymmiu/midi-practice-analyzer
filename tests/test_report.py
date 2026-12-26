"""Tests for self-contained HTML/SVG visual report generation."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from midi_practice_analyzer.align import load_reference_score
from midi_practice_analyzer.cli import main as cli_main
from midi_practice_analyzer.metrics import analyze_midi
from midi_practice_analyzer.parser import parse_midi
from midi_practice_analyzer.report import render_html_report


def _load_make_fixtures():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "make_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_fixtures", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("report_fixtures")
    _load_make_fixtures().generate_all(out_dir)
    return out_dir


def test_score_free_html_report_contains_svg_and_pedal_lane(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "07_pedal_bleed.mid")
    report = analyze_midi(parsed)
    html = render_html_report(parsed, report)

    assert "<!DOCTYPE html>" in html
    assert "<svg" in html
    assert "Piano-Roll &amp; Sustain Pedal" in html
    assert "BLEED" in html
    assert "Local Tempo Curve" in html


def test_score_aligned_html_report_contains_diff_and_heatmap(fixture_dir: Path) -> None:
    score = load_reference_score(fixture_dir / "05_reference.mid")
    parsed = parse_midi(fixture_dir / "05_wrong_and_dropped_note.mid")
    report = analyze_midi(parsed, score=score)
    html = render_html_report(parsed, report, score=score)

    assert "Piano-Roll Diff Overlay" in html
    assert "WRONG PITCH" in html
    assert "MISSED" in html
    assert "Per-Bar Problem Heatmap" in html
    assert "Tempo by Bar" in html


def test_cli_html_flag_writes_report(fixture_dir: Path, tmp_path: Path) -> None:
    out_html = tmp_path / "diff_report.html"
    rc = cli_main(
        [
            "analyze",
            str(fixture_dir / "05_wrong_and_dropped_note.mid"),
            "--reference",
            str(fixture_dir / "05_reference.mid"),
            "--html",
            str(out_html),
        ]
    )
    assert rc == 0
    assert out_html.exists()
    content = out_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "05_reference.mid" in content


def test_visualizer_server_analyze_payload(fixture_dir: Path, tmp_path: Path) -> None:
    import base64

    script_path = Path(__file__).resolve().parent.parent / "tools" / "serve_visualizer.py"
    spec = importlib.util.spec_from_file_location("serve_visualizer", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    take_b64 = base64.b64encode((fixture_dir / "05_wrong_and_dropped_note.mid").read_bytes()).decode("ascii")
    ref_b64 = base64.b64encode((fixture_dir / "05_reference.mid").read_bytes()).decode("ascii")

    summary, html = mod.analyze_payload(
        {
            "take_name": "05_wrong_and_dropped_note.mid",
            "take_b64": take_b64,
            "ref_name": "05_reference.mid",
            "ref_b64": ref_b64,
            "subdivision": 1,
            "log_piece": "test-piece",
        },
        db_path=tmp_path / "viz.db",
    )
    assert summary["logged_take_id"] == 1
    assert summary["score_alignment"]["matched_count"] == 14
    assert summary["score_alignment"]["wrong_count"] == 1
    assert summary["score_alignment"]["missed_count"] == 1
    assert "<!DOCTYPE html>" in html
    assert "Piano-Roll Diff Overlay" in html


def test_score_aligned_tempo_kpi_uses_bar_bpms_over_cluster_ioi(
    fixture_dir: Path,
) -> None:
    """When score-aligned bar BPMs differ markedly from cluster-IOI BPM, Tempo KPI uses bar BPMs."""
    from dataclasses import replace

    from midi_practice_analyzer.cli import format_report
    from midi_practice_analyzer.metrics import BarStats

    score = load_reference_score(fixture_dir / "05_reference.mid")
    parsed = parse_midi(fixture_dir / "05_reference.mid")
    base_report = analyze_midi(parsed, score=score)
    assert base_report.score_alignment is not None

    # Force a large divergence: raw cluster-IOI median is 180.0 BPM while bar BPMs are ~90 BPM.
    diverged_bars = [
        BarStats(
            measure=b.measure,
            matched_count=b.matched_count,
            wrong_count=b.wrong_count,
            missed_count=b.missed_count,
            extra_count=b.extra_count,
            bar_bpm=bpm,
            bpm_delta_pct=((bpm - 90.0) / 90.0) * 100.0,
            mean_abs_timing_ms=b.mean_abs_timing_ms,
            velocity_std=b.velocity_std,
            problem_score=b.problem_score,
            reasons=b.reasons,
            mean_global_drift_ms=b.mean_global_drift_ms,
        )
        for b, bpm in zip(base_report.score_alignment.bar_stats, [86.0, 90.0, 90.0, 99.0])
    ]
    report = replace(
        base_report,
        tempo=replace(base_report.tempo, median_bpm=180.0, min_bpm=165.0, max_bpm=210.0),
        score_alignment=replace(base_report.score_alignment, bar_stats=diverged_bars),
    )

    html = render_html_report(parsed, report, score=score)
    # Headline KPI value must show the median bar BPM (90.0 BPM), not cluster-IOI 180.0 BPM.
    assert '<div class="kpi-lbl">Tempo</div><div class="kpi-val">90.0 BPM</div>' in html
    assert "Bars 86.0–99.0" in html
    assert "rush +10.0% / drag -4.4%" in html
    assert "(IOI 180.0)" in html

    # Terminal CLI summary must agree on score-aligned bar BPMs as well.
    cli_text = format_report(report)
    assert "Tempo & Drift (score-aligned bars)" in cli_text
    assert "Median bar: 90.0 BPM" in cli_text
    assert "Bar range: 86.0–99.0 BPM" in cli_text
    assert "Cluster IOI median: 180.0 BPM" in cli_text


def test_score_aligned_report_pedal_lane_zoom_sticky_and_bpm_gap(fixture_dir: Path, tmp_path: Path) -> None:
    from dataclasses import replace
    import mido

    # Build a score-aligned take with sustain pedal CC 64 and a None bar_bpm gap.
    mid = mido.MidiFile(ticks_per_beat=500)
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    trk.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    trk.append(mido.Message("control_change", control=64, value=127, time=0))
    ref = parse_midi(fixture_dir / "05_reference.mid")
    raw = [(0, mido.Message("control_change", control=64, value=127))]
    for n in ref.notes:
        raw.append((int(n.onset_s * 1000), mido.Message("note_on", note=n.pitch, velocity=78)))
        raw.append((int(n.key_release_s * 1000), mido.Message("note_off", note=n.pitch, velocity=0)))
    raw.append((int(ref.duration_s * 1000), mido.Message("control_change", control=64, value=0)))
    raw.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))
    last = 0
    for tk, msg in raw:
        trk.append(msg.copy(time=tk - last))
        last = tk
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    take_path = tmp_path / "pedaled_take.mid"
    mid.save(str(take_path))

    score = load_reference_score(fixture_dir / "05_reference.mid")
    parsed = parse_midi(take_path)
    report = analyze_midi(parsed, score=score)
    assert report.score_alignment is not None
    # Blank out bar 2 BPM to ensure BPM path breaks with a second 'M' command.
    gapped_bars = [
        replace(b, bar_bpm=None, bpm_delta_pct=None) if b.measure == 2 else b
        for b in report.score_alignment.bar_stats
    ]
    report = replace(report, score_alignment=replace(report.score_alignment, bar_stats=gapped_bars))
    html = render_html_report(parsed, report, score=score)

    assert "pitch-axis-svg" in html
    assert "zoom-bar" in html
    assert "data-jump-measure" in html
    assert "Sustain CC 64:" in html
    assert "@media print" in html
    # Two separate segments in the BPM SVG path (bar 1, gap at bar 2, bars 3-4)
    assert html.count('d="M') == 1
    d_attr = html.split('d="M', 1)[1].split('"', 1)[0]
    assert " M" in d_attr


def test_score_aligned_extra_note_uses_non_4_4_beats(tmp_path: Path) -> None:
    import mido
    from midi_practice_analyzer.align import AlignedNote

    # 3/4 score: 1 measure = 3 quarter beats
    mid = mido.MidiFile(ticks_per_beat=500)
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0))
    trk.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    for i, p in enumerate((60, 64, 67)):
        trk.append(mido.Message("note_on", note=p, velocity=78, time=0 if i == 0 else 100))
        trk.append(mido.Message("note_off", note=p, velocity=0, time=500 if i == 2 else 400))
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    p = tmp_path / "waltz.mid"
    mid.save(str(p))

    score = load_reference_score(p)
    parsed = parse_midi(p)
    report = analyze_midi(parsed, score=score)
    assert report.score_alignment is not None
    extra = AlignedNote(
        status="extra", measure=1, beat=2.5, hand=None, score_pitch=None, perf_pitch=72,
        score_onset_s=None, perf_onset_s=0.75, perf_velocity=70, timing_offset_ms=None,
    )
    from dataclasses import replace

    rep_ex = replace(
        report,
        score_alignment=replace(
            report.score_alignment,
            aligned_notes=list(report.score_alignment.aligned_notes) + [extra],
        ),
    )
    html = render_html_report(parsed, rep_ex, score=score)
    # In 3/4, beat 2.5 is (2.5 - 1.0) / 3.0 = 0.5 of the measure (mid-bar: x = 10 + 0.5 * 860 = 440.0)
    assert 'x="440.0"' in html


