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

