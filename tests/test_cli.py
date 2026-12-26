"""Tests for CLI input validation, error codes, and JSON output purity."""

from __future__ import annotations

import json
from pathlib import Path

import mido
import pytest

from midi_practice_analyzer.align import parse_bar_range
from midi_practice_analyzer.cli import main as cli_main
import midi_practice_analyzer.cli as cli_mod
from midi_practice_analyzer.record import RecordedEvent, write_recorded_events


def _make_simple_mid(path: Path) -> Path:
    events = [
        RecordedEvent(0.0, mido.Message("note_on", note=60, velocity=80)),
        RecordedEvent(0.3, mido.Message("note_off", note=60, velocity=0)),
        RecordedEvent(0.5, mido.Message("note_on", note=64, velocity=82)),
        RecordedEvent(0.8, mido.Message("note_off", note=64, velocity=0)),
    ]
    return write_recorded_events(events, path)


def test_parse_bar_range_validation() -> None:
    assert parse_bar_range("4") == (4, 4)
    assert parse_bar_range(" 2-8 ") == (2, 8)
    for bad in ("", "0", "0-4", "5-2", "1-2-3", "a-b", "-3", "3-"):
        with pytest.raises(ValueError):
            parse_bar_range(bad)


def test_cli_rejects_directory_and_corrupt_midi(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["analyze", str(tmp_path)])
    assert rc == 2
    assert "error:" in capsys.readouterr().err

    bad = tmp_path / "corrupt.mid"
    bad.write_bytes(b"NOT_A_MIDI_FILE")
    rc = cli_main(["analyze", str(bad)])
    assert rc == 2
    assert "error:" in capsys.readouterr().err


def test_cli_rejects_invalid_subdivision_and_bars(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    mid = _make_simple_mid(tmp_path / "simple.mid")
    rc = cli_main(["analyze", str(mid), "--subdivision", "0"])
    assert rc == 2
    assert "subdivision" in capsys.readouterr().err

    for bad_bars in ("1-2-3", "5-2"):
        rc = cli_main(["analyze", str(mid), "--reference", str(mid), "--bars", bad_bars])
        assert rc == 2
        assert "bar range" in capsys.readouterr().err.lower()


def test_cli_record_json_stdout_is_pure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    saved_mid = _make_simple_mid(tmp_path / "rec.mid")
    db = tmp_path / "rec.db"
    html = tmp_path / "rec.html"

    monkeypatch.setattr(cli_mod, "record_live_take", lambda *_a, **_kw: (saved_mid, 4, 0.8))
    rc = cli_main(
        [
            "record",
            "--out",
            str(saved_mid),
            "--log",
            "--piece",
            "test-piece",
            "--db",
            str(db),
            "--html",
            str(html),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)
    assert data["note_count"] == 2
    assert "Saved" in captured.err
    assert "Logged Take #" in captured.err
    assert "Wrote HTML report:" in captured.err

    # 0-event take under --json emits valid JSON too.
    monkeypatch.setattr(cli_mod, "record_live_take", lambda *_a, **_kw: (saved_mid, 0, 0.0))
    rc = cli_main(["record", "--out", str(saved_mid), "--json"])
    assert rc == 0
    data0 = json.loads(capsys.readouterr().out)
    assert data0["event_count"] == 0
    assert data0["report"] is None


def test_cli_history_missing_db_does_not_create_file(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = tmp_path / "nonexistent" / "practice.db"
    rc = cli_main(["history", "--db", str(db), "--json"])
    assert rc == 0
    assert json.loads(capsys.readouterr().out) == []
    assert not db.exists()


def test_cli_version_recommend_and_compare_only_a_b(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from midi_practice_analyzer.cli import format_comparison
    from midi_practice_analyzer.store import PracticeStore
    from midi_practice_analyzer.metrics import analyze_midi
    from midi_practice_analyzer.align import load_reference_score, slice_reference_score
    from midi_practice_analyzer.parser import parse_midi

    with pytest.raises(SystemExit) as exc:
        cli_main(["--version"])
    assert exc.value.code == 0
    assert "0.4.0" in capsys.readouterr().out

    # Create a 2-bar ref and test recommend CLI
    ref_dir = tmp_path / "scores"
    ref_dir.mkdir()
    ref_mid = ref_dir / "piece_a.mid"
    write_recorded_events(
        [
            RecordedEvent(0.0, mido.Message("note_on", note=60, velocity=80)),
            RecordedEvent(0.4, mido.Message("note_off", note=60, velocity=0)),
            RecordedEvent(0.5, mido.Message("note_on", note=64, velocity=80)),
            RecordedEvent(0.9, mido.Message("note_off", note=64, velocity=0)),
            RecordedEvent(2.0, mido.Message("note_on", note=67, velocity=80)),
            RecordedEvent(2.4, mido.Message("note_off", note=67, velocity=0)),
            RecordedEvent(2.5, mido.Message("note_on", note=72, velocity=80)),
            RecordedEvent(2.9, mido.Message("note_off", note=72, velocity=0)),
        ],
        ref_mid,
    )
    rc = cli_main(["recommend", str(ref_mid), "--scores-dir", str(ref_dir), "--json"])
    assert rc == 0
    recs = json.loads(capsys.readouterr().out)["recommendations"]
    assert recs[0]["name"] == "piece_a.mid"

    # format_comparison displays ONLY A / ONLY B rows instead of empty table
    full_sc = load_reference_score(ref_mid)
    b1_sc = slice_reference_score(full_sc, 1, 1)
    parsed = parse_midi(ref_mid)
    with PracticeStore(":memory:") as store:
        ra = store.log_take("p1", analyze_midi(parsed, score=b1_sc, excerpt=False))
        rb = store.log_take("p2", analyze_midi(parsed, score=full_sc, excerpt=False))
        comp = store.compare_takes(ra.id, rb.id)
    text = format_comparison(comp)
    assert "WARNING:" in text
    assert "ONLY B" in text
