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
