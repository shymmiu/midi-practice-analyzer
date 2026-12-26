"""Tests for SQLite practice history (store.py) and live recorder writer (record.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mido
import pytest

from midi_practice_analyzer.align import load_reference_score
from midi_practice_analyzer.cli import main as cli_main
from midi_practice_analyzer.metrics import analyze_midi
from midi_practice_analyzer.parser import parse_midi
from midi_practice_analyzer.record import RecordedEvent, write_recorded_events
from midi_practice_analyzer.store import PracticeStore


def _load_make_fixtures():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "make_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_fixtures", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("store_fixtures")
    _load_make_fixtures().generate_all(out_dir)
    return out_dir


def test_store_log_history_and_compare_improvement(fixture_dir: Path, tmp_path: Path) -> None:
    db = tmp_path / "practice.db"
    store = PracticeStore(db)
    score = load_reference_score(fixture_dir / "05_reference.mid")

    # Take A: wrong note in m.2 + dropped note in m.3 (87.5% accuracy).
    rep_a = analyze_midi(parse_midi(fixture_dir / "05_wrong_and_dropped_note.mid"), score=score)
    rec_a = store.log_take("etude-1", rep_a, recorded_at="2026-12-23T18:00:00+00:00", note="first pass")

    # Take B: clean playthrough (100% accuracy).
    rep_b = analyze_midi(parse_midi(fixture_dir / "05_reference.mid"), score=score)
    rec_b = store.log_take("etude-1", rep_b, recorded_at="2026-12-23T18:10:00+00:00", note="clean pass")

    assert rec_a.id == 1
    assert rec_b.id == 2

    hist = store.list_takes(piece_id="etude-1")
    assert [t.id for t in hist] == [2, 1]
    assert hist[0].accuracy_pct == pytest.approx(100.0)
    assert hist[1].accuracy_pct == pytest.approx(87.5)

    comp = store.compare_takes(rec_a.id, rec_b.id)
    assert comp.accuracy_delta_pct == pytest.approx(12.5, abs=0.1)
    assert set(comp.improved_bars) == {2, 3}
    assert comp.regressed_bars == []


def test_store_score_free_logging(fixture_dir: Path, tmp_path: Path) -> None:
    store = PracticeStore(tmp_path / "practice.db")
    rep = analyze_midi(parse_midi(fixture_dir / "04_heavy_lh_balance.mid"))
    rec = store.log_take("scales", rep)
    assert rec.accuracy_pct is None
    assert rec.lh_minus_rh == pytest.approx(25.0, abs=0.1)
    assert store.get_bar_stats(rec.id) == []


def test_cli_log_history_and_compare(
    fixture_dir: Path,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    db = str(tmp_path / "cli_practice.db")
    ref = str(fixture_dir / "05_reference.mid")
    take_a = str(fixture_dir / "05_wrong_and_dropped_note.mid")

    assert cli_main(["log", take_a, "--piece", "bwv-test", "--reference", ref, "--db", db]) == 0
    assert "Logged Take #1" in capsys.readouterr().out

    assert cli_main(["log", ref, "--piece", "bwv-test", "--reference", ref, "--db", db, "--note", "fixed"]) == 0
    assert "Logged Take #2" in capsys.readouterr().out

    assert cli_main(["history", "--piece", "bwv-test", "--db", db]) == 0
    hist_out = capsys.readouterr().out
    assert "bwv-test" in hist_out
    assert "fixed" in hist_out

    assert cli_main(["compare", "1", "2", "--db", db]) == 0
    cmp_out = capsys.readouterr().out
    assert "Practice Comparison — Take #1 -> Take #2" in cmp_out
    assert "IMPROVED" in cmp_out

    assert cli_main(["compare", "1", "2", "--db", db, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["improved_bars"] == [2, 3]


def test_record_writer_flushes_dangling_notes_and_pedal(tmp_path: Path) -> None:
    out_mid = tmp_path / "live_capture.mid"
    events = [
        RecordedEvent(0.0, mido.Message("control_change", control=64, value=127)),
        RecordedEvent(0.0, mido.Message("note_on", note=60, velocity=80)),
        RecordedEvent(0.015, mido.Message("note_on", note=64, velocity=82)),
        RecordedEvent(0.400, mido.Message("note_off", note=60, velocity=0)),
        # Note 64 and sustain pedal intentionally left open at end of take!
    ]
    write_recorded_events(events, out_mid)
    parsed = parse_midi(out_mid)
    assert parsed.dangling_notes == 0
    assert parsed.dangling_pedals == 0
    assert len(parsed.notes) == 2
    assert len(parsed.pedals) == 1
    assert parsed.notes[0].key_release_s == pytest.approx(0.4, abs=0.005)
    assert parsed.notes[1].key_release_s == pytest.approx(0.4, abs=0.005)


def test_store_in_memory_and_limit_zero(fixture_dir: Path) -> None:
    score = load_reference_score(fixture_dir / "05_reference.mid")
    rep_a = analyze_midi(parse_midi(fixture_dir / "05_wrong_and_dropped_note.mid"), score=score)
    rep_b = analyze_midi(parse_midi(fixture_dir / "05_reference.mid"), score=score)

    with PracticeStore(":memory:") as store:
        rec_a = store.log_take("mem-piece", rep_a, note="first")
        rec_b = store.log_take("mem-piece", rep_b, note="second")
        assert store.list_takes(piece_id="mem-piece", limit=0) == []
        hist = store.list_takes(piece_id="mem-piece")
        assert [t.id for t in hist] == [rec_b.id, rec_a.id]
        comp = store.compare_takes(rec_a.id, rec_b.id)
        assert comp.accuracy_delta_pct == pytest.approx(12.5, abs=0.1)


def test_store_v0_migration_crud_and_compare_warnings(fixture_dir: Path, tmp_path: Path) -> None:
    import sqlite3

    db = tmp_path / "legacy_v0.db"
    # Create an old v0 schema (user_version == 0, missing v2 columns) with 1 row.
    with sqlite3.connect(str(db)) as conn:
        conn.executescript(
            """
            CREATE TABLE takes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                piece_id TEXT NOT NULL,
                recorded_at TEXT NOT NULL,
                midi_path TEXT,
                reference_path TEXT,
                duration_s REAL NOT NULL,
                note_count INTEGER NOT NULL,
                target_bpm REAL,
                median_bpm REAL NOT NULL,
                ioi_cv REAL NOT NULL,
                velocity_std REAL NOT NULL,
                lh_minus_rh REAL,
                balance_source TEXT NOT NULL,
                sloppy_chords INTEGER NOT NULL,
                pedal_bleeds INTEGER NOT NULL,
                accuracy_pct REAL,
                matched_count INTEGER,
                wrong_count INTEGER,
                missed_count INTEGER,
                extra_count INTEGER,
                mean_abs_timing_ms REAL,
                note TEXT,
                report_json TEXT NOT NULL
            );
            CREATE TABLE take_bars (
                take_id INTEGER NOT NULL REFERENCES takes(id) ON DELETE CASCADE,
                measure INTEGER NOT NULL,
                matched_count INTEGER NOT NULL,
                wrong_count INTEGER NOT NULL,
                missed_count INTEGER NOT NULL,
                extra_count INTEGER NOT NULL,
                bar_bpm REAL,
                bpm_delta_pct REAL,
                mean_abs_timing_ms REAL,
                velocity_std REAL,
                problem_score REAL NOT NULL,
                reasons_json TEXT NOT NULL,
                PRIMARY KEY (take_id, measure)
            );
            INSERT INTO takes (
                piece_id, recorded_at, duration_s, note_count, median_bpm, ioi_cv,
                velocity_std, balance_source, sloppy_chords, pedal_bleeds, report_json
            ) VALUES ('old-piece', '2026-01-01T00:00:00+00:00', 4.0, 8, 120.0, 0.02, 3.0, 'pitch_split', 0, 0, '{}');
            """
        )
    conn.close()

    score = load_reference_score(fixture_dir / "05_reference.mid")
    rep = analyze_midi(parse_midi(fixture_dir / "05_reference.mid"), score=score)
    with PracticeStore(db) as store:
        assert store.list_pieces() == ["old-piece"]
        rec2 = store.log_take("new-piece", rep, note="v2 row")
        assert rec2.ioi_filtered_cv is not None
        assert store.list_pieces() == ["new-piece", "old-piece"]
        assert store.update_note(rec2.id, "updated note") is True
        assert store.get_take(rec2.id).note == "updated note"

        comp = store.compare_takes(1, rec2.id)
        assert any("different piece IDs" in w for w in comp.warnings)
        assert any("Reference scores differ" in w for w in comp.warnings)

        assert store.delete_take(1) is True
        assert store.get_take(1) is None
