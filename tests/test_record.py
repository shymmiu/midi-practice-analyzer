"""Tests for live MIDI capture and SMF writer (record.py)."""

from __future__ import annotations

import mido
import pytest

from midi_practice_analyzer.parser import parse_midi
from midi_practice_analyzer.record import RecordedEvent, write_recorded_events


def test_write_recorded_events_filters_realtime_and_system_common(tmp_path) -> None:
    out_mid = tmp_path / "filtered.mid"
    events = [
        RecordedEvent(0.00, mido.Message("clock")),
        RecordedEvent(0.01, mido.Message("start")),
        RecordedEvent(0.02, mido.Message("continue")),
        RecordedEvent(0.03, mido.Message("stop")),
        RecordedEvent(0.04, mido.Message("active_sensing")),
        RecordedEvent(0.05, mido.Message("reset")),
        RecordedEvent(0.06, mido.Message("tune_request")),
        RecordedEvent(0.07, mido.Message("sysex", data=(0x7E, 0x7F, 0x09, 0x01))),
        RecordedEvent(0.08, mido.Message("quarter_frame", frame_type=0, frame_value=0)),
        RecordedEvent(0.09, mido.Message("songpos", pos=0)),
        RecordedEvent(0.10, mido.Message("song_select", song=0)),
        RecordedEvent(0.20, mido.Message("note_on", note=60, velocity=84)),
        RecordedEvent(0.50, mido.Message("note_off", note=60, velocity=0)),
    ]
    write_recorded_events(events, out_mid)
    parsed = parse_midi(out_mid)
    assert len(parsed.notes) == 1
    assert parsed.notes[0].pitch == 60
    assert parsed.dangling_notes == 0
    assert parsed.dangling_pedals == 0


def test_write_recorded_events_flushes_open_pedals_and_notes(tmp_path) -> None:
    out_mid = tmp_path / "open.mid"
    events = [
        RecordedEvent(0.0, mido.Message("control_change", control=64, value=127)),
        RecordedEvent(0.0, mido.Message("control_change", control=66, value=127)),
        RecordedEvent(0.0, mido.Message("control_change", control=67, value=127)),
        RecordedEvent(0.0, mido.Message("note_on", note=64, velocity=80)),
        RecordedEvent(0.15, mido.Message("note_on", note=67, velocity=82)),
        RecordedEvent(0.3, mido.Message("control_change", control=64, value=127)),
    ]
    write_recorded_events(events, out_mid)
    parsed = parse_midi(out_mid)
    assert parsed.dangling_notes == 0
    assert parsed.dangling_pedals == 0
    assert len(parsed.notes) == 2
    assert len(parsed.pedals) == 1
    assert len(parsed.sostenuto_pedals) == 1
    assert len(parsed.soft_pedals) == 1


def test_record_live_take_callback_zero_note_timeout_and_stderr(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    import contextlib
    import mido
    from midi_practice_analyzer.record import record_live_take
    import midi_practice_analyzer.record as rec_mod

    monkeypatch.setattr(rec_mod, "select_midi_input", lambda _h=None: "FakePiano")

    @contextlib.contextmanager
    def _fake_open_input(_name, callback=None):
        assert callable(callback)
        yield object()

    monkeypatch.setattr(mido, "open_input", _fake_open_input)
    out_mid = tmp_path / "empty_take.mid"
    saved, n_ev, dur_s = record_live_take(out_mid, max_duration_s=0.02)
    assert saved == out_mid
    assert n_ev == 0
    assert dur_s == 0.0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Listening on 'FakePiano'" in captured.err
