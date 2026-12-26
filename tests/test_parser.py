"""Tests for midi_practice_analyzer.parser."""

from __future__ import annotations

import mido
import pytest

from midi_practice_analyzer.parser import parse_midi_file


def _build_midi(tracks: list[list[mido.BaseMessage]], tpb: int = 500) -> mido.MidiFile:
    mid = mido.MidiFile(ticks_per_beat=tpb)
    for msgs in tracks:
        t = mido.MidiTrack()
        for msg in msgs:
            t.append(msg)
        t.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(t)
    return mid


def test_vel_zero_and_note_off_pairing() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("note_on", note=60, velocity=80, time=0),
                mido.Message("note_on", note=60, velocity=0, time=250),
                mido.Message("note_on", note=64, velocity=90, time=0),
                mido.Message("note_off", note=64, velocity=32, time=500),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.notes) == 2
    n0, n1 = parsed.notes
    assert n0.pitch == 60
    assert n0.velocity == 80
    assert n0.onset_s == pytest.approx(0.0)
    assert n0.key_release_s == pytest.approx(0.25)
    assert n0.release_velocity == 0

    assert n1.pitch == 64
    assert n1.velocity == 90
    assert n1.onset_s == pytest.approx(0.25)
    assert n1.key_release_s == pytest.approx(0.75)
    assert n1.release_velocity == 32


def test_overlapping_same_pitch_retrigger_preserved() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("note_on", note=60, velocity=70, time=0),
                mido.Message("note_on", note=60, velocity=95, time=200),
                mido.Message("note_off", note=60, velocity=0, time=200),
                mido.Message("note_off", note=60, velocity=0, time=200),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.notes) == 2
    n0, n1 = parsed.notes
    assert n0.velocity == 70
    assert n0.onset_s == pytest.approx(0.0)
    assert n0.key_release_s == pytest.approx(0.4)
    assert n1.velocity == 95
    assert n1.onset_s == pytest.approx(0.2)
    assert n1.key_release_s == pytest.approx(0.6)


def test_mid_piece_tempo_map_and_time_signature() -> None:
    # 500 ticks at 120 BPM = 0.5 s; then 500 ticks at 60 BPM = 1.0 s.
    mid = _build_midi(
        [
            [
                mido.MetaMessage("time_signature", numerator=3, denominator=4, time=0),
                mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0),
                mido.Message("note_on", note=60, velocity=80, time=0),
                mido.Message("note_off", note=60, velocity=0, time=500),
                mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60), time=0),
                mido.Message("note_on", note=62, velocity=80, time=0),
                mido.Message("note_off", note=62, velocity=0, time=500),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.time_signatures) == 1
    assert (parsed.time_signatures[0].numerator, parsed.time_signatures[0].denominator) == (3, 4)
    assert len(parsed.tempo_events) == 2
    assert parsed.tempo_events[0].bpm == pytest.approx(120.0, abs=0.05)
    assert parsed.tempo_events[1].bpm == pytest.approx(60.0, abs=0.05)
    assert parsed.notes[0].duration_s == pytest.approx(0.5, abs=1e-4)
    assert parsed.notes[1].onset_s == pytest.approx(0.5, abs=1e-4)
    assert parsed.notes[1].duration_s == pytest.approx(1.0, abs=1e-4)


def test_sustain_pedal_extends_effective_release_only() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("control_change", control=64, value=127, time=0),
                mido.Message("note_on", note=60, velocity=75, time=0),
                mido.Message("note_off", note=60, velocity=0, time=200),
                mido.Message("control_change", control=64, value=0, time=800),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.pedals) == 1
    assert parsed.pedals[0].onset_s == pytest.approx(0.0)
    assert parsed.pedals[0].release_s == pytest.approx(1.0)
    note = parsed.notes[0]
    assert note.key_release_s == pytest.approx(0.2)
    assert note.pedal_release_s == pytest.approx(1.0)
    assert note.effective_duration_s == pytest.approx(1.0)


def test_dangling_note_and_pedal_flushed_cleanly() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("control_change", control=64, value=100, time=0),
                mido.Message("note_on", note=60, velocity=75, time=0),
                mido.Message("note_on", note=64, velocity=75, time=500),
                mido.Message("note_off", note=64, velocity=0, time=500),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert parsed.dangling_notes == 1
    assert parsed.dangling_pedals == 1
    assert parsed.duration_s == pytest.approx(1.0)
    n_dangling = [n for n in parsed.notes if n.pitch == 60][0]
    assert n_dangling.key_release_s == pytest.approx(1.0)
    assert parsed.pedals[0].release_s == pytest.approx(1.0)


def test_soft_and_sostenuto_pedals_parsed_and_measured() -> None:
    from midi_practice_analyzer.cli import format_report
    from midi_practice_analyzer.metrics import analyze_midi

    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("control_change", control=67, value=127, time=0),
                mido.Message("control_change", control=66, value=127, time=0),
                mido.Message("note_on", note=60, velocity=65, time=0),
                mido.Message("note_off", note=60, velocity=0, time=500),
                mido.Message("control_change", control=67, value=0, time=0),
                mido.Message("control_change", control=66, value=0, time=500),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.pedals) == 0
    assert len(parsed.soft_pedals) == 1
    assert parsed.soft_pedals[0].duration_s == pytest.approx(0.5)
    assert len(parsed.sostenuto_pedals) == 1
    assert parsed.sostenuto_pedals[0].duration_s == pytest.approx(1.0)

    report = analyze_midi(parsed)
    assert report.pedal.soft_pedal_event_count == 1
    assert report.pedal.soft_pedal_coverage_pct == pytest.approx(50.0, abs=0.5)
    assert report.pedal.sostenuto_event_count == 1
    txt = format_report(report)
    assert "Soft / Una Corda (CC 67)" in txt
    assert "Sostenuto (CC 66)" in txt


def test_zero_tick_note_pairs_cleanly_without_dangling() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("note_on", note=60, velocity=80, time=0),
                mido.Message("note_off", note=60, velocity=0, time=0),
                mido.Message("note_on", note=64, velocity=80, time=500),
                mido.Message("note_off", note=64, velocity=0, time=250),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert parsed.dangling_notes == 0
    assert len(parsed.notes) == 2
    assert parsed.notes[0].pitch == 60
    assert parsed.notes[0].key_release_s == pytest.approx(0.0)


def test_zero_tempo_and_smpte_header_guards() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=0, time=0),
                mido.Message("note_on", note=60, velocity=80, time=0),
                mido.Message("note_off", note=60, velocity=0, time=500),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert parsed.duration_s == pytest.approx(0.5)
    assert parsed.tempo_events[0].bpm == pytest.approx(120.0)

    smpte = mido.MidiFile(ticks_per_beat=-25)
    with pytest.raises(ValueError, match="SMPTE"):
        parse_midi_file(smpte)


def test_single_channel_sustain_pedal_applies_to_multi_channel_piano() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("control_change", channel=0, control=64, value=127, time=0),
                mido.Message("note_on", channel=0, note=72, velocity=80, time=0),
                mido.Message("note_off", channel=0, note=72, velocity=0, time=200),
                mido.Message("control_change", channel=0, control=64, value=0, time=800),
            ],
            [
                mido.Message("note_on", channel=1, note=48, velocity=80, time=0),
                mido.Message("note_off", channel=1, note=48, velocity=0, time=200),
            ],
        ]
    )
    parsed = parse_midi_file(mid)
    lh_note = [n for n in parsed.notes if n.channel == 1][0]
    assert lh_note.key_release_s == pytest.approx(0.2)
    assert lh_note.pedal_release_s == pytest.approx(1.0)


def test_zero_duration_pedal_ignored_and_dangling_soft_sostenuto_counted() -> None:
    mid = _build_midi(
        [
            [
                mido.MetaMessage("set_tempo", tempo=500_000, time=0),
                mido.Message("control_change", control=64, value=127, time=0),
                mido.Message("control_change", control=64, value=0, time=0),
                mido.Message("control_change", control=66, value=127, time=100),
                mido.Message("control_change", control=67, value=127, time=100),
                mido.Message("note_on", note=60, velocity=70, time=0),
                mido.Message("note_off", note=60, velocity=0, time=300),
            ]
        ]
    )
    parsed = parse_midi_file(mid)
    assert len(parsed.pedals) == 0
    assert parsed.dangling_pedals == 2

