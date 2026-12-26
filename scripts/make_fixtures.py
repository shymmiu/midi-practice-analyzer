#!/usr/bin/env python3
"""Generate deterministic synthetic .mid fixtures with known injected defects.

Uses ``ticks_per_beat = 500`` so that at 120 BPM (500,000 us/beat),
1 tick equals exactly 1 ms.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import mido

TPB = 500  # 1 tick == 1 ms at 120 BPM
BPM_120_TEMPO = mido.bpm2tempo(120)


def _events_to_track(
    raw_events: list[tuple[int, mido.BaseMessage]],
) -> mido.MidiTrack:
    """Convert absolute-tick events into a delta-time ``MidiTrack``."""
    # Sort meta events before note_off before cc before note_on at equal ticks.
    def _key(item: tuple[int, mido.BaseMessage]) -> tuple[int, int]:
        tick, msg = item
        if msg.is_meta:
            prio = 0
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            prio = 1
        elif msg.type == "control_change":
            prio = 2
        else:
            prio = 3
        return (tick, prio)

    track = mido.MidiTrack()
    last_tick = 0
    for tick, msg in sorted(raw_events, key=_key):
        delta = max(0, tick - last_tick)
        track.append(msg.copy(time=delta))
        last_tick = tick
    track.append(mido.MetaMessage("end_of_track", time=0))
    return track


def _add_note(
    events: list[tuple[int, mido.BaseMessage]],
    pitch: int,
    velocity: int,
    start_tick: int,
    dur_ticks: int,
    *,
    channel: int = 0,
    use_vel_zero: bool = False,
) -> None:
    events.append((start_tick, mido.Message("note_on", note=pitch, velocity=velocity, channel=channel)))
    if use_vel_zero:
        events.append((start_tick + dur_ticks, mido.Message("note_on", note=pitch, velocity=0, channel=channel)))
    else:
        events.append((start_tick + dur_ticks, mido.Message("note_off", note=pitch, velocity=0, channel=channel)))


def _add_chord(
    events: list[tuple[int, mido.BaseMessage]],
    pitches: list[int],
    velocities: list[int] | int,
    start_tick: int,
    dur_ticks: int,
    *,
    offsets: list[int] | None = None,
    channel: int = 0,
) -> None:
    vels = [velocities] * len(pitches) if isinstance(velocities, int) else velocities
    offs = [0] * len(pitches) if offsets is None else offsets
    for pitch, vel, off in zip(pitches, vels, offs, strict=False):
        _add_note(events, pitch, vel, start_tick + off, max(50, dur_ticks - off), channel=channel)


def _write_midi(path: Path, events: list[tuple[int, mido.BaseMessage]]) -> Path:
    mid = mido.MidiFile(ticks_per_beat=TPB)
    mid.tracks.append(_events_to_track(events))
    mid.save(str(path))
    return path


def make_baseline_clean(out_dir: Path) -> Path:
    """Steady 120 BPM chorale: balanced hands, tight chords, clean pedal changes."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    progression = [
        ([48, 55], [60, 64, 67]),  # C
        ([45, 52], [60, 64, 69]),  # Am
        ([41, 48], [60, 65, 69]),  # F
        ([43, 50], [62, 67, 71]),  # G
    ]
    tick = 0
    for lh, rh in progression:
        events.append((tick, mido.Message("control_change", control=64, value=127, channel=0)))
        for beat in range(4):
            bt = tick + beat * TPB
            _add_chord(events, lh, 74, bt, 420, offsets=[0, 3])
            _add_chord(events, rh, 76, bt, 420, offsets=[2, 4, 6])
        events.append((tick + 4 * TPB - 40, mido.Message("control_change", control=64, value=0, channel=0)))
        tick += 4 * TPB
    return _write_midi(out_dir / "01_baseline_clean.mid", events)


def make_tempo_rush(out_dir: Path) -> Path:
    """8 bars at 120 BPM with a +15% rush (138 BPM) during bars 3-5."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (8 * TPB, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(138))),
        (20 * TPB, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
    ]
    scale = [60, 62, 64, 65, 67, 65, 64, 62]
    for beat in range(32):
        pitch = scale[beat % len(scale)]
        _add_note(events, pitch, 76, beat * TPB, 420)
    return _write_midi(out_dir / "02_tempo_rush.mid", events)


def make_uneven_sixteenths(out_dir: Path) -> Path:
    """4 bars of 16th notes with strong thumb/weak-finger velocity & IOI unevenness."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    pattern = [60, 62, 64, 67]
    vel_pattern = [106, 56, 94, 58]
    ioi_offsets = [0, 18, 0, -18]  # ms at 120 BPM (1 tick = 1 ms)
    step = TPB // 4  # 125 ticks = 125 ms
    for i in range(65):
        idx = i % 4
        start = i * step + ioi_offsets[idx]
        start = max(0, start)
        _add_note(events, pattern[idx], vel_pattern[idx], start, 95)
    return _write_midi(out_dir / "03_uneven_sixteenths.mid", events)


def make_heavy_lh_balance(out_dir: Path) -> Path:
    """Two-handed passage with LH velocity +25 above RH (95 vs 70)."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    lh_notes = [48, 55, 45, 52, 41, 48, 43, 50]
    rh_notes = [64, 67, 69, 64, 65, 69, 67, 71]
    for i in range(16):
        bt = i * TPB
        _add_note(events, lh_notes[i % len(lh_notes)], 95, bt, 420)
        _add_note(events, rh_notes[i % len(rh_notes)], 70, bt, 420)
    return _write_midi(out_dir / "04_heavy_lh_balance.mid", events)


def make_wrong_and_dropped_note(out_dir: Path) -> tuple[Path, Path]:
    """Reference score plus take with one wrong note and one dropped note."""
    melody = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 71, 69, 67, 60]

    ref_events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    take_events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]

    for i, pitch in enumerate(melody):
        bt = i * TPB
        _add_note(ref_events, pitch, 75, bt, 420)
        if i == 11:
            # Dropped note (C5 in bar 3, beat 4).
            continue
        played_pitch = 66 if i == 6 else pitch  # Wrong note at bar 2, beat 3 (F#4 vs E4)
        _add_note(take_events, played_pitch, 75, bt, 420)

    ref_path = _write_midi(out_dir / "05_reference.mid", ref_events)
    take_path = _write_midi(out_dir / "05_wrong_and_dropped_note.mid", take_events)
    return ref_path, take_path


def make_sloppy_vs_tight_chords(out_dir: Path) -> Path:
    """Alternating tight chords (9 ms spread) and sloppy chords (85 ms spread)."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    chords = [
        ([48, 60, 64, 67], [0, 3, 6, 9]),     # tight (9 ms)
        ([45, 60, 64, 69], [0, 28, 57, 85]),  # sloppy (85 ms)
        ([41, 60, 65, 69], [0, 2, 5, 8]),     # tight (8 ms)
        ([43, 62, 67, 71], [0, 28, 56, 85]),  # sloppy (85 ms)
        ([48, 60, 64, 67], [0, 3, 6, 9]),     # tight (9 ms)
        ([43, 62, 67, 71], [0, 4, 7, 10]),    # tight (10 ms)
    ]
    for i, (pitches, offsets) in enumerate(chords):
        _add_chord(events, pitches, 76, i * (2 * TPB), 700, offsets=offsets)
    return _write_midi(out_dir / "06_sloppy_vs_tight_chords.mid", events)


def make_pedal_bleed(out_dir: Path) -> Path:
    """Clean pedal change followed by sustain pedal held across C -> G shift."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    # Bar 1 (0..2000): C major, pedal cleanly released before Bar 2.
    events.append((0, mido.Message("control_change", control=64, value=127, channel=0)))
    _add_chord(events, [48, 55, 60, 64, 67], 76, 0, 1800)
    events.append((1900, mido.Message("control_change", control=64, value=0, channel=0)))

    # Bar 2 (2000..4000): F major, pedal cleanly released before Bar 3.
    events.append((2000, mido.Message("control_change", control=64, value=127, channel=0)))
    _add_chord(events, [41, 48, 60, 65, 69], 76, 2000, 1800)
    events.append((3900, mido.Message("control_change", control=64, value=0, channel=0)))

    # Bar 3-4 (4000..8000): C major -> G major with pedal HELD continuously across change!
    events.append((4000, mido.Message("control_change", control=64, value=127, channel=0)))
    _add_chord(events, [48, 55, 60, 64, 67], 76, 4000, 1800)
    _add_chord(events, [43, 50, 59, 62, 67], 76, 6000, 1800)
    events.append((7900, mido.Message("control_change", control=64, value=0, channel=0)))
    return _write_midi(out_dir / "07_pedal_bleed.mid", events)


def make_waltz_3_4(out_dir: Path) -> Path:
    """2 bars of clean 3/4 waltz accompaniment for non-4/4 meter testing."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=3, denominator=4)),
    ]
    for bar in range(2):
        base = bar * 3 * TPB
        _add_note(events, 48 if bar == 0 else 43, 80, base, 450)
        _add_chord(events, [60, 64, 67] if bar == 0 else [59, 62, 67], 68, base + TPB, 420)
        _add_chord(events, [60, 64, 67] if bar == 0 else [59, 62, 67], 68, base + 2 * TPB, 420)
    return _write_midi(out_dir / "08_waltz_3_4.mid", events)


def make_compound_6_8(out_dir: Path) -> Path:
    """2 bars of clean 6/8 eighth-note figure for compound-meter testing."""
    events: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=BPM_120_TEMPO)),
        (0, mido.MetaMessage("time_signature", numerator=6, denominator=8)),
    ]
    pitches = [60, 64, 67, 72, 67, 64] * 2
    step = TPB // 2
    for idx, p in enumerate(pitches):
        _add_note(events, p, 74, idx * step, int(step * 0.85))
    return _write_midi(out_dir / "09_compound_6_8.mid", events)


def make_sample_musicxml(out_dir: Path) -> Path:
    """Minimal 2-bar grand-staff MusicXML fixture."""
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time><staves>2</staves></attributes>
      <direction><sound tempo="120"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
    </measure>
    <measure number="2">
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>4</duration><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""
    out = out_dir / "sample_grand_staff.musicxml"
    out.write_text(xml, encoding="utf-8")
    return out


def generate_extended(out_dir: Path) -> list[Path]:
    """Generate optional extended meter & MusicXML fixtures into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        make_waltz_3_4(out_dir),
        make_compound_6_8(out_dir),
        make_sample_musicxml(out_dir),
    ]


def generate_all(out_dir: Path) -> list[Path]:
    """Generate every synthetic fixture into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path, take_path = make_wrong_and_dropped_note(out_dir)
    return [
        make_baseline_clean(out_dir),
        make_tempo_rush(out_dir),
        make_uneven_sixteenths(out_dir),
        make_heavy_lh_balance(out_dir),
        ref_path,
        take_path,
        make_sloppy_vs_tight_chords(out_dir),
        make_pedal_bleed(out_dir),
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic MIDI practice fixtures.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "fixtures",
        help="Output directory for generated .mid files (default: ./fixtures).",
    )
    args = parser.parse_args(argv)
    paths = generate_all(args.out_dir)
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
