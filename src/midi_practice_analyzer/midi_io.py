"""Deterministic Standard MIDI File (SMF) event serialization helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mido

RECORD_TPB = 500  # 1 tick == 1 ms at 120 BPM (500,000 us/beat)
RECORD_TEMPO_US = 500_000

_NON_SMF_TYPES = frozenset(
    {
        "clock",
        "start",
        "continue",
        "stop",
        "active_sensing",
        "reset",
        "sysex",
        "quarter_frame",
        "songpos",
        "song_select",
        "tune_request",
    }
)


def is_smf_recordable(msg: mido.BaseMessage) -> bool:
    """Return True when a MIDI message can be safely stored inside an SMF track."""
    return (
        not msg.is_meta
        and not getattr(msg, "is_realtime", False)
        and msg.type not in _NON_SMF_TYPES
    )


_is_smf_recordable = is_smf_recordable


@dataclass(frozen=True, slots=True)
class RecordedEvent:
    """A single MIDI message stamped with elapsed monotonic seconds."""

    time_s: float
    message: mido.Message


def write_recorded_events(
    events: list[RecordedEvent],
    output_path: str | Path,
) -> Path:
    """Write timestamped ``mido.Message`` events to a deterministic ``.mid`` file.

    Automatically flushes any still-open notes or pedal holds (CC 64/66/67)
    at the end of the take so the output file has zero dangling events.
    """
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    mid = mido.MidiFile(ticks_per_beat=RECORD_TPB)
    track = mido.MidiTrack()
    track.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
    track.append(mido.MetaMessage("set_tempo", tempo=RECORD_TEMPO_US, time=0))

    ordered = sorted(events, key=lambda e: e.time_s)
    open_notes: dict[tuple[int, int], int] = {}
    open_pedals: set[tuple[int, int]] = set()  # (channel, cc)

    last_tick = 0
    for ev in ordered:
        msg = ev.message
        if not is_smf_recordable(msg):
            continue
        tick = max(last_tick, int(round(max(0.0, ev.time_s) * 1000.0)))
        track.append(msg.copy(time=tick - last_tick))
        last_tick = tick

        if msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            open_notes[key] = open_notes.get(key, 0) + 1
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            if open_notes.get(key, 0) > 1:
                open_notes[key] -= 1
            else:
                open_notes.pop(key, None)
        elif msg.type == "control_change" and msg.control in (64, 66, 67):
            pkey = (msg.channel, msg.control)
            if msg.value >= 64:
                open_pedals.add(pkey)
            else:
                open_pedals.discard(pkey)

    for (ch, pitch), count in sorted(open_notes.items()):
        for _ in range(count):
            track.append(mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0))
    for ch, cc in sorted(open_pedals):
        track.append(mido.Message("control_change", control=cc, value=0, channel=ch, time=0))

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(track)
    mid.save(str(out))
    return out
