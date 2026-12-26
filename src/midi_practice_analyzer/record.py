"""Optional USB-MIDI live capture using mido + python-rtmidi with monotonic timing.

Separates pure event-stream-to-SMF writing (``write_recorded_events``) from live
port I/O so the recording encoder stays 100% unit-testable without hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import queue
import re
import sys
import time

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


def _is_smf_recordable(msg: mido.BaseMessage) -> bool:
    """Return True when a MIDI message can be safely stored inside an SMF track."""
    return (
        not msg.is_meta
        and not getattr(msg, "is_realtime", False)
        and msg.type not in _NON_SMF_TYPES
    )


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

    Automatically flushes any still-open notes or sustain pedal (CC 64) holds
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
        if not _is_smf_recordable(msg):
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

    # Cleanly release any still-held notes/pedals at end of take.
    for (ch, pitch), count in sorted(open_notes.items()):
        for _ in range(count):
            track.append(mido.Message("note_off", note=pitch, velocity=0, channel=ch, time=0))
    for ch, cc in sorted(open_pedals):
        track.append(mido.Message("control_change", control=cc, value=0, channel=ch, time=0))

    track.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(track)
    mid.save(str(out))
    return out


def list_midi_inputs() -> list[str]:
    """Return available MIDI input port names (requires optional ``python-rtmidi``)."""
    try:
        return list(mido.get_input_names())
    except Exception as exc:
        raise RuntimeError(
            f"Unable to list MIDI inputs ({exc}). Live MIDI capture requires the optional "
            "[live] extra (`pip install python-rtmidi`)."
        ) from exc


def select_midi_input(port_hint: str | None = None) -> str:
    """Pick a MIDI input port matching ``port_hint`` or common piano controllers."""
    ports = list_midi_inputs()
    if not ports:
        raise RuntimeError("No USB-MIDI input ports detected.")
    if port_hint:
        for p in ports:
            if port_hint.lower() in p.lower():
                return p
        raise RuntimeError(f"No MIDI input matching '{port_hint}'. Available: {ports}")
    preferred = re.compile(r"um-one|roland|yamaha|kawai|casio|piano|midi", re.IGNORECASE)
    for p in ports:
        if preferred.search(p) and "through" not in p.lower():
            return p
    return ports[0]


def record_live_take(
    output_path: str | Path,
    *,
    port_name: str | None = None,
    max_duration_s: float | None = None,
    idle_stop_s: float | None = None,
) -> tuple[Path, int, float]:
    """Record live USB-MIDI input using monotonic timestamps until Ctrl-C (or stop condition).

    Returns ``(output_path, event_count, duration_s)``.
    """
    chosen = select_midi_input(port_name)
    events: list[RecordedEvent] = []
    inbox: queue.SimpleQueue[tuple[float, mido.BaseMessage]] = queue.SimpleQueue()
    listen_start = time.monotonic()
    start_mono: float | None = None
    last_event_mono: float | None = None

    def _on_msg(msg: mido.BaseMessage) -> None:
        if _is_smf_recordable(msg):
            inbox.put((time.monotonic(), msg))

    print(f"Listening on '{chosen}' — play to start, press Ctrl-C to stop.", file=sys.stderr, flush=True)
    with mido.open_input(chosen, callback=_on_msg):
        try:
            while True:
                now = time.monotonic()
                while True:
                    try:
                        t_mono, msg = inbox.get_nowait()
                    except queue.Empty:
                        break
                    if start_mono is None:
                        start_mono = t_mono
                        print("Recording started…", file=sys.stderr, flush=True)
                    last_event_mono = t_mono
                    events.append(RecordedEvent(time_s=max(0.0, t_mono - start_mono), message=msg))

                if max_duration_s is not None:
                    ref_start = start_mono if start_mono is not None else listen_start
                    if (now - ref_start) >= max_duration_s:
                        break
                if (
                    start_mono is not None
                    and idle_stop_s is not None
                    and last_event_mono is not None
                    and (now - last_event_mono) >= idle_stop_s
                ):
                    break
                time.sleep(0.005)
        except KeyboardInterrupt:
            pass

    duration_s = events[-1].time_s if events else 0.0
    saved = write_recorded_events(events, output_path)
    return saved, len(events), duration_s
