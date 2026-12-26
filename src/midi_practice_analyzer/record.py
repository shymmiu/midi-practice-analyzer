"""Optional USB-MIDI live capture using mido + python-rtmidi with monotonic timing.

Re-exports ``RecordedEvent`` and ``write_recorded_events`` from ``midi_io`` for
backward compatibility while separating pure SMF serialization from live port I/O.
"""

from __future__ import annotations

from pathlib import Path
import queue
import re
import sys
import time

import mido

from .midi_io import (
    RECORD_TEMPO_US as RECORD_TEMPO_US,
    RECORD_TPB as RECORD_TPB,
    RecordedEvent as RecordedEvent,
    _is_smf_recordable,
    write_recorded_events as write_recorded_events,
)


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
