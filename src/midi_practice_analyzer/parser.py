"""MIDI parsing and normalisation into NoteEvent and PedalEvent sequences.

Handles:
- ``note_on`` (vel > 0) paired with ``note_off`` or ``note_on`` (vel == 0)
- Overlapping same-pitch retriggers (FIFO pairing per ``(channel, pitch)``)
- Multi-track tempo maps and time signatures (exact tick-to-seconds conversion)
- Sustain pedal (CC 64) intervals with separate ``key_release_s`` and
  ``pedal_release_s`` on every note
- Graceful flushing of dangling notes or pedal holds at EOF
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path

import mido

DEFAULT_TEMPO_US_PER_BEAT = 500_000  # 120 BPM
SUSTAIN_CC = 64
SOSTENUTO_CC = 66
SOFT_CC = 67


@dataclass(frozen=True, slots=True)
class NoteEvent:
    """A single performed note with both key-off and pedal-off release times."""

    pitch: int
    velocity: int
    onset_s: float
    key_release_s: float
    pedal_release_s: float
    channel: int = 0
    track: int = 0
    release_velocity: int = 0

    @property
    def duration_s(self) -> float:
        """Duration the key was physically held down."""
        return max(0.0, self.key_release_s - self.onset_s)

    @property
    def effective_duration_s(self) -> float:
        """Duration the note rang including sustain pedal hold."""
        return max(0.0, self.pedal_release_s - self.onset_s)


@dataclass(frozen=True, slots=True)
class PedalEvent:
    """A sustain pedal (CC 64) down-to-up interval."""

    channel: int
    onset_s: float
    release_s: float
    max_value: int

    @property
    def duration_s(self) -> float:
        return max(0.0, self.release_s - self.onset_s)


@dataclass(frozen=True, slots=True)
class TempoEvent:
    """A MIDI set_tempo meta event."""

    tick: int
    time_s: float
    tempo_us_per_beat: int

    @property
    def bpm(self) -> float:
        return mido.tempo2bpm(self.tempo_us_per_beat)


@dataclass(frozen=True, slots=True)
class TimeSignatureEvent:
    """A MIDI time_signature meta event."""

    tick: int
    time_s: float
    numerator: int
    denominator: int


@dataclass(frozen=True, slots=True)
class ParsedMidi:
    """Normalised representation of a parsed MIDI file."""

    path: str | None
    ticks_per_beat: int
    duration_s: float
    notes: list[NoteEvent]
    pedals: list[PedalEvent]
    tempo_events: list[TempoEvent]
    time_signatures: list[TimeSignatureEvent]
    dangling_notes: int = 0
    dangling_pedals: int = 0
    soft_pedals: list[PedalEvent] = field(default_factory=list)
    sostenuto_pedals: list[PedalEvent] = field(default_factory=list)


@dataclass(slots=True)
class _RawNote:
    pitch: int
    velocity: int
    onset_s: float
    key_release_s: float
    channel: int
    track: int
    release_velocity: int


def _event_priority(msg: mido.BaseMessage) -> int:
    """Deterministic ordering for events sharing the exact same tick."""
    if msg.is_meta:
        if msg.type in ("set_tempo", "time_signature"):
            return 0
        return 1
    if msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
        return 2
    if msg.type == "control_change":
        return 3
    if msg.type == "note_on":
        return 4
    return 5


def _collect_timed_events(
    mid: mido.MidiFile,
) -> tuple[list[tuple[int, int, int, mido.BaseMessage]], int]:
    """Flatten all tracks into ``(abs_tick, track_idx, seq_idx, msg)`` sorted cleanly.

    Prior-tick ``note_off`` events sort before same-tick retrigger ``note_on`` events,
    while a 0-tick ``note_on`` followed immediately by its own ``note_off`` on the same
    track/tick stays paired in order so it never becomes a dangling note.
    """
    events: list[tuple[int, int, int, int, mido.BaseMessage]] = []
    max_tick = 0
    seq = 0
    for track_idx, track in enumerate(mid.tracks):
        abs_tick = 0
        same_tick_on: dict[tuple[int, int], int] = {}
        last_tick = -1
        for msg in track:
            abs_tick += msg.time
            if abs_tick != last_tick:
                same_tick_on.clear()
                last_tick = abs_tick
            prio = _event_priority(msg)
            if not msg.is_meta:
                if msg.type == "note_on" and msg.velocity > 0:
                    key = (msg.channel, msg.note)
                    same_tick_on[key] = same_tick_on.get(key, 0) + 1
                elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                    key = (msg.channel, msg.note)
                    if same_tick_on.get(key, 0) > 0:
                        same_tick_on[key] -= 1
                        prio = 5  # pair after the same-tick note_on (prio 4)
            events.append((abs_tick, prio, track_idx, seq, msg))
            seq += 1
        if abs_tick > max_tick:
            max_tick = abs_tick

    events.sort(key=lambda item: (item[0], item[1], item[3]))
    return [(t, trk, s, m) for t, _p, trk, s, m in events], max_tick


def _apply_sustain_pedal(
    raw_notes: list[_RawNote],
    pedals: list[PedalEvent],
    duration_s: float,
) -> list[NoteEvent]:
    """Compute ``pedal_release_s`` for every note without mutating key release times."""
    pedals_by_channel: dict[int, list[PedalEvent]] = defaultdict(list)
    for pedal in pedals:
        pedals_by_channel[pedal.channel].append(pedal)
    for ch_pedals in pedals_by_channel.values():
        ch_pedals.sort(key=lambda p: p.onset_s)

    note_channels = {rn.channel for rn in raw_notes}
    fallback_pedals: list[PedalEvent] | None = None
    if len(note_channels) > 1 and len(pedals_by_channel) == 1:
        fallback_pedals = next(iter(pedals_by_channel.values()))

    # Track the next onset of the same (channel, pitch) so a sustained note's
    # effective ring doesn't bleed past its own retrigger.
    next_same_pitch: list[float] = [duration_s] * len(raw_notes)
    last_onset_by_key: dict[tuple[int, int], float] = {}
    for idx in range(len(raw_notes) - 1, -1, -1):
        rn = raw_notes[idx]
        key = (rn.channel, rn.pitch)
        if key in last_onset_by_key:
            next_same_pitch[idx] = last_onset_by_key[key]
        last_onset_by_key[key] = rn.onset_s

    notes: list[NoteEvent] = []
    for idx, rn in enumerate(raw_notes):
        pedal_release_s = rn.key_release_s
        ch_pedals = pedals_by_channel.get(rn.channel) or fallback_pedals or ()
        for pedal in ch_pedals:
            if pedal.onset_s > rn.key_release_s:
                break
            if pedal.onset_s <= rn.key_release_s < pedal.release_s:
                pedal_release_s = max(
                    rn.key_release_s,
                    min(pedal.release_s, next_same_pitch[idx], duration_s),
                )
                break
        notes.append(
            NoteEvent(
                pitch=rn.pitch,
                velocity=rn.velocity,
                onset_s=rn.onset_s,
                key_release_s=rn.key_release_s,
                pedal_release_s=pedal_release_s,
                channel=rn.channel,
                track=rn.track,
                release_velocity=rn.release_velocity,
            )
        )
    return notes


def parse_midi_file(
    mid: mido.MidiFile,
    *,
    path: str | None = None,
    pedal_threshold: int = 64,
) -> ParsedMidi:
    """Parse an in-memory ``mido.MidiFile`` into a ``ParsedMidi`` object."""
    if mid.ticks_per_beat is not None and mid.ticks_per_beat < 0:
        raise ValueError(
            f"SMPTE negative ticks_per_beat ({mid.ticks_per_beat}) is not supported."
        )
    ticks_per_beat = mid.ticks_per_beat or 480
    events, max_tick = _collect_timed_events(mid)

    tempo_us = DEFAULT_TEMPO_US_PER_BEAT
    current_tick = 0
    current_time_s = 0.0

    tempo_events: list[TempoEvent] = []
    time_signatures: list[TimeSignatureEvent] = []

    open_notes: dict[tuple[int, int], deque[tuple[int, float, int]]] = defaultdict(deque)
    raw_notes: list[_RawNote] = []

    open_pedals: dict[int, tuple[float, int]] = {}
    pedals: list[PedalEvent] = []
    open_soft: dict[int, tuple[float, int]] = {}
    soft_pedals: list[PedalEvent] = []
    open_sostenuto: dict[int, tuple[float, int]] = {}
    sostenuto_pedals: list[PedalEvent] = []

    def _handle_pedal_cc(
        open_map: dict[int, tuple[float, int]],
        out_list: list[PedalEvent],
        ch: int,
        val: int,
    ) -> None:
        if val >= pedal_threshold:
            if ch in open_map:
                onset_s, max_val = open_map[ch]
                open_map[ch] = (onset_s, max(max_val, val))
            else:
                open_map[ch] = (current_time_s, val)
        elif ch in open_map:
            onset_s, max_val = open_map.pop(ch)
            if current_time_s > onset_s:
                out_list.append(
                    PedalEvent(
                        channel=ch,
                        onset_s=onset_s,
                        release_s=current_time_s,
                        max_value=max_val,
                    )
                )

    for abs_tick, track_idx, _seq, msg in events:
        if abs_tick > current_tick:
            delta_ticks = abs_tick - current_tick
            current_time_s += mido.tick2second(delta_ticks, ticks_per_beat, tempo_us)
            current_tick = abs_tick

        if msg.is_meta:
            if msg.type == "set_tempo":
                if msg.tempo <= 0:
                    continue
                tempo_us = msg.tempo
                tempo_events.append(
                    TempoEvent(tick=abs_tick, time_s=current_time_s, tempo_us_per_beat=tempo_us)
                )
            elif msg.type == "time_signature":
                time_signatures.append(
                    TimeSignatureEvent(
                        tick=abs_tick,
                        time_s=current_time_s,
                        numerator=msg.numerator,
                        denominator=msg.denominator,
                    )
                )
            continue

        if msg.type == "note_on" and msg.velocity > 0:
            key = (msg.channel, msg.note)
            open_notes[key].append((msg.velocity, current_time_s, track_idx))
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (msg.channel, msg.note)
            queue = open_notes.get(key)
            if queue:
                velocity, onset_s, orig_track = queue.popleft()
                rel_vel = msg.velocity if msg.type == "note_off" else 0
                raw_notes.append(
                    _RawNote(
                        pitch=msg.note,
                        velocity=velocity,
                        onset_s=onset_s,
                        key_release_s=current_time_s,
                        channel=msg.channel,
                        track=orig_track,
                        release_velocity=rel_vel,
                    )
                )
        elif msg.type == "control_change" and msg.control == SUSTAIN_CC:
            _handle_pedal_cc(open_pedals, pedals, msg.channel, msg.value)
        elif msg.type == "control_change" and msg.control == SOFT_CC:
            _handle_pedal_cc(open_soft, soft_pedals, msg.channel, msg.value)
        elif msg.type == "control_change" and msg.control == SOSTENUTO_CC:
            _handle_pedal_cc(open_sostenuto, sostenuto_pedals, msg.channel, msg.value)

    if max_tick > current_tick:
        current_time_s += mido.tick2second(max_tick - current_tick, ticks_per_beat, tempo_us)

    duration_s = current_time_s

    dangling_notes = 0
    for (ch, pitch), queue in open_notes.items():
        while queue:
            velocity, onset_s, orig_track = queue.popleft()
            dangling_notes += 1
            raw_notes.append(
                _RawNote(
                    pitch=pitch,
                    velocity=velocity,
                    onset_s=onset_s,
                    key_release_s=duration_s,
                    channel=ch,
                    track=orig_track,
                    release_velocity=0,
                )
            )

    dangling_pedals = 0
    for ch, (onset_s, max_val) in list(open_pedals.items()):
        dangling_pedals += 1
        pedals.append(
            PedalEvent(
                channel=ch,
                onset_s=onset_s,
                release_s=duration_s,
                max_value=max_val,
            )
        )
    for open_map, out_list in ((open_soft, soft_pedals), (open_sostenuto, sostenuto_pedals)):
        for ch, (onset_s, max_val) in list(open_map.items()):
            dangling_pedals += 1
            out_list.append(
                PedalEvent(
                    channel=ch,
                    onset_s=onset_s,
                    release_s=duration_s,
                    max_value=max_val,
                )
            )

    if not tempo_events:
        tempo_events.append(
            TempoEvent(tick=0, time_s=0.0, tempo_us_per_beat=DEFAULT_TEMPO_US_PER_BEAT)
        )

    if not time_signatures:
        time_signatures.append(
            TimeSignatureEvent(tick=0, time_s=0.0, numerator=4, denominator=4)
        )

    raw_notes.sort(key=lambda n: (n.onset_s, n.pitch, n.channel))
    pedals.sort(key=lambda p: (p.onset_s, p.channel))
    soft_pedals.sort(key=lambda p: (p.onset_s, p.channel))
    sostenuto_pedals.sort(key=lambda p: (p.onset_s, p.channel))

    notes = _apply_sustain_pedal(raw_notes, pedals, duration_s)

    return ParsedMidi(
        path=path,
        ticks_per_beat=ticks_per_beat,
        duration_s=duration_s,
        notes=notes,
        pedals=pedals,
        tempo_events=tempo_events,
        time_signatures=time_signatures,
        dangling_notes=dangling_notes,
        dangling_pedals=dangling_pedals,
        soft_pedals=soft_pedals,
        sostenuto_pedals=sostenuto_pedals,
    )


def parse_midi(path: str | Path, *, pedal_threshold: int = 64) -> ParsedMidi:
    """Load and parse a ``.mid`` file from disk."""
    file_path = Path(path)
    mid = mido.MidiFile(str(file_path))
    return parse_midi_file(mid, path=str(file_path), pedal_threshold=pedal_threshold)
