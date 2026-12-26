#!/usr/bin/env python3
"""Low-latency local grand piano synth using installed libfluidsynth + FluidR3_GM.sf2.

Zero extra packages required: loads ``libfluidsynth.so.3`` via ctypes, opens a
native PipeWire/PulseAudio output stream + ALSA sequencer MIDI port, and
connects automatically to a connected USB-MIDI controller (or any matching MIDI input).
"""

from __future__ import annotations

import argparse
import ctypes
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_SF2_CANDIDATES = (
    Path("/usr/share/soundfonts/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"),
    Path("/usr/share/sounds/sf2/default-GM.sf2"),
)
DEFAULT_SF2 = next((p for p in DEFAULT_SF2_CANDIDATES if p.exists()), DEFAULT_SF2_CANDIDATES[0])
ALSA_CLIENT_ID = "midi-piano-synth"
GEN_VOLENVRELEASE = 38  # SoundFont 2 volume envelope release time (timecents offset)

# Register-split channels for realistic acoustic grand piano damping:
#   ch 0: bass/mid  (pitch < 67, below G4)   -> crisp natural release (+350 tc)
#   ch 1: upper-mid (67 <= pitch < 80, G4-G5)-> warm singing release (+1100 tc)
#   ch 2: treble    (80 <= pitch < 89, G#5-E6)-> long gentle decay   (+2000 tc)
#   ch 3: undamped  (pitch >= 89, F6-C8)     -> no dampers (note_off ignored)
REGISTER_CHANNELS = (0, 1, 2, 3)


def _channel_for_pitch(pitch: int) -> int:
    if pitch < 67:
        return 0
    if pitch < 80:
        return 1
    if pitch < 89:
        return 2
    return 3


def _load_fluidsynth() -> ctypes.CDLL:
    try:
        lib = ctypes.CDLL("libfluidsynth.so.3")
    except OSError as exc:
        raise RuntimeError(
            "libfluidsynth.so.3 not found. Install FluidSynth + FluidR3 SoundFont "
            "(Fedora: `sudo dnf install fluidsynth fluid-soundfont-gm`; "
            "Debian/Ubuntu: `sudo apt install libfluidsynth3 fluid-soundfont-gm`; "
            "Arch: `sudo pacman -S fluidsynth soundfont-fluid`)."
        ) from exc
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    cd = ctypes.c_double

    lib.new_fluid_settings.restype = vp
    lib.delete_fluid_settings.argtypes = [vp]
    lib.fluid_settings_setstr.argtypes = [vp, cp, cp]
    lib.fluid_settings_setstr.restype = ci
    lib.fluid_settings_setint.argtypes = [vp, cp, ci]
    lib.fluid_settings_setint.restype = ci
    lib.fluid_settings_setnum.argtypes = [vp, cp, cd]
    lib.fluid_settings_setnum.restype = ci

    lib.new_fluid_synth.argtypes = [vp]
    lib.new_fluid_synth.restype = vp
    lib.delete_fluid_synth.argtypes = [vp]

    lib.fluid_synth_sfload.argtypes = [vp, cp, ci]
    lib.fluid_synth_sfload.restype = ci
    lib.fluid_synth_program_select.argtypes = [vp, ci, ci, ci, ci]
    lib.fluid_synth_program_select.restype = ci
    lib.fluid_synth_set_gain.argtypes = [vp, cf]
    lib.fluid_synth_set_gen.argtypes = [vp, ci, ci, cf]
    lib.fluid_synth_set_gen.restype = ci
    lib.fluid_synth_noteon.argtypes = [vp, ci, ci, ci]
    lib.fluid_synth_noteon.restype = ci
    lib.fluid_synth_noteoff.argtypes = [vp, ci, ci]
    lib.fluid_synth_noteoff.restype = ci
    lib.fluid_synth_cc.argtypes = [vp, ci, ci, ci]
    lib.fluid_synth_cc.restype = ci
    lib.fluid_synth_program_change.argtypes = [vp, ci, ci]
    lib.fluid_synth_program_change.restype = ci
    lib.fluid_synth_channel_pressure.argtypes = [vp, ci, ci]
    lib.fluid_synth_channel_pressure.restype = ci
    lib.fluid_synth_pitch_bend.argtypes = [vp, ci, ci]
    lib.fluid_synth_pitch_bend.restype = ci
    lib.fluid_synth_key_pressure.argtypes = [vp, ci, ci, ci]
    lib.fluid_synth_key_pressure.restype = ci
    lib.fluid_synth_set_reverb_group_roomsize.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_damp.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_width.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_level.argtypes = [vp, ci, cd]
    lib.fluid_synth_reverb_on.argtypes = [vp, ci, ci]
    lib.fluid_synth_chorus_on.argtypes = [vp, ci, ci]

    lib.new_fluid_audio_driver.argtypes = [vp, vp]
    lib.new_fluid_audio_driver.restype = vp
    lib.delete_fluid_audio_driver.argtypes = [vp]

    lib.fluid_midi_event_get_type.argtypes = [vp]
    lib.fluid_midi_event_get_type.restype = ci
    lib.fluid_midi_event_get_key.argtypes = [vp]
    lib.fluid_midi_event_get_key.restype = ci
    lib.fluid_midi_event_get_velocity.argtypes = [vp]
    lib.fluid_midi_event_get_velocity.restype = ci
    lib.fluid_midi_event_get_control.argtypes = [vp]
    lib.fluid_midi_event_get_control.restype = ci
    lib.fluid_midi_event_get_value.argtypes = [vp]
    lib.fluid_midi_event_get_value.restype = ci
    lib.fluid_midi_event_get_program.argtypes = [vp]
    lib.fluid_midi_event_get_program.restype = ci
    lib.fluid_midi_event_get_pitch.argtypes = [vp]
    lib.fluid_midi_event_get_pitch.restype = ci
    lib.fluid_synth_handle_midi_event.argtypes = [vp, vp]
    lib.fluid_synth_handle_midi_event.restype = ci

    # Pass synth MIDI handler directly via fluid_midi_event callback
    MIDI_CB = ctypes.CFUNCTYPE(ci, vp, vp)
    lib._midi_cb_type = MIDI_CB
    lib.new_fluid_midi_driver.argtypes = [vp, MIDI_CB, vp]
    lib.new_fluid_midi_driver.restype = vp
    lib.delete_fluid_midi_driver.argtypes = [vp]
    return lib


def _find_alsa_port(pattern: str, *, direction: str = "input") -> str | None:
    flag = "-i" if direction == "input" else "-o"
    out = subprocess.check_output(["aconnect", flag], text=True)
    current_client: str | None = None
    regex = re.compile(pattern, re.IGNORECASE)
    for line in out.splitlines():
        m_client = re.match(r"client\s+(\d+):\s+'([^']+)'", line)
        if m_client:
            name = m_client.group(2)
            is_through = "through" in name.lower() and "through" not in pattern.lower()
            current_client = m_client.group(1) if (regex.search(name) and not is_through) else None
            continue
        if current_client is not None:
            m_port = re.match(r"\s+(\d+)\s+'([^']+)'", line)
            if m_port:
                return f"{current_client}:{m_port.group(1)}"
    return None


def _dispatch_midi_event(lib: object, synth: int, event: int) -> int:
    """Route a FluidSynth MIDI event across register-split piano channels."""
    ev_type = lib.fluid_midi_event_get_type(event)
    if ev_type == 0x90:  # note_on
        pitch = lib.fluid_midi_event_get_key(event)
        vel = lib.fluid_midi_event_get_velocity(event)
        ch = _channel_for_pitch(pitch)
        if vel > 0:
            return lib.fluid_synth_noteon(synth, ch, pitch, vel)
        # vel == 0 is note_off; top undamped register (ch 3, F6+) rings naturally.
        if ch == 3:
            return 0
        return lib.fluid_synth_noteoff(synth, ch, pitch)
    if ev_type == 0x80:  # note_off
        pitch = lib.fluid_midi_event_get_key(event)
        ch = _channel_for_pitch(pitch)
        if ch == 3:
            return 0
        return lib.fluid_synth_noteoff(synth, ch, pitch)
    if ev_type == 0xB0:  # control_change (sustain CC 64, soft pedal CC 67, etc.)
        ctrl = lib.fluid_midi_event_get_control(event)
        val = lib.fluid_midi_event_get_value(event)
        # Forward pedal/expression CCs to all register channels; preserve our reverb send.
        if ctrl == 91:
            return 0
        for ch in REGISTER_CHANNELS:
            lib.fluid_synth_cc(synth, ch, ctrl, val)
        return 0
    if ev_type == 0xC0:  # program_change
        prog = lib.fluid_midi_event_get_program(event)
        for ch in REGISTER_CHANNELS:
            lib.fluid_synth_program_change(synth, ch, prog)
        return 0
    if ev_type == 0xD0:  # channel_pressure
        val = lib.fluid_midi_event_get_program(event)
        for ch in REGISTER_CHANNELS:
            lib.fluid_synth_channel_pressure(synth, ch, val)
        return 0
    if ev_type == 0xE0:  # pitch_bend
        val = lib.fluid_midi_event_get_pitch(event)
        for ch in REGISTER_CHANNELS:
            lib.fluid_synth_pitch_bend(synth, ch, val)
        return 0
    if ev_type == 0xA0:  # poly_aftertouch
        key = lib.fluid_midi_event_get_key(event)
        val = lib.fluid_midi_event_get_value(event)
        return lib.fluid_synth_key_pressure(synth, _channel_for_pitch(key), key, val)
    return lib.fluid_synth_handle_midi_event(synth, event)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live grand piano synth for USB-MIDI controllers.")
    parser.add_argument("--sf2", type=Path, default=DEFAULT_SF2, help="Path to .sf2 soundfont.")
    parser.add_argument("--driver", default="pipewire", help="Audio driver (pipewire, pulseaudio, alsa).")
    parser.add_argument("--port", default=None, help="Source ALSA port (e.g. 28:0). Auto-detects USB-MIDI controllers.")
    parser.add_argument("--gain", type=float, default=0.9, help="Master synth gain (0.0-2.0). Default: 0.9.")
    parser.add_argument("--reverb-level", type=float, default=0.28, help="Reverb output level (0.0-1.0). Default: 0.28.")
    parser.add_argument("--reverb-room", type=float, default=0.48, help="Reverb room size (0.0-1.0). Default: 0.48.")
    parser.add_argument("--reverb-send", type=int, default=28, help="Per-channel reverb send CC 91 (0-127). Default: 28.")
    parser.add_argument("--program", type=int, default=0, help="GM program (0=Acoustic Grand). Default: 0.")
    args = parser.parse_args(argv)

    if not args.sf2.exists():
        print(f"error: soundfont not found: {args.sf2}", file=sys.stderr)
        return 2

    try:
        lib = _load_fluidsynth()
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    settings = None
    synth = None
    adriver = None
    mdriver = None
    connected = False
    src_port: str | None = None
    dst_port: str | None = None

    try:
        settings = lib.new_fluid_settings()
        if not settings:
            print("error: failed to create FluidSynth settings", file=sys.stderr)
            return 1
        lib.fluid_settings_setstr(settings, b"audio.driver", args.driver.encode())
        lib.fluid_settings_setint(settings, b"audio.period-size", 128)
        lib.fluid_settings_setint(settings, b"audio.periods", 3)
        lib.fluid_settings_setstr(settings, b"midi.driver", b"alsa_seq")
        lib.fluid_settings_setstr(settings, b"midi.alsa_seq.id", ALSA_CLIENT_ID.encode())
        lib.fluid_settings_setint(settings, b"midi.autoconnect", 0)
        lib.fluid_settings_setnum(settings, b"synth.sample-rate", 48000.0)
        lib.fluid_settings_setnum(settings, b"synth.gain", float(args.gain))
        lib.fluid_settings_setint(settings, b"synth.polyphony", 256)

        synth = lib.new_fluid_synth(settings)
        if not synth:
            print("error: failed to create FluidSynth instance", file=sys.stderr)
            return 1

        sfont_id = lib.fluid_synth_sfload(synth, str(args.sf2).encode(), 1)
        if sfont_id < 0:
            print(f"error: failed to load soundfont: {args.sf2}", file=sys.stderr)
            return 1

        # Acoustic Grand Piano across register channels with progressive natural release
        # and lush concert-hall reverb (chorus off for natural acoustic clarity).
        release_offsets_tc = {0: 350.0, 1: 1100.0, 2: 2000.0, 3: 2400.0}
        for ch in range(16):
            lib.fluid_synth_program_select(synth, ch, sfont_id, 0, int(args.program))
            lib.fluid_synth_cc(synth, ch, 91, max(0, min(127, int(args.reverb_send))))
            if ch in release_offsets_tc:
                lib.fluid_synth_set_gen(synth, ch, GEN_VOLENVRELEASE, release_offsets_tc[ch])

        lib.fluid_synth_reverb_on(synth, -1, 1)
        lib.fluid_synth_set_reverb_group_roomsize(synth, -1, float(args.reverb_room))
        lib.fluid_synth_set_reverb_group_damp(synth, -1, 0.45)
        lib.fluid_synth_set_reverb_group_width(synth, -1, 0.72)
        lib.fluid_synth_set_reverb_group_level(synth, -1, float(args.reverb_level))
        lib.fluid_synth_chorus_on(synth, -1, 0)

        adriver = lib.new_fluid_audio_driver(settings, synth)
        if not adriver:
            print(f"error: failed to start audio driver '{args.driver}'", file=sys.stderr)
            return 1

        def _on_midi(_data: int, event: int) -> int:
            return _dispatch_midi_event(lib, synth, event)

        midi_cb = lib._midi_cb_type(_on_midi)
        mdriver = lib.new_fluid_midi_driver(settings, midi_cb, synth)
        if not mdriver:
            print("error: failed to start ALSA sequencer MIDI driver", file=sys.stderr)
            return 1

        # Give ALSA a moment to register the new port, then connect USB-MIDI input -> synth.
        time.sleep(0.3)
        src_port = args.port or _find_alsa_port(r"um-one|roland|yamaha|kawai|casio|piano", direction="input")
        dst_port = _find_alsa_port(re.escape(ALSA_CLIENT_ID), direction="output")

        if src_port and dst_port:
            res = subprocess.run(["aconnect", src_port, dst_port], capture_output=True, text=True)
            if res.returncode == 0:
                connected = True
                print(f"Connected {src_port} -> {dst_port} ({args.sf2.name}, program {args.program}, driver {args.driver})", flush=True)
            else:
                print(f"warning: aconnect {src_port} -> {dst_port} failed: {res.stderr.strip()}", flush=True)
        else:
            print(f"Ready on {dst_port or ALSA_CLIENT_ID} (no matching source port found yet)", flush=True)

        stop = False

        def _handle_signal(_sig: int, _frame: object) -> None:
            nonlocal stop
            stop = True

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

        while not stop:
            time.sleep(0.2)
    finally:
        if connected and src_port and dst_port:
            subprocess.run(["aconnect", "-d", src_port, dst_port], capture_output=True)
        if mdriver:
            lib.delete_fluid_midi_driver(mdriver)
        if adriver:
            lib.delete_fluid_audio_driver(adriver)
        if synth:
            lib.delete_fluid_synth(synth)
        if settings:
            lib.delete_fluid_settings(settings)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
