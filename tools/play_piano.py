#!/usr/bin/env python3
"""Low-latency local grand piano synth using installed libfluidsynth + FluidR3_GM.sf2.

Zero extra packages required: loads ``libfluidsynth.so.3`` via ctypes, opens a
native PipeWire/PulseAudio output stream + ALSA sequencer MIDI port, and
connects automatically to the Roland UM-ONE (or any matching MIDI input).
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

DEFAULT_SF2 = Path("/usr/share/soundfonts/FluidR3_GM.sf2")
ALSA_CLIENT_ID = "midi-piano-synth"


def _load_fluidsynth() -> ctypes.CDLL:
    lib = ctypes.CDLL("libfluidsynth.so.3")
    vp = ctypes.c_void_p
    cp = ctypes.c_char_p
    ci = ctypes.c_int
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
    lib.fluid_synth_set_gain.argtypes = [vp, ctypes.c_float]
    lib.fluid_synth_set_reverb_group_roomsize.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_damp.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_width.argtypes = [vp, ci, cd]
    lib.fluid_synth_set_reverb_group_level.argtypes = [vp, ci, cd]
    lib.fluid_synth_reverb_on.argtypes = [vp, ci, ci]
    lib.fluid_synth_chorus_on.argtypes = [vp, ci, ci]

    lib.new_fluid_audio_driver.argtypes = [vp, vp]
    lib.new_fluid_audio_driver.restype = vp
    lib.delete_fluid_audio_driver.argtypes = [vp]

    lib.fluid_midi_router_handle_midi_event.argtypes = [vp, vp]
    lib.fluid_midi_router_handle_midi_event.restype = ci
    lib.fluid_synth_handle_midi_event.argtypes = [vp, vp]
    lib.fluid_synth_handle_midi_event.restype = ci

    # Pass synth MIDI handler directly via fluid_midi_event callback
    MIDI_CB = ctypes.CFUNCTYPE(ci, vp, vp)
    lib._midi_cb_type = MIDI_CB
    lib.new_fluid_midi_driver.argtypes = [vp, MIDI_CB, vp]
    lib.new_fluid_midi_driver.restype = vp
    lib.delete_fluid_midi_driver.argtypes = [vp]
    return lib


def _find_alsa_port(pattern: str) -> str | None:
    out = subprocess.check_output(["aconnect", "-l"], text=True)
    current_client: str | None = None
    regex = re.compile(pattern, re.IGNORECASE)
    for line in out.splitlines():
        m_client = re.match(r"client\s+(\d+):\s+'([^']+)'", line)
        if m_client:
            current_client = m_client.group(1) if regex.search(m_client.group(2)) else None
            continue
        if current_client is not None:
            m_port = re.match(r"\s+(\d+)\s+'([^']+)'", line)
            if m_port:
                return f"{current_client}:{m_port.group(1)}"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live grand piano synth for USB-MIDI controllers.")
    parser.add_argument("--sf2", type=Path, default=DEFAULT_SF2, help="Path to .sf2 soundfont.")
    parser.add_argument("--driver", default="pipewire", help="Audio driver (pipewire, pulseaudio, alsa).")
    parser.add_argument("--port", default=None, help="Source ALSA port (e.g. 28:0). Auto-detects UM-ONE.")
    parser.add_argument("--gain", type=float, default=0.9, help="Master synth gain (0.0-2.0). Default: 0.9.")
    parser.add_argument("--program", type=int, default=0, help="GM program (0=Acoustic Grand). Default: 0.")
    args = parser.parse_args(argv)

    if not args.sf2.exists():
        print(f"error: soundfont not found: {args.sf2}", file=sys.stderr)
        return 2

    lib = _load_fluidsynth()
    settings = lib.new_fluid_settings()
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

    # Acoustic Grand Piano on all 16 channels, subtle warm concert-hall reverb, chorus off.
    for ch in range(16):
        lib.fluid_synth_program_select(synth, ch, sfont_id, 0, int(args.program))
    lib.fluid_synth_reverb_on(synth, -1, 1)
    lib.fluid_synth_set_reverb_group_roomsize(synth, -1, 0.45)
    lib.fluid_synth_set_reverb_group_damp(synth, -1, 0.40)
    lib.fluid_synth_set_reverb_group_width(synth, -1, 0.75)
    lib.fluid_synth_set_reverb_group_level(synth, -1, 0.35)
    lib.fluid_synth_chorus_on(synth, -1, 0)

    adriver = lib.new_fluid_audio_driver(settings, synth)
    if not adriver:
        print(f"error: failed to start audio driver '{args.driver}'", file=sys.stderr)
        return 1

    def _on_midi(_data: int, event: int) -> int:
        return lib.fluid_synth_handle_midi_event(synth, event)

    midi_cb = lib._midi_cb_type(_on_midi)
    mdriver = lib.new_fluid_midi_driver(settings, midi_cb, synth)
    if not mdriver:
        print("error: failed to start ALSA sequencer MIDI driver", file=sys.stderr)
        return 1

    # Give ALSA a moment to register the new port, then connect UM-ONE -> synth.
    time.sleep(0.3)
    src_port = args.port or _find_alsa_port(r"um-one|roland|yamaha|kawai|casio|piano")
    dst_port = _find_alsa_port(re.escape(ALSA_CLIENT_ID))

    connected = False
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

    try:
        while not stop:
            time.sleep(0.2)
    finally:
        if connected and src_port and dst_port:
            subprocess.run(["aconnect", "-d", src_port, dst_port], capture_output=True)
        lib.delete_fluid_midi_driver(mdriver)
        lib.delete_fluid_audio_driver(adriver)
        lib.delete_fluid_synth(synth)
        lib.delete_fluid_settings(settings)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
