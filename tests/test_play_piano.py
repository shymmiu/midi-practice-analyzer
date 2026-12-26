"""Tests for tools/play_piano.py channel routing and C handle cleanup."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import MagicMock

import pytest


def _load_play_mod():
    script_path = Path(__file__).resolve().parent.parent / "tools" / "play_piano.py"
    spec = importlib.util.spec_from_file_location("play_piano_test_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_channel_for_pitch_ranges() -> None:
    mod = _load_play_mod()
    assert mod._channel_for_pitch(60) == 0
    assert mod._channel_for_pitch(67) == 1
    assert mod._channel_for_pitch(80) == 2
    assert mod._channel_for_pitch(89) == 3


def test_dispatch_midi_event_broadcasts_non_note_messages() -> None:
    mod = _load_play_mod()
    lib = MagicMock()
    synth = 123

    # Program change 0xC0 -> all register channels
    lib.fluid_midi_event_get_type.return_value = 0xC0
    lib.fluid_midi_event_get_program.return_value = 4
    mod._dispatch_midi_event(lib, synth, 1)
    assert [c.args for c in lib.fluid_synth_program_change.call_args_list] == [
        (synth, ch, 4) for ch in mod.REGISTER_CHANNELS
    ]

    # Channel pressure 0xD0 -> all register channels
    lib.fluid_midi_event_get_type.return_value = 0xD0
    lib.fluid_midi_event_get_program.return_value = 72
    mod._dispatch_midi_event(lib, synth, 2)
    assert [c.args for c in lib.fluid_synth_channel_pressure.call_args_list] == [
        (synth, ch, 72) for ch in mod.REGISTER_CHANNELS
    ]

    # Pitch bend 0xE0 -> all register channels
    lib.fluid_midi_event_get_type.return_value = 0xE0
    lib.fluid_midi_event_get_pitch.return_value = 8192 + 500
    mod._dispatch_midi_event(lib, synth, 3)
    assert [c.args for c in lib.fluid_synth_pitch_bend.call_args_list] == [
        (synth, ch, 8692) for ch in mod.REGISTER_CHANNELS
    ]

    # Poly aftertouch 0xA0 -> pitch's register channel
    lib.fluid_midi_event_get_type.return_value = 0xA0
    lib.fluid_midi_event_get_key.return_value = 84  # ch 2
    lib.fluid_midi_event_get_value.return_value = 50
    mod._dispatch_midi_event(lib, synth, 4)
    lib.fluid_synth_key_pressure.assert_called_once_with(synth, 2, 84, 50)


def test_main_cleans_up_handles_on_audio_driver_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_play_mod()
    fake_sf2 = tmp_path / "fake.sf2"
    fake_sf2.write_bytes(b"RIFF")

    lib = MagicMock()
    lib.new_fluid_settings.return_value = 10
    lib.new_fluid_synth.return_value = 20
    lib.fluid_synth_sfload.return_value = 1
    lib.new_fluid_audio_driver.return_value = 0  # simulate failure

    monkeypatch.setattr(mod, "_load_fluidsynth", lambda: lib)
    rc = mod.main(["--sf2", str(fake_sf2)])
    assert rc == 1
    lib.delete_fluid_synth.assert_called_once_with(20)
    lib.delete_fluid_settings.assert_called_once_with(10)
    lib.delete_fluid_audio_driver.assert_not_called()
