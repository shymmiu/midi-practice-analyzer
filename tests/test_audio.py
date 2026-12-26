"""Tests for the acoustic audio-to-MIDI prototype (audio.py + CLI transcribe)."""

from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np
import pytest

from midi_practice_analyzer.audio import transcribe_wav_to_midi
from midi_practice_analyzer.cli import main as cli_main
from midi_practice_analyzer.parser import parse_midi


def _synth_piano_wav(
    path: Path,
    notes: list[tuple[int, float, float, float]],  # (pitch, start_s, dur_s, amp)
    *,
    sr: int = 44100,
) -> Path:
    """Synthesise a clean harmonic piano-like PCM-16 .wav fixture."""
    total_s = max(st + dur for _, st, dur, _ in notes) + 0.35
    buf = np.zeros(int(total_s * sr), dtype=np.float64)

    for pitch, start_s, dur_s, amp in notes:
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        i0 = int(start_s * sr)
        n_samp = int(dur_s * sr)
        t = np.arange(n_samp, dtype=np.float64) / sr
        # Fast attack (8 ms) + natural exponential decay + smooth release
        attack = np.minimum(1.0, t / 0.008)
        decay = np.exp(-3.2 * t)
        rel_n = min(n_samp, int(0.03 * sr))
        env = attack * decay
        if rel_n > 0:
            env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)

        # Piano-like harmonic series (fundamental + softer 2nd/3rd partials)
        sig = (
            1.0 * np.sin(2.0 * np.pi * f0 * t)
            + 0.35 * np.sin(2.0 * np.pi * 2.0 * f0 * t)
            + 0.15 * np.sin(2.0 * np.pi * 3.0 * f0 * t)
        )
        end = min(buf.size, i0 + n_samp)
        buf[i0:end] += amp * env[: end - i0] * sig[: end - i0]

    peak = float(np.max(np.abs(buf)))
    if peak > 0:
        buf = (buf / peak) * 0.9
    pcm = (buf * 32767.0).astype("<i2")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def test_transcribe_melody_suppresses_harmonic_ghosts(tmp_path: Path) -> None:
    expected = [
        (60, 0.15, 0.42, 0.85),  # C4
        (62, 0.65, 0.42, 0.80),  # D4
        (64, 1.15, 0.42, 0.90),  # E4
        (67, 1.65, 0.45, 0.85),  # G4
    ]
    wav_path = _synth_piano_wav(tmp_path / "melody.wav", expected)
    out_mid = tmp_path / "melody.mid"

    saved, notes, backend = transcribe_wav_to_midi(wav_path, out_mid, backend="dsp")
    assert backend == "dsp"
    assert saved.exists()
    assert [n.pitch for n in notes] == [60, 62, 64, 67]

    for exp, got in zip(expected, notes, strict=False):
        assert abs(got.onset_s - exp[1]) < 0.035

    parsed = parse_midi(saved)
    assert [n.pitch for n in parsed.notes] == [60, 62, 64, 67]


def test_transcribe_polyphonic_chord(tmp_path: Path) -> None:
    chord = [
        (60, 0.20, 0.65, 0.8),  # C4
        (64, 0.20, 0.65, 0.8),  # E4
        (67, 0.20, 0.65, 0.8),  # G4
    ]
    wav_path = _synth_piano_wav(tmp_path / "chord.wav", chord)
    out_mid = tmp_path / "chord.mid"

    _saved, notes, _backend = transcribe_wav_to_midi(wav_path, out_mid, backend="dsp")
    assert sorted(n.pitch for n in notes) == [60, 64, 67]


def test_cli_transcribe_and_analyze_json(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    wav_path = _synth_piano_wav(
        tmp_path / "scale.wav",
        [(60, 0.10, 0.35, 0.8), (62, 0.60, 0.35, 0.8), (64, 1.10, 0.35, 0.8), (65, 1.60, 0.35, 0.8)],
    )
    out_mid = tmp_path / "scale.mid"

    rc = cli_main(
        ["transcribe", str(wav_path), "--out", str(out_mid), "--backend", "dsp", "--analyze", "--json"]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["backend"] == "dsp"
    assert payload["report"]["note_count"] == 4
    assert payload["report"]["tempo"]["median_bpm"] == pytest.approx(120.0, abs=4.0)


def test_dsp_backend_rejects_non_wav(tmp_path: Path) -> None:
    mp3 = tmp_path / "song.mp3"
    mp3.write_bytes(b"fake")
    with pytest.raises(ValueError, match=r"\.wav"):
        transcribe_wav_to_midi(mp3, tmp_path / "out.mid", backend="dsp")


def _write_float32_wav(path: Path, samples: np.ndarray, sr: int = 44100) -> Path:
    import struct

    pcm = samples.astype("<f4").tobytes()
    fmt_chunk = struct.pack("<HHIIHH", 3, 1, sr, sr * 4, 4, 32)
    header = (
        b"RIFF"
        + struct.pack("<I", 4 + 8 + len(fmt_chunk) + 8 + len(pcm))
        + b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_chunk))
        + fmt_chunk
        + b"data"
        + struct.pack("<I", len(pcm))
        + pcm
    )
    path.write_bytes(header)
    return path


def test_read_ieee_float32_wav_and_corrupt_wav_raises_value_error(tmp_path: Path) -> None:
    from midi_practice_analyzer.audio import read_wav_mono

    sr = 44100
    t = np.arange(int(0.5 * sr), dtype=np.float64) / sr
    sig = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    wav_path = _write_float32_wav(tmp_path / "float32.wav", sig, sr=sr)
    arr, got_sr = read_wav_mono(wav_path)
    assert got_sr == sr
    assert arr.dtype == np.float32
    assert float(np.max(np.abs(arr))) == pytest.approx(1.0, abs=1e-4)

    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"NOT_A_WAV")
    with pytest.raises(ValueError):
        read_wav_mono(bad)


def test_transcribe_stretched_treble_and_ff_to_pp_and_octave_chord(tmp_path: Path) -> None:
    from midi_practice_analyzer.audio import transcribe_audio_dsp

    sr = 44100
    # C4 + C7 stretched +25 cents (Railsback tuning)
    t = np.arange(int(0.8 * sr), dtype=np.float64) / sr
    env = np.minimum(1.0, t / 0.008) * np.exp(-3.0 * t)
    f_c4 = 440.0 * (2.0 ** ((60 - 69) / 12.0))
    f_c7_stretched = 440.0 * (2.0 ** ((96 - 69) / 12.0)) * (2.0 ** (25.0 / 1200.0))
    sig_treble = (0.8 * np.sin(2 * np.pi * f_c4 * t) + 0.7 * np.sin(2 * np.pi * f_c7_stretched * t)) * env
    notes_treble = transcribe_audio_dsp(sig_treble.astype(np.float32), sr)
    assert 60 in {n.pitch for n in notes_treble}
    assert 96 in {n.pitch for n in notes_treble}

    # ff C4 (1.0) followed by pp E4 (0.05)
    wav_dyn = _synth_piano_wav(
        tmp_path / "dyn.wav",
        [(60, 0.10, 0.35, 1.0), (64, 0.65, 0.35, 0.05)],
    )
    _, notes_dyn, _ = transcribe_wav_to_midi(wav_dyn, tmp_path / "dyn.mid", backend="dsp")
    assert {60, 64}.issubset({n.pitch for n in notes_dyn})

    # Octave-doubled chord (C4@1.0, G4@0.9, C5@0.55, E5@0.55) preserves C5
    wav_oct = _synth_piano_wav(
        tmp_path / "oct.wav",
        [
            (60, 0.15, 0.60, 1.0),
            (67, 0.15, 0.60, 0.9),
            (72, 0.15, 0.60, 0.55),
            (76, 0.15, 0.60, 0.55),
        ],
    )
    _, notes_oct, _ = transcribe_wav_to_midi(wav_oct, tmp_path / "oct.mid", backend="dsp")
    assert {60, 67, 72, 76}.issubset({n.pitch for n in notes_oct})


def test_transcribe_bass_a0_no_smearing() -> None:
    from midi_practice_analyzer.audio import transcribe_audio_dsp

    sr = 44100
    t = np.arange(int(1.0 * sr), dtype=np.float64) / sr
    env = np.minimum(1.0, t / 0.01) * np.exp(-1.5 * t)
    f_a0 = 27.5
    pure_a0 = (np.sin(2 * np.pi * f_a0 * t) * env).astype(np.float32)
    notes = transcribe_audio_dsp(pure_a0, sr)
    assert [n.pitch for n in notes] == [21]

    harm_a0 = (
        (
            0.15 * np.sin(2 * np.pi * f_a0 * t)
            + 0.80 * np.sin(2 * np.pi * 2 * f_a0 * t)
            + 0.60 * np.sin(2 * np.pi * 3 * f_a0 * t)
        )
        * env
    ).astype(np.float32)
    harm_notes = transcribe_audio_dsp(harm_a0, sr)
    assert 21 in {n.pitch for n in harm_notes}
