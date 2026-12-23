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

    for exp, got in zip(expected, notes):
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
