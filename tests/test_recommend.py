"""Tests for automatic reference score recommendation (recommend.py)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mido
import pytest

from midi_practice_analyzer.parser import parse_midi
from midi_practice_analyzer.recommend import (
    ReferenceLibrary,
    discover_reference_scores,
    recommend_references,
)


def _write_melody(path: Path, pitches: list[int], *, bpm: float = 120.0) -> Path:
    mid = mido.MidiFile(ticks_per_beat=500)
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    for i, p in enumerate(pitches):
        trk.append(mido.Message("note_on", note=p, velocity=76, time=0 if i == 0 else 80))
        trk.append(mido.Message("note_off", note=p, velocity=0, time=420))
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    mid.save(str(path))
    return path


def test_discover_skips_user_practice_takes(tmp_path: Path) -> None:
    _write_melody(tmp_path / "bach_prelude.mid", [60, 64, 67, 72])
    _write_melody(tmp_path / "practice-take-2026-12-23.mid", [60, 64, 67, 72])
    _write_melody(tmp_path / "live-take-1.mid", [60, 64, 67, 72])
    found = discover_reference_scores([tmp_path])
    assert [p.name for p in found] == ["bach_prelude.mid"]


def test_recommends_matching_piece_even_at_different_tempo_and_excerpt(tmp_path: Path) -> None:
    # Three distinct pieces in different keys & contours
    piece_a = [60, 64, 67, 72, 71, 67, 64, 60, 65, 69, 72, 69, 67, 64, 62, 60]
    piece_b = [61, 65, 68, 73, 70, 68, 65, 61, 66, 70, 73, 70, 68, 65, 63, 61]
    piece_c = [54, 57, 61, 66, 64, 61, 57, 54, 59, 62, 66, 62, 61, 57, 56, 54]

    _write_melody(tmp_path / "c_major_etude.mid", piece_a, bpm=120.0)
    _write_melody(tmp_path / "db_major_nocturne.mid", piece_b, bpm=120.0)
    _write_melody(tmp_path / "fsharp_minor_waltz.mid", piece_c, bpm=120.0)

    # Take plays an 8-note excerpt of piece_b at a slower tempo (90 BPM).
    take_path = _write_melody(tmp_path / "practice-take-test.mid", piece_b[:8], bpm=90.0)
    recs = recommend_references(parse_midi(take_path), [tmp_path], top_k=3)

    assert len(recs) == 3
    assert recs[0].name == "db_major_nocturne.mid"
    assert recs[0].confidence_pct > 80.0
    assert recs[0].confidence_pct > recs[1].confidence_pct + 15.0


def test_serve_visualizer_recommend_endpoint_helper(tmp_path: Path) -> None:
    import base64

    script_path = Path(__file__).resolve().parent.parent / "tools" / "serve_visualizer.py"
    spec = importlib.util.spec_from_file_location("serve_visualizer", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    melody = [58, 65, 74, 65, 57, 65, 72, 65, 55, 65, 70, 65]
    other = [61, 66, 70, 73, 68, 63, 66, 70, 61, 65, 68, 73]
    _write_melody(tmp_path / "bwv866.mid", melody)
    _write_melody(tmp_path / "other.mid", other)
    take = _write_melody(tmp_path / "practice-take-1.mid", melody, bpm=85.0)

    lib = ReferenceLibrary([tmp_path])
    res = mod.recommend_payload(
        {
            "take_name": take.name,
            "take_b64": base64.b64encode(take.read_bytes()).decode("ascii"),
            "top_k": 2,
        },
        library=lib,
    )
    assert res["recommendations"][0]["name"] == "bwv866.mid"
    assert res["recommendations"][0]["confidence_pct"] > 80.0


def test_recommend_register_awareness_recursive_and_top_k_zero(tmp_path: Path) -> None:
    sub = tmp_path / "bach"
    sub.mkdir()
    melody = [48, 52, 55, 60, 59, 55, 52, 48, 53, 57, 60, 57]
    _write_melody(sub / "orig.mid", melody)
    found = discover_reference_scores([tmp_path])
    assert [p.name for p in found] == ["orig.mid"]

    # Same octave matches >85%; transposed +12 semitones scores far lower (<50%).
    same_oct = _write_melody(tmp_path / "take_same.mid", melody[:8])
    up_oct = _write_melody(tmp_path / "take_oct.mid", [p + 12 for p in melody[:8]])
    lib = ReferenceLibrary([tmp_path])
    assert lib.recommend(parse_midi(same_oct), top_k=0) == []
    r_same = lib.recommend(parse_midi(same_oct), top_k=1)
    r_oct = lib.recommend(parse_midi(up_oct), top_k=1)
    assert r_same[0].confidence_pct > 85.0
    assert r_oct[0].confidence_pct < 50.0

    # Mid-piece excerpt (starting late in the score) gets no open_sim penalty.
    mid_excerpt = _write_melody(tmp_path / "take_mid.mid", melody[4:])
    r_mid = lib.recommend(parse_midi(mid_excerpt), top_k=1)
    assert r_mid[0].confidence_pct > 85.0
