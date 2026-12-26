"""Tests for Phase 2 Tier 2 DTW score alignment, hand tracks, and problem-bar ranking."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import mido
import pytest

from midi_practice_analyzer.align import align_to_score, load_reference_score
from midi_practice_analyzer.cli import main as cli_main
from midi_practice_analyzer.metrics import AnalysisConfig, analyze_midi
from midi_practice_analyzer.parser import parse_midi


def _load_make_fixtures():
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "make_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_fixtures", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def fixture_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("dtw_fixtures")
    _load_make_fixtures().generate_all(out_dir)
    return out_dir


def _write_single_track(path: Path, notes: list[tuple[int, int, int, int]], *, bpm: float = 120.0) -> Path:
    """Write ``(pitch, vel, start_tick, dur_tick)`` events at 500 TPB."""
    mid = mido.MidiFile(ticks_per_beat=500)
    raw: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
        (0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm))),
    ]
    for pitch, vel, st, dur in notes:
        raw.append((st, mido.Message("note_on", note=pitch, velocity=vel)))
        raw.append((st + dur, mido.Message("note_off", note=pitch, velocity=0)))
    raw.sort(key=lambda item: (item[0], 0 if item[1].is_meta else (1 if item[1].type == "note_off" else 2)))
    trk = mido.MidiTrack()
    last = 0
    for tick, msg in raw:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    mid.save(str(path))
    return path


def test_self_alignment_is_perfect(fixture_dir: Path) -> None:
    ref_path = fixture_dir / "05_reference.mid"
    score = load_reference_score(ref_path)
    parsed = parse_midi(ref_path)
    alignment = align_to_score(parsed, score)

    assert alignment.measure_count == 4
    assert alignment.matched_count == 16
    assert alignment.wrong_count == 0
    assert alignment.missed_count == 0
    assert alignment.extra_count == 0
    assert alignment.accuracy_pct == pytest.approx(100.0)
    assert alignment.mean_abs_timing_ms == pytest.approx(0.0, abs=1.0)

    report = analyze_midi(parsed, score=score)
    assert report.score_alignment is not None
    assert report.score_alignment.problem_bars == []


def test_detects_wrong_and_dropped_note_with_exact_bars(fixture_dir: Path) -> None:
    score = load_reference_score(fixture_dir / "05_reference.mid")
    take = parse_midi(fixture_dir / "05_wrong_and_dropped_note.mid")
    alignment = align_to_score(take, score)

    assert alignment.matched_count == 14
    assert alignment.wrong_count == 1
    assert alignment.missed_count == 1
    assert alignment.extra_count == 0
    assert alignment.accuracy_pct == pytest.approx(14 / 16 * 100.0, abs=0.1)

    wrong = [a for a in alignment.aligned_notes if a.status == "wrong"]
    assert len(wrong) == 1
    assert wrong[0].measure == 2
    assert wrong[0].beat == pytest.approx(3.0, abs=0.01)
    assert (wrong[0].score_pitch, wrong[0].perf_pitch) == (64, 66)

    missed = [a for a in alignment.aligned_notes if a.status == "missed"]
    assert len(missed) == 1
    assert missed[0].measure == 3
    assert missed[0].beat == pytest.approx(4.0, abs=0.01)
    assert missed[0].score_pitch == 72

    report = analyze_midi(take, score=score)
    assert report.score_alignment is not None
    top_measures = {b.measure for b in report.score_alignment.problem_bars[:2]}
    assert top_measures == {2, 3}


def test_detects_extra_note(tmp_path: Path) -> None:
    melody = [(60, 75, i * 500, 400) for i in range(8)]
    ref_path = _write_single_track(tmp_path / "ref.mid", melody)
    with_extra = list(melody) + [(73, 70, 1250, 150)]  # Extra C#5 mid-bar 1
    take_path = _write_single_track(tmp_path / "take.mid", with_extra)

    score = load_reference_score(ref_path)
    alignment = align_to_score(parse_midi(take_path), score)
    assert alignment.matched_count == 8
    assert alignment.wrong_count == 0
    assert alignment.missed_count == 0
    assert alignment.extra_count == 1
    extra = [a for a in alignment.aligned_notes if a.status == "extra"][0]
    assert extra.perf_pitch == 73
    assert extra.measure == 1


def test_dtw_handles_slower_expressive_take(tmp_path: Path) -> None:
    pitches = [60, 62, 64, 65, 67, 69, 71, 72] * 2
    ref_notes = [(p, 76, i * 500, 420) for i, p in enumerate(pitches)]
    ref_path = _write_single_track(tmp_path / "ref_120.mid", ref_notes, bpm=120.0)
    take_path = _write_single_track(tmp_path / "take_96.mid", ref_notes, bpm=96.0)

    score = load_reference_score(ref_path)
    alignment = align_to_score(parse_midi(take_path), score)
    assert alignment.matched_count == 16
    assert alignment.wrong_count == 0
    assert alignment.missed_count == 0
    assert alignment.tempo_ratio == pytest.approx(120.0 / 96.0, abs=0.05)


def test_track_based_hand_balance_handles_hand_crossing(tmp_path: Path) -> None:
    # Type 1 MIDI where RH dips BELOW C4 (A3=57) and LH crosses ABOVE C4 (E4=64).
    # Naive C4 split would invert hand attribution completely.
    ref_path = tmp_path / "two_hand_ref.mid"
    take_path = tmp_path / "two_hand_take.mid"

    for path, rh_vel, lh_vel in ((ref_path, 75, 75), (take_path, 65, 95)):
        mid = mido.MidiFile(ticks_per_beat=500)
        meta_trk = mido.MidiTrack()
        meta_trk.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
        meta_trk.append(mido.MetaMessage("time_signature", numerator=4, denominator=4, time=0))
        meta_trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(meta_trk)

        rh_trk = mido.MidiTrack()
        rh_trk.append(mido.MetaMessage("track_name", name="Right Hand", time=0))
        for i, p in enumerate([57, 59, 60, 55, 57, 59, 62, 60]):
            rh_trk.append(mido.Message("note_on", note=p, velocity=rh_vel, channel=0, time=0 if i == 0 else 80))
            rh_trk.append(mido.Message("note_off", note=p, velocity=0, channel=0, time=420))
        rh_trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(rh_trk)

        lh_trk = mido.MidiTrack()
        lh_trk.append(mido.MetaMessage("track_name", name="Left Hand", time=0))
        for i, p in enumerate([64, 67, 65, 64, 67, 69, 65, 64]):
            lh_trk.append(mido.Message("note_on", note=p, velocity=lh_vel, channel=1, time=0 if i == 0 else 80))
            lh_trk.append(mido.Message("note_off", note=p, velocity=0, channel=1, time=420))
        lh_trk.append(mido.MetaMessage("end_of_track", time=0))
        mid.tracks.append(lh_trk)
        mid.save(str(path))

    score = load_reference_score(ref_path)
    assert score.has_track_hands is True

    take = parse_midi(take_path)
    report_free = analyze_midi(take)
    assert report_free.balance.source == "pitch_split"
    # Naive split mistakes LH high notes for RH and RH low notes for LH!
    assert report_free.balance.lh_minus_rh is not None and report_free.balance.lh_minus_rh < 0

    report_scored = analyze_midi(take, score=score)
    assert report_scored.balance.source == "score_tracks"
    assert report_scored.balance.lh_mean_velocity == pytest.approx(95.0, abs=0.1)
    assert report_scored.balance.rh_mean_velocity == pytest.approx(65.0, abs=0.1)
    assert report_scored.balance.lh_minus_rh == pytest.approx(30.0, abs=0.1)


def test_musicxml_empty_raises_value_error(tmp_path: Path) -> None:
    xml_path = tmp_path / "empty.musicxml"
    xml_path.write_text("<score-partwise/>", encoding="utf-8")
    with pytest.raises(ValueError):
        load_reference_score(xml_path)


def test_cli_reference_text_and_json(fixture_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    take = str(fixture_dir / "05_wrong_and_dropped_note.mid")
    ref = str(fixture_dir / "05_reference.mid")

    rc = cli_main(["analyze", take, "--reference", ref])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Score Alignment (DTW vs 05_reference.mid" in out
    assert "Matched: 14" in out
    assert "Wrong: 1" in out
    assert "Missed: 1" in out
    assert "Top Problem Bars:" in out

    rc = cli_main(["analyze", take, "--reference", ref, "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["score_alignment"]["matched_count"] == 14
    assert payload["score_alignment"]["wrong_count"] == 1
    assert payload["score_alignment"]["missed_count"] == 1


def test_leading_silence_and_auto_excerpt_alignment(tmp_path: Path) -> None:
    # 4-bar score (16 quarter notes at 120 BPM); take plays only bars 1-2 after 2.0s leading silence.
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 74, 72, 71, 69, 67, 65, 64, 60]
    ref_notes = [(p, 76, i * 500, 420) for i, p in enumerate(pitches)]
    ref_path = _write_single_track(tmp_path / "ref4.mid", ref_notes)

    lead = 1000  # 2.0s silence at 500 TPB / 120 BPM
    excerpt_notes = [(p, 76, lead + i * 500, 420) for i, p in enumerate(pitches[:8])]
    take_path = _write_single_track(tmp_path / "take2.mid", excerpt_notes)

    score = load_reference_score(ref_path)
    alignment = align_to_score(parse_midi(take_path), score)
    assert alignment.is_excerpt is True
    assert alignment.aligned_measure_range == (1, 2)
    assert alignment.matched_count == 8
    assert alignment.wrong_count == 0
    assert alignment.missed_count == 0
    assert alignment.extra_count == 0


def test_sustained_chord_self_alignment_is_exact(tmp_path: Path) -> None:
    # Regression test: sustained chord spanning 3 seconds should stay strictly diagonal.
    notes = [
        (60, 75, 0, 400),
        (64, 75, 500, 400),
        (48, 75, 1000, 3000),
        (60, 75, 1000, 3000),
        (64, 75, 1000, 3000),
        (67, 75, 1000, 3000),
        (72, 75, 4000, 400),
    ]
    path = _write_single_track(tmp_path / "sustained.mid", notes)
    score = load_reference_score(path)
    alignment = align_to_score(parse_midi(path), score)
    assert alignment.accuracy_pct == pytest.approx(100.0)
    assert alignment.matched_count == len(notes)
    assert alignment.missed_count == 0


def test_cli_bars_slice(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 74, 72, 71, 69, 67, 65, 64, 60]
    ref_path = _write_single_track(tmp_path / "ref.mid", [(p, 76, i * 500, 420) for i, p in enumerate(pitches)])
    take_path = _write_single_track(tmp_path / "bar2_3.mid", [(p, 76, i * 500, 420) for i, p in enumerate(pitches[4:12])])

    rc = cli_main(["analyze", str(take_path), "--reference", str(ref_path), "--bars", "2-3", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["score_alignment"]["matched_count"] == 8
    assert payload["score_alignment"]["aligned_measure_range"] == [2, 3]


def test_rolled_shifted_block_chord_surrounded_by_pauses_rescued(tmp_path: Path) -> None:
    """Regression test: 8-note block chord shifted/rolled amidst pauses should not double-count."""
    chord = [46, 50, 53, 58, 65, 68, 70, 74]  # Bb2, D3, F3, Bb3, F4, G#4, Bb4, D5
    ref_notes: list[tuple[int, int, int, int]] = []
    # Bar 1: running notes (0..2000 ticks at 500 TPB / 120 BPM = 0..2s)
    for i, p in enumerate([60, 62, 64, 65]):
        ref_notes.append((p, 76, i * 500, 420))
    # Bar 2: 1s pause, then 8-note block chord at tick 3000 (3.0s) held 1.5s
    for p in chord:
        ref_notes.append((p, 78, 3000, 1500))
    # Bar 4: running notes resuming at tick 6000 (6.0s)
    for i, p in enumerate([67, 65, 64, 62]):
        ref_notes.append((p, 76, 6000 + i * 500, 420))

    # Performance: identical bar 1, then pause +450ms longer, chord rolled over 70ms, then bar 4.
    perf_notes: list[tuple[int, int, int, int]] = []
    for i, p in enumerate([60, 62, 64, 65]):
        perf_notes.append((p, 76, i * 500, 420))
    for idx, p in enumerate(chord):
        perf_notes.append((p, 78, 3450 + idx * 10, 1400))
    for i, p in enumerate([67, 65, 64, 62]):
        perf_notes.append((p, 76, 6000 + i * 500, 420))

    ref_path = _write_single_track(tmp_path / "chord_ref.mid", ref_notes)
    perf_path = _write_single_track(tmp_path / "chord_perf.mid", perf_notes)

    score = load_reference_score(ref_path)
    alignment = align_to_score(parse_midi(perf_path), score, excerpt=False)

    assert alignment.matched_count == len(ref_notes)
    assert alignment.missed_count == 0
    assert alignment.extra_count == 0
    assert alignment.wrong_count == 0


def test_cumulative_drift_does_not_punish_spotless_bar(tmp_path: Path) -> None:
    """Spotless bar shifted globally by +1.5s should score far lower than an internally uneven bar."""
    # 4 bars of 4/4 (16 quarter notes at 120 BPM; 500 ticks = 0.5 s).
    pitches = [
        60, 62, 64, 65,  # m.1
        67, 65, 64, 62,  # m.2 (will hold an expressive pause at end of m.2)
        60, 64, 67, 72,  # m.3 (spotless internally, but shifted +1.5s globally!)
        71, 69, 67, 60,  # m.4 (shifted +1.5s AND genuinely uneven internally!)
    ]
    ref_notes = [(p, 76, i * 500, 420) for i, p in enumerate(pitches)]

    perf_notes: list[tuple[int, int, int, int]] = []
    for i in range(8):  # m.1 and m.2 on time
        perf_notes.append((pitches[i], 76, i * 500, 420))
    # +1500 ms global shift starting at m.3 (tick 4000 -> 5500)
    shift = 1500
    for i in range(8, 12):  # m.3 spotless
        perf_notes.append((pitches[i], 76, i * 500 + shift, 420))
    # m.4 with genuine internal rhythmic unevenness (+120ms, -100ms, +130ms, -90ms)
    jitters = [0, 120, -100, 130]
    for k, i in enumerate(range(12, 16)):
        perf_notes.append((pitches[i], 76, i * 500 + shift + jitters[k], 380))

    ref_path = _write_single_track(tmp_path / "drift_ref.mid", ref_notes)
    perf_path = _write_single_track(tmp_path / "drift_perf.mid", perf_notes)

    score = load_reference_score(ref_path)
    report = analyze_midi(parse_midi(perf_path), AnalysisConfig(target_bpm=120.0), score=score, excerpt=False)
    assert report.score_alignment is not None
    by_m = {b.measure: b for b in report.score_alignment.bar_stats}

    bar3 = by_m[3]
    bar4 = by_m[4]
    assert bar3.wrong_count == 0 and bar3.missed_count == 0 and bar3.extra_count == 0
    assert bar3.mean_global_drift_ms is not None and abs(bar3.mean_global_drift_ms) > 500.0
    assert bar3.mean_abs_timing_ms is not None and bar3.mean_abs_timing_ms < 10.0
    assert bar3.problem_score < 1.0

    assert bar4.mean_abs_timing_ms is not None and bar4.mean_abs_timing_ms > 50.0
    assert bar4.problem_score > bar3.problem_score + 1.5


def test_bar_bpm_ignores_reference_mid_piece_tempo_changes(tmp_path: Path) -> None:
    """Steady 60 BPM metronome take must report ~60 BPM on every bar even if ref changes 90->60 BPM."""
    pitches = [60, 62, 64, 65, 67, 65, 64, 62, 60, 64, 67, 72, 71, 69, 67, 60]
    tpb = 500

    # Reference: bars 1-2 at 90 BPM, bars 3-4 at 60 BPM.
    ref_mid = mido.MidiFile(ticks_per_beat=tpb)
    raw: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
        (0, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(90))),
        (8 * tpb, mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(60))),
    ]
    for i, p in enumerate(pitches):
        raw.append((i * tpb, mido.Message("note_on", note=p, velocity=76)))
        raw.append((i * tpb + 420, mido.Message("note_off", note=p, velocity=0)))
    raw.sort(key=lambda item: (item[0], 0 if item[1].is_meta else (1 if item[1].type == "note_off" else 2)))
    trk = mido.MidiTrack()
    last = 0
    for tick, msg in raw:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    ref_mid.tracks.append(trk)
    ref_path = tmp_path / "var_tempo_ref.mid"
    ref_mid.save(str(ref_path))

    # Performance: strict 60 BPM metronome across all 4 bars.
    perf_path = _write_single_track(
        tmp_path / "steady_60_take.mid",
        [(p, 76, i * tpb, 420) for i, p in enumerate(pitches)],
        bpm=60.0,
    )

    score = load_reference_score(ref_path)
    report = analyze_midi(parse_midi(perf_path), score=score, excerpt=False)
    assert report.score_alignment is not None
    for b in report.score_alignment.bar_stats:
        assert b.bar_bpm == pytest.approx(60.0, abs=2.0)
        assert b.bpm_delta_pct is not None and abs(b.bpm_delta_pct) < 5.0


def test_subsequence_dtw_does_not_teleport_across_bar_during_pause(tmp_path: Path) -> None:
    """Regression test (Brahms Op. 79 No. 2 m.44-45): repeated harmony + fermata pause.

    Previously, under-weighted (2,1)/(3,1) steps let subsequence DTW crawl slowly
    through a repeated bar (m.4) and teleport over the following bar (m.5) during
    an expressive pause before m.6.
    """
    tpb = 500  # 1 beat = 500 ticks = 0.5s at 120 BPM (1 bar = 2000 ticks = 2.0s)

    def _bar_chords(bar_idx: int, chords: list[tuple[float, list[int], int]]) -> list[tuple[int, int, int, int]]:
        base = bar_idx * 4 * tpb
        out: list[tuple[int, int, int, int]] = []
        for beat_off, pitches, dur in chords:
            st = base + int(round(beat_off * tpb))
            for p in pitches:
                out.append((p, 78, st, dur))
        return out

    # 6-bar reference:
    # m.1: C major intro (not played in excerpt so subsequence DTW is forced!)
    # m.2: Eb major -> D7
    # m.3: G minor repeated half-bar pattern (b.1 G1/G2/D4/G4/Bb4, b.2 D7, b.3 G2/G3/D4/G4/Bb4, b.4 D7)
    # m.4: distinct cadence bar (G min -> D7 -> G#dim -> A7) followed by pause
    # m.5: lyrical resolution (A4/A5 -> F#4 -> D5)
    # m.6: quiet coda (not played)
    ref_notes: list[tuple[int, int, int, int]] = []
    ref_notes += _bar_chords(0, [(0.0, [48, 60, 64, 67], 400), (2.0, [43, 59, 62, 67], 400)])
    ref_notes += _bar_chords(1, [(0.0, [39, 51, 63, 67], 400), (1.0, [38, 50, 66, 69], 400), (2.0, [39, 51, 63, 67], 400), (3.0, [38, 50, 66, 69], 400)])
    ref_notes += _bar_chords(2, [
        (0.0, [31, 43, 62, 67, 70], 350),
        (1.0, [38, 50, 62, 66], 350),
        (2.0, [43, 55, 62, 67, 70], 350),
        (3.0, [38, 50, 62, 66], 350),
    ])
    ref_notes += _bar_chords(3, [
        (0.0, [43, 55, 62, 67, 70], 350),
        (1.0, [45, 54, 57, 62, 66], 350),
        (2.0, [38, 50, 56, 59, 65], 350),
        (3.0, [33, 45, 55, 61, 64], 350),
    ])
    ref_notes += _bar_chords(4, [(0.0, [69, 81], 700), (2.0, [50, 66, 74], 700)])
    ref_notes += _bar_chords(5, [(0.0, [41, 53, 65, 69], 400), (2.0, [48, 60, 64, 67], 400)])

    # Performance plays m.2..m.5 (skipping m.1 and m.6 so subsequence DTW runs),
    # slightly slower (~1.25x) with an expressive +1.6s fermata pause at end of m.4 before m.5!
    perf_notes: list[tuple[int, int, int, int]] = []
    scale = 1.25
    t_offset = 4 * tpb  # start at m.2
    for pitch, vel, st, dur in ref_notes:
        if st < 4 * tpb or st >= 20 * tpb:
            continue
        rel = st - t_offset
        extra_pause = 1600 if st >= 16 * tpb else 0  # +1.6s pause before m.5
        perf_notes.append((pitch, vel, int(round(rel * scale)) + extra_pause, dur))

    ref_path = _write_single_track(tmp_path / "brahms_like_ref.mid", ref_notes)
    perf_path = _write_single_track(tmp_path / "brahms_like_perf.mid", perf_notes)

    score = load_reference_score(ref_path)
    alignment = align_to_score(parse_midi(perf_path), score, excerpt=True)

    assert alignment.aligned_measure_range == (2, 5)
    assert alignment.wrong_count == 0
    assert alignment.missed_count == 0
    assert alignment.extra_count == 0
    assert alignment.accuracy_pct == pytest.approx(100.0)


def test_dtw_sakoe_chiba_narrow_band_scale_lt_1() -> None:
    import numpy as np
    from midi_practice_analyzer.align import _dtw_sakoe_chiba

    rng = np.random.default_rng(42)
    ref = rng.random((40, 12), dtype=np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    perf = rng.random((30, 12), dtype=np.float32)
    perf /= np.linalg.norm(perf, axis=1, keepdims=True)

    path = _dtw_sakoe_chiba(ref, perf, band_ratio=0.1, min_band_frames=4)
    assert path[0] == (0, 0)
    assert path[-1] == (39, 29)
    assert len(path) >= 40


def test_dtw_subsequence_handles_perf_gt_3x_ref() -> None:
    import numpy as np
    from midi_practice_analyzer.align import _dtw_subsequence

    ref = np.zeros((2, 12), dtype=np.float32)
    ref[0, 0] = 1.0
    ref[1, 4] = 1.0
    perf = np.zeros((10, 12), dtype=np.float32)
    perf[:5, 0] = 1.0
    perf[5:, 4] = 1.0

    path = _dtw_subsequence(ref, perf)
    assert path[0][1] == 0
    assert path[-1][1] == 9
    assert len(path) >= 10


def test_excerpt_auto_detects_three_of_four_bars_and_slice_rebases_time_sigs(tmp_path: Path) -> None:
    from midi_practice_analyzer.align import slice_reference_score

    # 4-bar score (bars 1-2 in 4/4, bars 3-4 in 3/4).
    tpb = 500
    ref_mid = mido.MidiFile(ticks_per_beat=tpb)
    raw: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=500_000)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
        (8 * tpb, mido.MetaMessage("time_signature", numerator=3, denominator=4)),
    ]
    pitches = [60, 62, 64, 65, 67, 69, 71, 72, 74, 72, 71, 69, 67, 65]
    for i, p in enumerate(pitches):
        raw.append((i * tpb, mido.Message("note_on", note=p, velocity=78)))
        raw.append((i * tpb + 420, mido.Message("note_off", note=p, velocity=0)))
    raw.sort(key=lambda item: (item[0], 0 if item[1].is_meta else (1 if item[1].type == "note_off" else 2)))
    trk = mido.MidiTrack()
    last = 0
    for tick, msg in raw:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    ref_mid.tracks.append(trk)
    ref_path = tmp_path / "meter_ref.mid"
    ref_mid.save(str(ref_path))

    score = load_reference_score(ref_path)
    sliced = slice_reference_score(score, 2, 3)
    assert all(0.0 <= ts.time_s < sliced.duration_s for ts in sliced.time_signatures)
    assert sliced.time_signatures[0].time_s == pytest.approx(0.0)
    assert (sliced.time_signatures[0].numerator, sliced.time_signatures[0].denominator) == (4, 4)
    assert (sliced.time_signatures[-1].numerator, sliced.time_signatures[-1].denominator) == (3, 4)

    # 75%+ excerpt: play bars 2..4 (10 of 14 notes = 71.4% or 12 of 16 in 4/4 = 75%).
    ref4_notes = [(60 + (i % 7) * 2, 76, i * 500, 420) for i in range(16)]
    ref4_path = _write_single_track(tmp_path / "ref4_auto.mid", ref4_notes)
    take_b2_4 = [(p, v, st - 2000, d) for p, v, st, d in ref4_notes[4:]]  # 12/16 = 75%
    take_path = _write_single_track(tmp_path / "take_b2_4.mid", take_b2_4)
    al = align_to_score(parse_midi(take_path), load_reference_score(ref4_path))
    assert al.is_excerpt is True
    assert al.aligned_measure_range == (2, 4)
    assert al.missed_count == 0
    assert al.wrong_count == 0


def test_pedaled_final_note_preserves_endpoint(tmp_path: Path) -> None:
    ref_notes = [
        (60, 76, 0, 500),
        (64, 76, 500, 500),
        (67, 76, 1000, 500),
        (72, 76, 1500, 500),
        (60, 76, 2000, 1900),
    ]
    ref_path = _write_single_track(tmp_path / "pedal_ref.mid", ref_notes)

    mid = mido.MidiFile(ticks_per_beat=500)
    trk = mido.MidiTrack()
    raw: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
        (0, mido.MetaMessage("set_tempo", tempo=500_000)),
        (0, mido.Message("note_on", note=60, velocity=76)),
        (450, mido.Message("note_off", note=60, velocity=0)),
        (500, mido.Message("note_on", note=64, velocity=76)),
        (950, mido.Message("note_off", note=64, velocity=0)),
        (1000, mido.Message("note_on", note=67, velocity=76)),
        (1450, mido.Message("note_off", note=67, velocity=0)),
        (1500, mido.Message("note_on", note=72, velocity=76)),
        (1950, mido.Message("note_off", note=72, velocity=0)),
        (2000, mido.Message("control_change", control=64, value=127)),
        (2000, mido.Message("note_on", note=60, velocity=76)),
        (2300, mido.Message("note_off", note=60, velocity=0)),  # released early at key
        (3900, mido.Message("control_change", control=64, value=0)),  # held by sustain pedal
    ]
    last = 0
    for tick, msg in raw:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    take_path = tmp_path / "pedal_take.mid"
    mid.save(str(take_path))

    al = align_to_score(parse_midi(take_path), load_reference_score(ref_path), excerpt=False)
    assert al.missed_count == 0
    assert al.extra_count == 0
    assert al.accuracy_pct == pytest.approx(100.0)


def test_sakoe_chiba_4800_frames_is_fast() -> None:
    import time
    import numpy as np
    from midi_practice_analyzer.align import _dtw_sakoe_chiba

    rng = np.random.default_rng(7)
    ref = rng.random((4800, 12), dtype=np.float32)
    ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    perf = ref.copy()

    t0 = time.perf_counter()
    path = _dtw_sakoe_chiba(ref, perf)
    elapsed = time.perf_counter() - t0
    assert path[0] == (0, 0)
    assert path[-1] == (4799, 4799)
    assert elapsed < 4.0, f"Expected <4s on 4800 frames, got {elapsed:.2f}s"




