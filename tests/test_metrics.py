"""End-to-end Phase 1 tests verifying every injected synthetic defect fixture."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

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
    out_dir = tmp_path_factory.mktemp("midi_fixtures")
    mod = _load_make_fixtures()
    mod.generate_all(out_dir)
    return out_dir


def test_baseline_clean_has_no_anomalies(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "01_baseline_clean.mid")
    report = analyze_midi(parsed)
    assert report.tempo.median_bpm == pytest.approx(120.0, abs=0.5)
    assert report.tempo.deviation_windows == []
    assert report.evenness.worst_window_velocity_std < 5.0
    assert report.balance.lh_minus_rh is not None
    assert abs(report.balance.lh_minus_rh) < 5.0
    assert report.chords.sloppy_count == 0
    assert report.chords.tight_count == report.chords.chord_count
    assert report.pedal.bleed_events == []
    assert report.observations == []


def test_detects_plus_15_percent_tempo_rush(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "02_tempo_rush.mid")
    report = analyze_midi(parsed, AnalysisConfig(target_bpm=120.0))
    rush_windows = [w for w in report.tempo.deviation_windows if w.kind == "rush"]
    assert len(rush_windows) == 1
    rush = rush_windows[0]
    assert rush.bpm == pytest.approx(138.0, abs=1.0)
    assert rush.delta_pct == pytest.approx(15.0, abs=1.0)
    # Rush begins at beat 8 = 4.0s and ends around beat 20 (~9.2s).
    assert 3.5 <= rush.start_s <= 5.5
    assert 8.0 <= rush.end_s <= 10.5


def test_detects_uneven_sixteenths(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "03_uneven_sixteenths.mid")
    report = analyze_midi(parsed, AnalysisConfig(subdivision=4.0))
    assert report.tempo.median_bpm == pytest.approx(120.0, abs=2.0)
    assert report.evenness.velocity_std > 18.0
    assert report.evenness.ioi_cv > 0.12
    assert any("Velocity unevenness" in obs for obs in report.observations)
    assert any("Timing unevenness" in obs for obs in report.observations)


def test_detects_heavy_left_hand_imbalance(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "04_heavy_lh_balance.mid")
    report = analyze_midi(parsed)
    assert report.balance.lh_mean_velocity == pytest.approx(95.0, abs=0.1)
    assert report.balance.rh_mean_velocity == pytest.approx(70.0, abs=0.1)
    assert report.balance.lh_minus_rh == pytest.approx(25.0, abs=0.1)
    assert any("LH heavier" in obs for obs in report.observations)


def test_wrong_and_dropped_note_fixture_integrity(fixture_dir: Path) -> None:
    ref = parse_midi(fixture_dir / "05_reference.mid")
    take = parse_midi(fixture_dir / "05_wrong_and_dropped_note.mid")
    assert len(ref.notes) == 16
    assert len(take.notes) == 15
    assert any(n.pitch == 66 for n in take.notes)
    assert not any(n.pitch == 66 for n in ref.notes)


def test_distinguishes_sloppy_and_tight_chords(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "06_sloppy_vs_tight_chords.mid")
    report = analyze_midi(parsed)
    assert report.chords.chord_count == 6
    assert report.chords.tight_count == 4
    assert report.chords.sloppy_count == 2
    assert report.chords.wide_roll_count == 0
    for issue in report.chords.sloppy_chords:
        assert issue.spread_ms == pytest.approx(85.0, abs=1.0)
    assert any("Sloppy chord" in obs for obs in report.observations)


def test_detects_sustain_pedal_bleed(fixture_dir: Path) -> None:
    parsed = parse_midi(fixture_dir / "07_pedal_bleed.mid")
    report = analyze_midi(parsed)
    assert report.pedal.pedal_event_count == 3
    assert len(report.pedal.bleed_events) == 1
    bleed = report.pedal.bleed_events[0]
    assert bleed.change_s == pytest.approx(6.0, abs=0.05)
    assert bleed.prev_bass_pc == 0  # C
    assert bleed.new_bass_pc == 7   # G
    assert bleed.overlap_s == pytest.approx(1.9, abs=0.05)
    assert any("Pedal bleed" in obs for obs in report.observations)


def test_cli_text_and_json_output(fixture_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    target = str(fixture_dir / "04_heavy_lh_balance.mid")

    rc = cli_main(["analyze", target])
    assert rc == 0
    out = capsys.readouterr().out
    assert "MIDI Practice Analysis" in out
    assert "LH - RH: +25.0 vel" in out

    rc = cli_main(["analyze", target, "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["balance"]["lh_minus_rh"] == pytest.approx(25.0, abs=0.1)
    assert payload["note_count"] == 32


def test_ioi_evenness_robust_to_inter_phrase_pauses(tmp_path: Path) -> None:
    import mido

    mid = mido.MidiFile(ticks_per_beat=500)
    trk = mido.MidiTrack()
    trk.append(mido.MetaMessage("set_tempo", tempo=500_000, time=0))
    # Three steady 8-note phrases (125 ms IOIs) separated by two 1500 ms pauses.
    events: list[tuple[int, mido.BaseMessage]] = []
    t = 0
    for phrase in range(3):
        for i in range(8):
            events.append((t, mido.Message("note_on", note=60 + (i % 5), velocity=75)))
            events.append((t + 90, mido.Message("note_off", note=60 + (i % 5), velocity=0)))
            t += 125
        if phrase < 2:
            t += 1375  # total gap between phrases = 1500 ms (12x median IOI)
    events.sort(key=lambda item: (item[0], 0 if item[1].type == "note_off" else 1))
    last = 0
    for tick, msg in events:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)
    midi_path = tmp_path / "phrases.mid"
    mid.save(str(midi_path))

    report = analyze_midi(parse_midi(midi_path), AnalysisConfig(subdivision=4.0))
    assert report.evenness.ioi_median_s == pytest.approx(0.125, abs=0.002)
    assert report.evenness.ioi_iqr_s == pytest.approx(0.0, abs=0.002)
    assert report.evenness.ioi_pause_count == 2
    assert report.evenness.ioi_cv > 0.80  # raw CV inflated by pauses
    assert report.evenness.ioi_filtered_cv < 0.02  # pause-filtered CV is steady
    assert not any("Timing unevenness" in obs for obs in report.observations)

