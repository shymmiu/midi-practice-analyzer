"""Tests for zero-dependency MusicXML (.musicxml / .mxl) reference score loading."""

from __future__ import annotations

from pathlib import Path
import zipfile

import mido
import pytest

from midi_practice_analyzer.align import align_to_score, load_reference_score
from midi_practice_analyzer.metrics import analyze_midi
from midi_practice_analyzer.parser import parse_midi

SAMPLE_GRAND_STAFF_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes>
        <divisions>2</divisions>
        <time><beats>4</beats><beat-type>4</beat-type></time>
        <staves>2</staves>
      </attributes>
      <direction><sound tempo="120"/></direction>
      <!-- RH: C4-E4 chord (beat 1), F4 tied across beat 2-3 (half+quarter=3 beats? beat 2..4), Bb4 (beat 4) -->
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
      <note><chord/><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><tie type="start"/><staff>1</staff></note>
      <note><pitch><step>F</step><octave>4</octave></pitch><duration>2</duration><tie type="stop"/><staff>1</staff></note>
      <note><pitch><step>B</step><alter>-1</alter><octave>4</octave></pitch><duration>2</duration><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <!-- LH: C3 (beat 1-2), rest (beat 3), G2 (beat 4) -->
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
      <note><rest/><duration>2</duration><staff>2</staff></note>
      <note><pitch><step>G</step><octave>2</octave></pitch><duration>2</duration><staff>2</staff></note>
    </measure>
    <measure number="2">
      <!-- RH: C5 whole note -->
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>8</duration><staff>1</staff></note>
      <backup><duration>8</duration></backup>
      <!-- LH: C3 whole note -->
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>8</duration><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>
"""


def test_load_grand_staff_musicxml_chords_ties_and_hands(tmp_path: Path) -> None:
    xml_path = tmp_path / "piano.musicxml"
    xml_path.write_text(SAMPLE_GRAND_STAFF_XML, encoding="utf-8")

    score = load_reference_score(xml_path)
    assert score.has_track_hands is True
    assert score.baseline_bpm == pytest.approx(120.0)
    assert len(score.measure_bounds_s) == 2
    assert score.measure_quarter_beats == {1: 4.0, 2: 4.0}
    assert score.duration_s == pytest.approx(4.0)

    # Expected 8 merged notes: m.1 RH(C4, E4, tied F4, Bb4) + LH(C3, G2); m.2 RH(C5) + LH(C3).
    assert len(score.notes) == 8

    f4 = [n for n in score.notes if n.pitch == 65][0]
    assert f4.measure == 1
    assert f4.beat == pytest.approx(2.0)
    assert f4.duration_s == pytest.approx(1.0)  # two tied quarters at 120 BPM = 1.0s
    assert f4.hand == "RH"

    bb4 = [n for n in score.notes if n.pitch == 70][0]
    assert bb4.measure == 1 and bb4.beat == pytest.approx(4.0) and bb4.hand == "RH"

    g2 = [n for n in score.notes if n.pitch == 43][0]
    assert g2.measure == 1 and g2.beat == pytest.approx(4.0) and g2.hand == "LH"


def test_load_compressed_mxl_archive(tmp_path: Path) -> None:
    mxl_path = tmp_path / "piano.mxl"
    container_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<container><rootfiles>'
        '<rootfile full-path="score.musicxml"/>'
        "</rootfiles></container>"
    )
    with zipfile.ZipFile(mxl_path, "w") as zf:
        zf.writestr("META-INF/container.xml", container_xml)
        zf.writestr("score.musicxml", SAMPLE_GRAND_STAFF_XML)

    score = load_reference_score(mxl_path)
    assert len(score.notes) == 8
    assert score.has_track_hands is True


def test_dtw_alignment_against_musicxml_score(tmp_path: Path) -> None:
    xml_path = tmp_path / "ref.musicxml"
    xml_path.write_text(SAMPLE_GRAND_STAFF_XML, encoding="utf-8")
    score = load_reference_score(xml_path)

    # Build a matching MIDI take with LH heavier (+20 vel) than RH.
    mid = mido.MidiFile(ticks_per_beat=500)
    raw: list[tuple[int, mido.BaseMessage]] = [
        (0, mido.MetaMessage("set_tempo", tempo=500_000)),
        (0, mido.MetaMessage("time_signature", numerator=4, denominator=4)),
    ]
    for sn in score.notes:
        vel = 92 if sn.hand == "LH" else 72
        st = int(round(sn.onset_s * 1000))
        dur = max(100, int(round(sn.duration_s * 1000)) - 20)
        raw.append((st, mido.Message("note_on", note=sn.pitch, velocity=vel)))
        raw.append((st + dur, mido.Message("note_off", note=sn.pitch, velocity=0)))
    raw.sort(key=lambda item: (item[0], 0 if item[1].is_meta else (1 if item[1].type == "note_off" else 2)))
    trk = mido.MidiTrack()
    last = 0
    for tick, msg in raw:
        trk.append(msg.copy(time=tick - last))
        last = tick
    trk.append(mido.MetaMessage("end_of_track", time=0))
    mid.tracks.append(trk)

    take_path = tmp_path / "take.mid"
    mid.save(str(take_path))

    parsed = parse_midi(take_path)
    alignment = align_to_score(parsed, score, excerpt=False)
    assert alignment.accuracy_pct == pytest.approx(100.0)
    assert alignment.matched_count == 8

    report = analyze_midi(parsed, score=score, excerpt=False)
    assert report.balance.source == "score_tracks"
    assert report.balance.lh_minus_rh == pytest.approx(20.0, abs=0.1)


def test_musicxml_notations_tied_and_voice_isolation(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><sound tempo="120"/></direction>
      <!-- Voice 1: C4 tied using <notations><tied> only -->
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff><notations><tied type="start"/></notations></note>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>1</voice><staff>1</staff><notations><tied type="stop"/></notations></note>
      <backup><duration>4</duration></backup>
      <!-- Voice 2: separate C4 on same staff with tie stop only should NOT swallow Voice 1 -->
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff><notations><tied type="start"/></notations></note>
      <note><pitch><step>E</step><octave>4</octave></pitch><duration>2</duration><voice>2</voice><staff>1</staff></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "ties.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = load_reference_score(p)
    assert len(score.notes) == 3  # merged v1 C4 (2.0s), v2 C4 (1.0s), v2 E4 (1.0s)
    c4_durs = sorted(round(n.duration_s, 2) for n in score.notes if n.pitch == 60)
    assert c4_durs == [1.0, 2.0]


def test_musicxml_voice_plus_piano_hands_and_part2_tempo(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list>
    <score-part id="P1"><part-name>Voice</part-name></score-part>
    <score-part id="P2"><part-name>Piano</part-name></score-part>
  </part-list>
  <part id="P1">
    <measure number="1">
      <attributes><divisions>1</divisions><time><beats>3+2+3</beats><beat-type>8</beat-type></time></attributes>
      <note><pitch><step>G</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
  <part id="P2">
    <measure number="1">
      <attributes><divisions>1</divisions><staves>2</staves></attributes>
      <direction><sound tempo="80"/></direction>
      <note><pitch><step>C</step><octave>4</octave></pitch><duration>4</duration><staff>1</staff></note>
      <backup><duration>4</duration></backup>
      <note><pitch><step>C</step><octave>3</octave></pitch><duration>4</duration><staff>2</staff></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "voice_piano.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = load_reference_score(p)
    assert score.baseline_bpm == pytest.approx(80.0)
    assert score.time_signatures[0].numerator == 8
    assert score.time_signatures[0].denominator == 8
    hands = {n.pitch: n.hand for n in score.notes}
    assert hands[60] == "RH"
    assert hands[48] == "LH"


def test_musicxml_double_dotted_metronome_pickup_and_grace(tmp_path: Path) -> None:
    xml = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="3.1">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
    <measure number="0" implicit="yes">
      <attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>
      <direction><direction-type><metronome><beat-unit>quarter</beat-unit><beat-unit-dot/><beat-unit-dot/><per-minute>60</per-minute></metronome></direction-type></direction>
      <note><pitch><step>G</step><octave>4</octave></pitch><duration>1</duration></note>
    </measure>
    <measure number="1">
      <note><grace/><pitch><step>D</step><octave>5</octave></pitch></note>
      <note><pitch><step>C</step><octave>5</octave></pitch><duration>4</duration></note>
    </measure>
  </part>
</score-partwise>"""
    p = tmp_path / "pickup.musicxml"
    p.write_text(xml, encoding="utf-8")
    score = load_reference_score(p)
    assert score.baseline_bpm == pytest.approx(105.0)
    assert [b[0] for b in score.measure_bounds_s] == [0, 1]
    assert len(score.notes) == 3  # pickup G4, grace D5, main C5
    grace = [n for n in score.notes if n.pitch == 74][0]
    assert grace.measure == 1
    assert grace.duration_s == pytest.approx(0.05)


def test_oversized_plain_xml_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import midi_practice_analyzer.musicxml as musicxml_mod

    assert musicxml_mod._MAX_MXL_UNCOMPRESSED_BYTES == 50 * 1024 * 1024
    xml_path = tmp_path / "oversized.musicxml"
    xml_path.write_text(SAMPLE_GRAND_STAFF_XML, encoding="utf-8")

    monkeypatch.setattr(musicxml_mod, "_MAX_MXL_UNCOMPRESSED_BYTES", 64)
    with pytest.raises(ValueError, match="exceeds size limit"):
        load_reference_score(xml_path)
