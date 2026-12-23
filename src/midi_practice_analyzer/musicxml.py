"""Zero-dependency MusicXML (.xml / .musicxml / .mxl) reference score loader.

Parses standard ``score-partwise`` MusicXML directly using Python's stdlib
``xml.etree.ElementTree`` and ``zipfile`` so engraved scores from MuseScore,
LilyPond, Dorico, Sibelius, or IMSLP load with exact ``(measure, beat)`` and
``<staff>`` RH/LH hand attribution — without requiring heavy optional installs.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .align import ReferenceScore, ScoreNote
from .parser import TimeSignatureEvent

_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def _strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def _find_child(elem: ET.Element, name: str) -> ET.Element | None:
    for child in elem:
        if _strip_ns(child.tag) == name:
            return child
    return None


def _iter_children(elem: ET.Element, name: str):
    for child in elem:
        if _strip_ns(child.tag) == name:
            yield child


def _read_xml_root(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            rootfile: str | None = None
            if "META-INF/container.xml" in zf.namelist():
                c_root = ET.fromstring(zf.read("META-INF/container.xml"))
                for elem in c_root.iter():
                    if _strip_ns(elem.tag) == "rootfile" and elem.attrib.get("full-path"):
                        rootfile = elem.attrib["full-path"]
                        break
            if rootfile is None:
                candidates = [
                    n
                    for n in zf.namelist()
                    if n.lower().endswith((".musicxml", ".xml")) and not n.startswith("META-INF/")
                ]
                if not candidates:
                    raise ValueError(f"No MusicXML document found inside archive: {path}")
                rootfile = candidates[0]
            return ET.fromstring(zf.read(rootfile))
    return ET.parse(path).getroot()


def _parse_pitch(pitch_elem: ET.Element) -> int:
    step_el = _find_child(pitch_elem, "step")
    oct_el = _find_child(pitch_elem, "octave")
    alter_el = _find_child(pitch_elem, "alter")
    if step_el is None or oct_el is None or not step_el.text or not oct_el.text:
        raise ValueError("Invalid MusicXML <pitch> element")
    step = step_el.text.strip().upper()
    octave = int(oct_el.text.strip())
    alter = int(round(float(alter_el.text.strip()))) if (alter_el is not None and alter_el.text) else 0
    return (octave + 1) * 12 + _STEP_TO_PC[step] + alter


def _extract_measure_tempo(measure_elem: ET.Element) -> float | None:
    """Extract the first tempo indication (in quarter-note BPM) inside a measure."""
    for elem in measure_elem.iter():
        tag = _strip_ns(elem.tag)
        if tag == "sound" and "tempo" in elem.attrib:
            try:
                val = float(elem.attrib["tempo"])
                if val > 0:
                    return val
            except ValueError:
                pass
        elif tag == "metronome":
            pm = _find_child(elem, "per-minute")
            bu = _find_child(elem, "beat-unit")
            if pm is not None and pm.text:
                try:
                    val = float(pm.text.strip())
                except ValueError:
                    continue
                unit = (bu.text.strip().lower() if bu is not None and bu.text else "quarter")
                mult = {
                    "whole": 4.0,
                    "half": 2.0,
                    "quarter": 1.0,
                    "eighth": 0.5,
                    "16th": 0.25,
                }.get(unit, 1.0)
                if _find_child(elem, "beat-unit-dot") is not None:
                    mult *= 1.5
                if val > 0:
                    return val * mult
    return None


def load_musicxml_score(path: str | Path) -> ReferenceScore:
    """Load a ``.xml``, ``.musicxml``, or ``.mxl`` score into a ``ReferenceScore``."""
    score_path = Path(path)
    root = _read_xml_root(score_path)
    if _strip_ns(root.tag) != "score-partwise":
        raise ValueError(
            f"Unsupported MusicXML root element <{_strip_ns(root.tag)}> (expected <score-partwise>)."
        )

    parts = list(_iter_children(root, "part"))
    if not parts:
        raise ValueError(f"No <part> elements found in {score_path}")

    # Pass 1: Build global measure timeline (time signatures, tempos, quarter-beats)
    # from the first part, then align all parts to the exact same measure clock.
    primary_measures = list(_iter_children(parts[0], "measure"))
    divisions_global = 1
    num, den = 4, 4
    tempo_bpm = 120.0
    cur_s = 0.0

    measure_bounds_s: list[tuple[int, float, float]] = []
    measure_quarter_beats: dict[int, float] = {}
    measure_meta: list[tuple[int, float, float, int, int]] = []  # (m_num, start_s, bpm, num, den)
    time_signatures: list[TimeSignatureEvent] = []
    seen_bpms: list[float] = []

    for m_idx, m_elem in enumerate(primary_measures, start=1):
        attrs = _find_child(m_elem, "attributes")
        if attrs is not None:
            div_el = _find_child(attrs, "divisions")
            if div_el is not None and div_el.text:
                divisions_global = max(1, int(round(float(div_el.text.strip()))))
            time_el = _find_child(attrs, "time")
            if time_el is not None:
                b_el = _find_child(time_el, "beats")
                bt_el = _find_child(time_el, "beat-type")
                if b_el is not None and bt_el is not None and b_el.text and bt_el.text:
                    num = int(b_el.text.strip())
                    den = int(bt_el.text.strip())
                    time_signatures.append(
                        TimeSignatureEvent(tick=0, time_s=cur_s, numerator=num, denominator=den)
                    )

        m_tempo = _extract_measure_tempo(m_elem)
        if m_tempo is not None:
            tempo_bpm = m_tempo
        seen_bpms.append(tempo_bpm)

        # Measure actual length in quarter-beats (handles pickup/anacrusis measures cleanly).
        max_div = 0
        cursor = 0
        for child in m_elem:
            ctag = _strip_ns(child.tag)
            if ctag == "note":
                if _find_child(child, "grace") is not None:
                    continue
                if _find_child(child, "chord") is not None:
                    continue
                d_el = _find_child(child, "duration")
                dur = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0
                cursor += dur
                if cursor > max_div:
                    max_div = cursor
            elif ctag == "backup":
                d_el = _find_child(child, "duration")
                dur = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0
                cursor = max(0, cursor - dur)
            elif ctag == "forward":
                d_el = _find_child(child, "duration")
                dur = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0
                cursor += dur
                if cursor > max_div:
                    max_div = cursor

        nominal_qbeats = num * (4.0 / den)
        actual_qbeats = (max_div / divisions_global) if max_div > 0 else nominal_qbeats
        # Clamp tiny rounding noise to nominal measure length, while preserving true pickups.
        if abs(actual_qbeats - nominal_qbeats) < 0.02:
            actual_qbeats = nominal_qbeats

        m_dur_s = actual_qbeats * (60.0 / tempo_bpm)
        measure_bounds_s.append((m_idx, cur_s, cur_s + m_dur_s))
        measure_quarter_beats[m_idx] = actual_qbeats
        measure_meta.append((m_idx, cur_s, tempo_bpm, num, den))
        cur_s += m_dur_s

    total_duration_s = cur_s
    if not time_signatures:
        time_signatures.append(TimeSignatureEvent(tick=0, time_s=0.0, numerator=4, denominator=4))

    # Pass 2: Extract notes across all parts & staves, merging tied continuations.
    # Raw tuple: [pitch, onset_s, duration_s, measure, beat, part_idx, staff_num]
    raw_notes: list[list] = []
    open_ties: dict[tuple[int, int, int], int] = {}  # (part_idx, staff, pitch) -> raw_notes index
    staves_seen: set[int] = set()

    for part_idx, part_elem in enumerate(parts):
        divisions = 1
        for m_idx, m_elem in enumerate(_iter_children(part_elem, "measure"), start=1):
            if m_idx > len(measure_meta):
                break
            _mn, m_start_s, m_bpm, _m_num, m_den = measure_meta[m_idx - 1]
            sec_per_qbeat = 60.0 / m_bpm

            attrs = _find_child(m_elem, "attributes")
            if attrs is not None:
                div_el = _find_child(attrs, "divisions")
                if div_el is not None and div_el.text:
                    divisions = max(1, int(round(float(div_el.text.strip()))))

            cursor_div = 0
            last_onset_div = 0

            for child in m_elem:
                ctag = _strip_ns(child.tag)
                if ctag == "backup":
                    d_el = _find_child(child, "duration")
                    dur = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0
                    cursor_div = max(0, cursor_div - dur)
                    continue
                if ctag == "forward":
                    d_el = _find_child(child, "duration")
                    dur = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0
                    cursor_div += dur
                    continue
                if ctag != "note":
                    continue
                if _find_child(child, "grace") is not None:
                    continue

                is_chord = _find_child(child, "chord") is not None
                d_el = _find_child(child, "duration")
                dur_div = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0

                if _find_child(child, "rest") is not None:
                    if not is_chord:
                        cursor_div += dur_div
                    continue

                pitch_el = _find_child(child, "pitch")
                if pitch_el is None:
                    if not is_chord:
                        cursor_div += dur_div
                    continue

                onset_div = last_onset_div if is_chord else cursor_div
                if not is_chord:
                    last_onset_div = cursor_div
                    cursor_div += dur_div

                pitch = _parse_pitch(pitch_el)
                staff_el = _find_child(child, "staff")
                staff = int(staff_el.text.strip()) if (staff_el is not None and staff_el.text) else 1
                staves_seen.add(staff)

                qbeat_offset = onset_div / divisions
                dur_s = (dur_div / divisions) * sec_per_qbeat
                onset_s = m_start_s + qbeat_offset * sec_per_qbeat
                beat_in_den = 1.0 + qbeat_offset * (m_den / 4.0)

                tie_types = {
                    t.attrib.get("type", "").lower()
                    for t in _iter_children(child, "tie")
                }
                tie_key = (part_idx, staff, pitch)

                if "stop" in tie_types and tie_key in open_ties:
                    prev_idx = open_ties[tie_key]
                    raw_notes[prev_idx][2] += dur_s
                    if "start" not in tie_types:
                        open_ties.pop(tie_key, None)
                else:
                    idx = len(raw_notes)
                    raw_notes.append([pitch, onset_s, max(0.02, dur_s), m_idx, round(beat_in_den, 3), part_idx, staff])
                    if "start" in tie_types:
                        open_ties[tie_key] = idx

    # Determine RH/LH assignment:
    # 1. Grand-staff piano MusicXML (staves 1 and 2 inside a part): 1 -> RH, 2 -> LH.
    # 2. Two separate <part>s: higher mean pitch -> RH, lower -> LH.
    has_track_hands = False
    hand_for_key: dict[tuple[int, int], str] = {}

    if staves_seen == {1, 2} and len(parts) == 1:
        has_track_hands = True
        hand_for_key[(0, 1)] = "RH"
        hand_for_key[(0, 2)] = "LH"
    elif len(parts) == 2:
        pitches_by_part: dict[int, list[int]] = defaultdict(list)
        for rn in raw_notes:
            pitches_by_part[rn[5]].append(rn[0])
        if pitches_by_part[0] and pitches_by_part[1]:
            has_track_hands = True
            if float(np.mean(pitches_by_part[0])) >= float(np.mean(pitches_by_part[1])):
                for st in staves_seen:
                    hand_for_key[(0, st)] = "RH"
                    hand_for_key[(1, st)] = "LH"
            else:
                for st in staves_seen:
                    hand_for_key[(0, st)] = "LH"
                    hand_for_key[(1, st)] = "RH"

    raw_notes.sort(key=lambda r: (r[1], r[0], r[5], r[6]))
    score_notes = [
        ScoreNote(
            index=i,
            pitch=rn[0],
            onset_s=rn[1],
            duration_s=rn[2],
            measure=rn[3],
            beat=rn[4],
            track=rn[6] - 1 if len(parts) == 1 else rn[5],
            channel=0,
            hand=hand_for_key.get((rn[5], rn[6])) if has_track_hands else None,
        )
        for i, rn in enumerate(raw_notes)
    ]

    baseline_bpm = float(np.median(seen_bpms)) if seen_bpms else 120.0
    return ReferenceScore(
        path=str(score_path),
        duration_s=total_duration_s,
        notes=score_notes,
        measure_bounds_s=measure_bounds_s,
        time_signatures=time_signatures,
        has_track_hands=has_track_hands,
        baseline_bpm=baseline_bpm,
        measure_quarter_beats=measure_quarter_beats,
    )
