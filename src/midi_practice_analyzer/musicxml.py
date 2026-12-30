"""Zero-dependency MusicXML (.xml / .musicxml / .mxl) reference score loader.

Parses standard ``score-partwise`` MusicXML directly using Python's stdlib
``xml.etree.ElementTree`` and ``zipfile`` so engraved scores from MuseScore,
LilyPond, Dorico, Sibelius, or IMSLP load with exact ``(measure, beat)`` and
``<staff>`` RH/LH hand attribution — without requiring heavy optional installs.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import logging
from pathlib import Path
import xml.etree.ElementTree as ET
import zipfile

import numpy as np

from .models import ReferenceScore, ScoreNote, TimeSignatureEvent

_LOG = logging.getLogger(__name__)
_STEP_TO_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MAX_MXL_UNCOMPRESSED_BYTES = 50 * 1024 * 1024  # 50 MiB zip-bomb guard


@dataclass(slots=True)
class _RawXmlNote:
    pitch: int
    onset_s: float
    duration_s: float
    measure: int
    beat: float
    part_idx: int
    staff: int
    is_grace: bool = False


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


def _read_zip_member_capped(zf: zipfile.ZipFile, name: str) -> bytes:
    info = zf.getinfo(name)
    if info.file_size > _MAX_MXL_UNCOMPRESSED_BYTES:
        raise ValueError(
            f"MusicXML archive member '{name}' exceeds size limit ({info.file_size} bytes)"
        )
    return zf.read(info)


def _read_xml_root(path: Path) -> ET.Element:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path, "r") as zf:
            rootfile: str | None = None
            if "META-INF/container.xml" in zf.namelist():
                c_root = ET.fromstring(_read_zip_member_capped(zf, "META-INF/container.xml"))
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
            return ET.fromstring(_read_zip_member_capped(zf, rootfile))
    file_size = path.stat().st_size
    if file_size > _MAX_MXL_UNCOMPRESSED_BYTES:
        raise ValueError(
            f"MusicXML file '{path.name}' exceeds size limit ({file_size} bytes)"
        )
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
                    "breve": 8.0,
                    "whole": 4.0,
                    "half": 2.0,
                    "quarter": 1.0,
                    "eighth": 0.5,
                    "16th": 0.25,
                    "32nd": 0.125,
                    "64th": 0.0625,
                }.get(unit, 1.0)
                n_dots = len(list(_iter_children(elem, "beat-unit-dot")))
                if n_dots > 0:
                    mult *= 2.0 - (0.5 ** n_dots)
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

    if any(_strip_ns(e.tag) in ("repeat", "ending") for e in root.iter()):
        _LOG.warning(
            "MusicXML score %s contains <repeat>/<ending> markings; traversing measures linearly.",
            score_path.name,
        )

    all_part_measures = [list(_iter_children(p, "measure")) for p in parts]
    # Pass 1: Build global measure timeline (time signatures, tempos, quarter-beats)
    # from the primary part while scanning all parts for tempo indications.
    primary_measures = all_part_measures[0]
    divisions_global = 1
    num, den = 4, 4
    tempo_bpm = 120.0
    cur_s = 0.0

    # Detect pickup/anacrusis measure numbering (number="0" or implicit="yes").
    has_pickup_m0 = False
    if primary_measures:
        m0 = primary_measures[0]
        if m0.attrib.get("number", "").strip() == "0" or m0.attrib.get("implicit", "").strip().lower() == "yes":
            has_pickup_m0 = True
    start_measure_num = 0 if has_pickup_m0 else 1

    measure_bounds_s: list[tuple[int, float, float]] = []
    measure_quarter_beats: dict[int, float] = {}
    measure_meta: list[tuple[int, float, float, int, int]] = []  # (m_num, start_s, bpm, num, den)
    time_signatures: list[TimeSignatureEvent] = []
    seen_bpms: list[float] = []

    for m_pos, m_elem in enumerate(primary_measures):
        m_idx = start_measure_num + m_pos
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
                    beats_txt = b_el.text.strip()
                    num = sum(int(tok.strip()) for tok in beats_txt.split("+") if tok.strip())
                    den = int(bt_el.text.strip())
                    time_signatures.append(
                        TimeSignatureEvent(tick=0, time_s=cur_s, numerator=num, denominator=den)
                    )

        m_tempo = None
        for p_measures in all_part_measures:
            if m_pos < len(p_measures):
                m_tempo = _extract_measure_tempo(p_measures[m_pos])
                if m_tempo is not None:
                    break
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
    raw_notes: list[_RawXmlNote] = []
    open_ties: dict[tuple[int, int, str, int], int] = {}  # (part_idx, staff, voice, pitch) -> index
    staves_seen: set[int] = set()
    staves_by_part: dict[int, set[int]] = defaultdict(set)

    for part_idx, p_measures in enumerate(all_part_measures):
        divisions = 1
        for m_pos, m_elem in enumerate(p_measures):
            if m_pos >= len(measure_meta):
                break
            m_idx, m_start_s, m_bpm, _m_num, m_den = measure_meta[m_pos]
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

                is_grace = _find_child(child, "grace") is not None
                is_chord = _find_child(child, "chord") is not None
                d_el = _find_child(child, "duration")
                dur_div = int(round(float(d_el.text.strip()))) if (d_el is not None and d_el.text) else 0

                if _find_child(child, "rest") is not None:
                    if not is_chord and not is_grace:
                        cursor_div += dur_div
                    continue

                pitch_el = _find_child(child, "pitch")
                if pitch_el is None:
                    if not is_chord and not is_grace:
                        cursor_div += dur_div
                    continue

                pitch = _parse_pitch(pitch_el)
                staff_el = _find_child(child, "staff")
                staff = int(staff_el.text.strip()) if (staff_el is not None and staff_el.text) else 1
                voice_el = _find_child(child, "voice")
                voice = voice_el.text.strip() if (voice_el is not None and voice_el.text) else "1"
                staves_seen.add(staff)
                staves_by_part[part_idx].add(staff)

                if is_grace:
                    qbeat_offset = cursor_div / divisions
                    onset_s = max(m_start_s, m_start_s + qbeat_offset * sec_per_qbeat - 0.04)
                    beat_in_den = 1.0 + qbeat_offset * (m_den / 4.0)
                    raw_notes.append(
                        _RawXmlNote(
                            pitch=pitch,
                            onset_s=onset_s,
                            duration_s=0.05,
                            measure=m_idx,
                            beat=round(beat_in_den, 3),
                            part_idx=part_idx,
                            staff=staff,
                            is_grace=True,
                        )
                    )
                    continue

                onset_div = last_onset_div if is_chord else cursor_div
                if not is_chord:
                    last_onset_div = cursor_div
                    cursor_div += dur_div

                qbeat_offset = onset_div / divisions
                dur_s = (dur_div / divisions) * sec_per_qbeat
                onset_s = m_start_s + qbeat_offset * sec_per_qbeat
                beat_in_den = 1.0 + qbeat_offset * (m_den / 4.0)

                tie_types = {
                    t.attrib.get("type", "").lower()
                    for t in _iter_children(child, "tie")
                }
                for notations in _iter_children(child, "notations"):
                    for tied in _iter_children(notations, "tied"):
                        tt = tied.attrib.get("type", "").lower()
                        if tt:
                            tie_types.add(tt)
                tie_key = (part_idx, staff, voice, pitch)

                if "stop" in tie_types and tie_key in open_ties:
                    prev_idx = open_ties[tie_key]
                    raw_notes[prev_idx].duration_s += dur_s
                    if "start" not in tie_types:
                        open_ties.pop(tie_key, None)
                else:
                    idx = len(raw_notes)
                    raw_notes.append(
                        _RawXmlNote(
                            pitch=pitch,
                            onset_s=onset_s,
                            duration_s=max(0.02, dur_s),
                            measure=m_idx,
                            beat=round(beat_in_den, 3),
                            part_idx=part_idx,
                            staff=staff,
                        )
                    )
                    if "start" in tie_types:
                        open_ties[tie_key] = idx

    # Determine RH/LH assignment:
    # 1. Any part with grand-staff staves {1, 2}: 1 -> RH, 2 -> LH (handles both solo Piano
    #    and Voice+Piano 2-part scores without mislabeling the piano part).
    # 2. Otherwise, two separate single-staff <part>s: higher mean pitch -> RH, lower -> LH.
    has_track_hands = False
    hand_for_key: dict[tuple[int, int], str] = {}

    grand_parts = [p for p, sts in staves_by_part.items() if sts == {1, 2}]
    if grand_parts:
        has_track_hands = True
        for p in grand_parts:
            hand_for_key[(p, 1)] = "RH"
            hand_for_key[(p, 2)] = "LH"
    elif len(parts) == 2:
        pitches_by_part: dict[int, list[int]] = defaultdict(list)
        for rn in raw_notes:
            pitches_by_part[rn.part_idx].append(rn.pitch)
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

    raw_notes.sort(key=lambda r: (r.onset_s, r.pitch, r.part_idx, r.staff))
    score_notes = [
        ScoreNote(
            index=i,
            pitch=rn.pitch,
            onset_s=rn.onset_s,
            duration_s=rn.duration_s,
            measure=rn.measure,
            beat=rn.beat,
            track=rn.staff - 1 if len(parts) == 1 else rn.part_idx,
            channel=0,
            hand=hand_for_key.get((rn.part_idx, rn.staff)) if has_track_hands else None,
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
