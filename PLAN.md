# midi-practice-analyzer — Project Plan (Historical v0.1 Design Doc)

> **Status:** Historical scaffold preserved for reference. All core phases described here are implemented and superseded by the current `v0.4.0` architecture documented in [README.md](README.md) (including zero-dependency stdlib MusicXML loading in `musicxml.py` instead of `music21`, offline DSP/audio transcription in `audio.py`, live capture in `record.py`, and automatic reference recommendation in `recommend.py`).

## 1. Goal

Build a clean, CLI-first **MIDI piano practice analyser** that turns recorded performances (`.mid` files, and optionally live USB-MIDI) into concrete, bar-level practice feedback — designed as a genuinely useful personal tool and a portfolio-ready GitHub repository.

The core question the repo answers:
> **Which exact bars need work, and what specifically went wrong there — timing, evenness, balance, voicing, pedalling, or accuracy?**

It can be developed, tested, and benchmarked completely offline at any hour using synthetic fixtures and public classical MIDI datasets — no external hardware or environmental luck required.

---

## 2. Scope & Design Principles

- **What it is:** An offline-first MIDI analyser with a **score-free v1** (IOI-based timing, evenness, balance, chord spread, pedal analysis), a **score-aligned v2** (Dynamic Time Warping against a reference `.mid` or MusicXML score), a **SQLite practice log** for take-over-take progress, and a **self-contained HTML/SVG visual report** (piano-roll diff + BPM-by-bar plot).
- **What it is not (v1):** Not a DAW, not a live GUI metronome, and not an acoustic audio transcriber. Audio-to-MIDI (e.g. for an acoustic-only piano) is strictly an optional later extension.
- **Core rule — measure honestly, do not police musicality:** Expressive *rubato*, rolled chords, and intentional phrasing are not bugs. Report raw quantitative metrics alongside configurable thresholds rather than hardcoding rigid "robot" pass/fail grades.
- **Zero-hardware testability:** Every core module and CI test must run deterministically against tiny synthetic `.mid` files with no physical piano attached.

---

## 3. High-Level Pipeline

```text
Input: recorded .mid  (+ optional reference .mid / MusicXML, or live USB-MIDI)
        │
        ▼
  1. Parse & Normalise           (parser.py)
        │  pair note_on / note_off (incl. vel=0 note_off), handle tempo maps
        │  & time signatures, track sustain pedal (CC 64), emit NoteEvent list
        ▼
  2. Beat Tracking & Alignment   (align.py)
        │  • Tier 1 (score-free): onset clustering + sliding-window IOI / BPM
        │  • Tier 2 (score-aligned): chroma/pitch-set DTW vs. reference score
        │    maps every played note to (measure, beat) and classifies
        │    hit / wrong / extra / missed
        ▼
  3. Practice Metrics            (metrics.py)
        │  tempo drift, IOI & velocity evenness, hand balance (LH vs RH),
        │  chord synchrony (ms spread), pedal bleed, problem-bar ranking
        ▼
  4. Longitudinal Store          (store.py)
        │  SQLite log per take: piece ID, timestamp, BPM target,
        │  summary metrics, per-bar stats for take-over-take diffs
        ▼
  5. Reporting & Visuals         (report.py)
           concise terminal summary (top problem bars, key ratios) +
           self-contained HTML/SVG piano-roll overlay & BPM-by-bar plot
```

---

## 4. Proposed Repo Layout

```text
midi-practice-analyzer/
├── PLAN.md
├── README.md
├── LICENSE                       # MIT
├── pyproject.toml                # Python 3.11+, minimal deps
├── src/midi_practice_analyzer/
│   ├── __init__.py
│   ├── cli.py                    # analyze / compare / log / record commands
│   ├── parser.py                 # .mid -> normalised NoteEvent & PedalEvent
│   ├── align.py                  # Tier 1 IOI tracker + Tier 2 DTW aligner
│   ├── metrics.py                # tempo, evenness, balance, chord, pedal stats
│   ├── store.py                  # SQLite practice history
│   └── report.py                 # terminal tables + HTML/SVG piano-roll diff
├── scripts/
│   └── make_fixtures.py          # generates synthetic .mid test takes
└── tests/
    ├── test_parser.py
    ├── test_metrics.py
    ├── test_align_dtw.py
    └── test_store.py
```

---

## 5. Tech Stack & Environment

- **Runtime:** Python 3.11+ inside a local `.venv`.
- **Core dependencies (lightweight):**
  - `mido` — MIDI parsing, writing, and tempo-map handling.
  - `numpy` — vectorised DTW cost matrix and summary statistics.
  - Stdlib `sqlite3`, `dataclasses`, `argparse`, `json` — zero extra bloat.
- **Optional extras (install only when needed):**
  - `[live]` — `python-rtmidi` for USB-MIDI capture using monotonic timestamps.
  - `[score]` — `music21` if MusicXML reference scores are added.
  - `[audio]` — later experimental extension for acoustic audio-to-MIDI transcription.
- **Visual output:** Prefer zero-dependency inline **SVG inside a single self-contained HTML file** (crisp, inspectable, easy to embed screenshots in the README) over pulling in heavy plotting frameworks.

---

## 6. Milestones

### Phase 0 — Foundation & Synthetic Fixtures
- [x] Initialise repo skeleton (`src/midi_practice_analyzer/`, `tests/`, `scripts/`), MIT licence, `.gitignore`, `pyproject.toml`, and Python 3.11 `.venv`.
- [x] Write `scripts/make_fixtures.py` to generate deterministic `.mid` fixtures with **known injected defects**:
  - A clean baseline scale / arpeggio / chorale passage.
  - A +15% tempo rush inside one specific section.
  - Uneven 16th-note velocities (weak-finger / thumb accent pattern).
  - Heavy left-hand imbalance (LH velocity +25 over RH).
  - A deliberate wrong note and a dropped note against a reference score.
  - A sloppy chord (e.g. 85 ms onset spread) vs. a tight chord (<15 ms).
  - Sustain pedal (`CC 64`) held across a clear harmonic change.

### Phase 1 — Score-Free MVP (Works on Any `.mid`)
- [x] Implement `parser.py`: pair `note_on` (vel > 0) with `note_off` / vel-0 `note_on`, preserve overlapping same-pitch retriggers, record both `key_release_s` and `pedal_release_s`, parse tempo & time-signature meta events.
- [x] Implement `align.py` (Tier 1): group near-simultaneous notes into onset clusters (configurable tolerance, e.g. 30–50 ms) and compute consecutive inter-onset intervals (`IOI`) and sliding-window local BPM.
- [x] Implement `metrics.py`:
  - Tempo drift curve (local BPM % delta from median/target).
  - Articulation evenness (`IOI` coefficient of variation and velocity std dev on running passages).
  - Hand balance (configurable split pitch, e.g. C4 / MIDI 60, reporting RH/LH velocity means and ratio).
  - Chord synchrony (ms spread per onset cluster, separating deliberate wide rolls via threshold).
  - Sustain-pedal bleed heuristic (pedal-down intervals spanning strong pitch-class/bass shifts).
- [x] Add `cli.py` (`analyze <take.mid>`) printing a clean terminal summary.
- [x] Unit tests assert every injected defect in Phase 0 fixtures is detected accurately.

### Phase 2 — Score Alignment via DTW (Tier 2)
- [x] Add reference score loading (`.mid` first, keeping the interface ready for MusicXML later).
- [x] Implement constrained **Dynamic Time Warping (DTW)** in `align.py` over frame-level pitch-chroma (12-bin) or piano-roll onset vectors, with a configurable Sakoe-Chiba band to keep runtime and memory bounded.
- [x] Project each performed note onto score `(measure, beat)` and classify **matched (with timing offset ms)**, **wrong pitch**, **extra note**, and **missed note**.
- [x] Upgrade hand balance to use **score track/staff assignment** when the reference score separates RH/LH (fixes repertoire where hands cross C4).
- [x] Rank **top problem bars** using a transparent, configurable weighted score (wrong/missed notes + timing outlier + evenness drop).
- [x] Validate against real public classical scores and expressive human recordings (validated on Bach BWV 866 Prelude + 3 live USB-MIDI takes; added leading-silence trim, sustained-chord tie-break, and automatic subsequence/excerpt DTW + `--bars`).

### Phase 3 — Visual Report, Longitudinal Log & Optional Live Capture
- [x] Implement `report.py`: generate a single self-contained **HTML/SVG report** containing:
  - Piano-roll overlay (reference vs. played notes, colour-coded early / late / wrong / missed).
  - BPM-by-bar curve with target band.
  - Per-bar problem heatmap (click/hover or readable bar table).
- [x] Implement `store.py`: SQLite practice history (`log`, `history`, `compare <take_a> <take_b>`) tracking whether flagged bars actually improved across sessions.
- [x] Optional `--live` capture command (`record --piece ...`) using `mido` + `python-rtmidi` with monotonic timestamps (requires USB-MIDI hardware).

### Phase 4 — GitHub Polish & Optional Extensions
- [x] Add GitHub Actions CI running `pytest` on Python 3.11+ (synthetic fixtures only, zero hardware).
- [x] Write a sharp `README.md` with a real piano-roll diff screenshot/SVG, quickstart CLI examples, architecture overview, and honest limitations.
- [x] Scrub any local/personal paths and prepare release metadata.
- [x] Optional follow-ups: MusicXML score input (zero-dep stdlib `.xml`/`.musicxml`/`.mxl` loader in `musicxml.py`), acoustic audio-to-MIDI prototype (zero-dep NumPy DSP + optional `basic-pitch` backend in `audio.py` + `transcribe` CLI).

---

## 7. Key Risks & Mitigations

| Risk | Why it matters | Mitigation |
| --- | --- | --- |
| **Musical *rubato* vs. rushing** | Expressive phrasing can look like timing errors | Report raw BPM deltas and offsets; use smooth local baselines & configurable tolerances |
| **Pedal vs. key release** | Staccato fingers under `CC 64` still ring musically | Track `key_release_s` and `pedal_release_s` separately from the start |
| **Hand crossing** | Fixed C4 split misattributes LH melody / RH low notes | Treat pitch split as score-free fallback only; use score staff/track in Tier 2 |
| **Repeats, jumps & false starts** | Naive DTW breaks if a take skips a repeat or restarts | Document single-pass assumption in v2; consider subsequence DTW for practice excerpts |
| **Messy real-world MIDI** | Overlapping same-pitch notes, missing `note_off`, mid-piece tempo changes | Test parser against edge-case fixtures and MAESTRO takes early; flush dangling notes cleanly |
| **Scope creep into web UI / audio** | Delays shipping a working, polished tool | Keep v1 CLI + static HTML/SVG only; defer live GUI and acoustic transcription |

---

## 8. Confirmed Decisions

1. **Primary input source:** USB-MIDI controller — enables Phase 3 `--live` capture directly.
2. **First milestone order:** Ship **score-free Phase 1** first (fastest end-to-end CLI), then add DTW score alignment in Phase 2.
3. **Report format:** Zero-dependency inline **SVG inside a single self-contained HTML file**.

---

## 9. Next Concrete Step

Confirm the three open decisions above, then scaffold `midi-practice-analyzer` with `pyproject.toml`, Python 3.11 `.venv`, `scripts/make_fixtures.py`, and Phase 1 (`parser.py` + `metrics.py` + terminal CLI) verified against the synthetic defect fixtures.
