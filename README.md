# midi-practice-analyzer

A clean, CLI-first **MIDI piano practice analyzer** that turns recorded `.mid` performances (and optional live USB-MIDI captures) into concrete, bar-level practice feedback.

> **Core question:** Which exact bars need work, and what specifically went wrong there — accuracy, timing, evenness, hand balance, chord synchrony, or pedalling?

Designed to **measure honestly without policing musicality**: expressive *rubato*, rolled chords, and inter-phrase pauses are separated from local rhythmic instability, and raw quantitative metrics are always reported alongside configurable thresholds.

![Piano-roll diff preview](docs/piano-roll-diff-preview.svg)

*Inline SVG piano-roll diff from `fixtures/05_wrong_and_dropped_note.mid` vs. `fixtures/05_reference.mid`: reference score ghosts, green matched notes, red wrong pitch with dashed connector (`E4 → F#4` in m.2), and dashed pink missed note (`C5` in m.3).*

---

## Features

- **Score-free analysis (works on any `.mid`):**
  - Tempo curve & rush/drag deviation windows against median or `--target-bpm`.
  - Articulation evenness: median IOI, IQR, pause-filtered IOI CV (robust to inter-phrase pauses) alongside raw CV, plus velocity std dev.
  - Hand balance (`LH` vs. `RH` mean velocity & ratio) with configurable split pitch.
  - Chord synchrony (onset spread in ms, distinguishing tight chords, sloppy chords, and wide rolls).
  - Pedal tracking for sustain (`CC 64` — separate `key_release_s` / `pedal_release_s` and harmonic pedal-bleed detection), soft / *una corda* (`CC 67`), and sostenuto (`CC 66`) across parsing, CLI/HTML reports, and live capture/visualizer.
- **Score-aligned DTW (pass `--reference <score.mid|score.musicxml|score.mxl>`):**
  - Supports both `.mid` and zero-dependency MusicXML (`.xml`, `.musicxml`, `.mxl`) reference scores with exact engraved `(measure, beat)`, tied-note merging, and `<staff>` RH/LH attribution.
  - Constrained Sakoe-Chiba DTW over 12-bin pitch-chroma frames with automatic subsequence (excerpt) DTW and explicit `--bars START-END` slicing.
  - Anchor-bounded chord rescue so expressively rolled/shifted block chords surrounded by pauses are matched cleanly instead of double-counted as missed + extra.
  - Separates **local bar-internal timing error** (used in problem-bar scoring) from **cumulative global drift** (informational metadata).
  - Automatic RH/LH track-based hand balance when the reference score separates hands (handles hand crossings over C4).
  - Transparent, weighted **Top Problem Bars** ranking.
- **Self-contained HTML/SVG visual report (`--html report.html`):** zero external plotting dependencies — inline SVG piano-roll diff overlay, BPM-by-bar curve, and per-bar problem heatmap.
- **SQLite longitudinal practice log:** `log`, `history`, and `compare <take_a> <take_b>` to track whether problem bars actually improve across sessions.
- **Optional live USB-MIDI capture, browser visualizer & acoustic prototype:**
  - `record` CLI command (`python-rtmidi`) and `transcribe` acoustic `.wav`-to-`.mid` prototype (zero-dep NumPy DSP + optional `basic-pitch`).
  - Standalone browser visualizer ([tools/live_visualizer.html](tools/live_visualizer.html)) backed by [tools/serve_visualizer.py](tools/serve_visualizer.py): live USB-MIDI piano roll, **Microphone (Acoustic)** `.wav` recording mode, direct MIDI/audio analysis via the **Analyze…** modal, and **automatic reference score recommendation** (`/api/recommend` powered by `recommend.py`).
  - PipeWire/FluidSynth piano monitor ([tools/play_piano.py](tools/play_piano.py)).

---

## Architecture

```text
Recorded .mid / .wav (+ optional reference .mid / .musicxml / .mxl, or live USB-MIDI)
        │
        ▼
  models.py   ──▶ Shared core dataclasses (TempoEvent, TimeSignatureEvent, ScoreNote, ReferenceScore)
  midi_io.py  ──▶ Deterministic SMF serialization (RecordedEvent, write_recorded_events)
  parser.py   ──▶ NoteEvent (key_release_s + pedal_release_s), PedalEvent, tempo/time-sig map
  musicxml.py ──▶ Zero-dependency .xml/.musicxml/.mxl loader (ties, voices, grand-staff hands)
  audio.py    ──▶ Offline WAV/IEEE-float DSP transcriber (+ optional basic-pitch backend)
  record.py   ──▶ Optional callback-driven USB-MIDI live capture (python-rtmidi)
        │
        ▼
  align.py    ──▶ Tier 1: onset clustering, IOIs, sliding-window BPM
        │         Tier 2: coarse-to-fine Sakoe-Chiba / subsequence DTW + bisect matching
        ▼
  metrics.py  ──▶ tempo drift, per-hand velocity & pause-robust IOI evenness, hand balance,
        │         chord synchrony, pedal bleed, local bar timing & problem-bar ranking
        ├──▶ recommend.py (register-aware cached chroma matcher for auto reference picking)
        ├──▶ store.py     (SQLite v2 history with migrations: log / history / compare)
        ├──▶ report.py    (self-contained HTML/SVG diff, CC 64 lane, sticky axis, zoom, heatmap)
        └──▶ cli.py       (midi-analyze CLI: analyze/log/history/compare/record/transcribe/recommend)
```

---

## Quickstart

Requires **Python 3.11+**.

```bash
git clone https://github.com/shymmiu/midi-practice-analyzer.git
cd midi-practice-analyzer
python3.11 -m venv .venv
source .venv/bin/activate

# Core install (mido + numpy only)
pip install -e .

# Optional extras
pip install -e ".[dev]"    # pytest, ruff, mypy
pip install -e ".[live]"   # python-rtmidi for `midi-analyze record`
pip install -e ".[audio]"  # basic-pitch for neural audio-to-MIDI & compressed audio formats

# Optional system package for tools/play_piano.py (PipeWire/FluidSynth grand piano monitor):
#   Fedora:        sudo dnf install fluidsynth fluid-soundfont-gm
#   Debian/Ubuntu: sudo apt install libfluidsynth3 fluid-soundfont-gm
#   Arch:          sudo pacman -S fluidsynth soundfont-fluid
```

Generate (or regenerate) the deterministic synthetic fixtures:

```bash
python scripts/make_fixtures.py
```

---

## CLI Usage

### 1. Score-free analysis

```bash
midi-analyze analyze fixtures/02_tempo_rush.mid --target-bpm 120
midi-analyze analyze fixtures/03_uneven_sixteenths.mid --subdivision 4
midi-analyze analyze fixtures/06_sloppy_vs_tight_chords.mid --json
```

### 2. Score-aligned DTW + HTML/SVG visual report

```bash
midi-analyze analyze fixtures/05_wrong_and_dropped_note.mid \
  --reference fixtures/05_reference.mid \
  --html report.html
```

Sample output:

```text
MIDI Practice Analysis — 05_wrong_and_dropped_note.mid
========================================================
Duration: 7.92s | Notes: 15 | Onset clusters: 15

Tempo & Drift
  Baseline (median): 120.0 BPM | Median: 120.0 BPM
  Local range: 120.0–120.0 BPM | Max rush: +0.0% | Max drag: +0.0%

Evenness
  IOI: median 500.0 ms (IQR 0.0 ms) | mean 535.7 ms | raw CV 24.0%
  Velocity: mean 75.0 | std 0.0 | worst window std 0.0

Score Alignment (DTW vs 05_reference.mid — 4 bars (m.1-m.4))
  Accuracy: 87.5% | Matched: 14 | Wrong: 1 | Missed: 1 | Extra: 0
  Pace ratio (perf/ref): 1.00x | Mean |local timing|: 0.0 ms | Global drift: 0 ms
  Top Problem Bars:
    m.2   score= 3.00  bpm=120.0  1 wrong (E4->F#4)
    m.3   score= 3.00  bpm=120.0  1 missed (C5)
```

For partial practice excerpts, subsequence DTW detects the played bar range automatically, or you can slice explicitly with `--bars 1-6`.

### 3. Practice log, history & take-over-take comparison

```bash
# Log takes into SQLite (defaults to ~/.local/share/midi-practice-analyzer/practice.db)
midi-analyze log take1.mid --piece bwv-866 --reference score.mid --subdivision 8 --note "first pass"
midi-analyze log take2.mid --piece bwv-866 --reference score.mid --subdivision 8 --note "fixed m.2"

# Review history and compare two takes bar-by-bar
midi-analyze history --piece bwv-866
midi-analyze compare 1 2
```

### 4. Live USB-MIDI capture, browser visualizer & automatic score recommendation

```bash
# CLI live capture (requires optional [live] extra)
midi-analyze record --list-ports
midi-analyze record --piece bwv-866 --reference score.mid --subdivision 8 --log --html report.html

# Browser visualizer + local analyzer server (USB-MIDI or Microphone acoustic recording)
python tools/serve_visualizer.py --scores-dir ./scores
# Open http://127.0.0.1:8765/live_visualizer.html
```

In the browser visualizer (`tools/live_visualizer.html` + `tools/serve_visualizer.py`):
- **USB-MIDI or Microphone (Acoustic):** pick your USB-MIDI controller for real-time scrolling keys & `.mid` recording, or pick **`🎤 Microphone (Acoustic)`** in the **Input** dropdown to record a 16-bit mono `.wav` take directly from your microphone and transcribe it via the acoustic backend (`basic-pitch` when installed, or built-in DSP).
- **In-browser Analyze… modal:** analyze the take you just recorded (`.mid` or mic `.wav`) or browse for any `.mid` or uncompressed `.wav` file (plus `.mp3`, `.m4a`, `.flac`, or `.ogg` when the optional `[audio]` / `basic-pitch` extra is installed) against a `.mid` / `.musicxml` / `.mxl` reference score and open the HTML/SVG report from the generated link.
- **Automatic reference score recommendation:** `tools/serve_visualizer.py` exposes `POST /api/recommend` (scanning `scores/`, `~/Downloads`, `~/Music`, plus any `--scores-dir` folders) so the **Analyze…** modal automatically suggests and ranks the closest matching reference scores for your take. You can also run it directly from the CLI via `midi-analyze recommend <take.mid> --scores-dir ./scores` (and `midi-analyze --version`).

> **Acoustic silent-system piano without a MIDI OUT port?** See the optional hardware companion note in [docs/hardware-midi-tap.md](docs/hardware-midi-tap.md) for a non-destructive DIN-5 MIDI OUT tap (Yamaha b1 Silent SI) that feeds any standard DIN-5-to-USB MIDI interface.

### 5. Acoustic audio-to-MIDI prototype (`.wav` → `.mid`)

```bash
# Built-in zero-dependency NumPy DSP transcriber (works offline on uncompressed .wav)
midi-analyze transcribe recording.wav --analyze --reference score.musicxml --html report.html

# Or with optional neural backend (`pip install -e ".[audio]"`)
midi-analyze transcribe recording.wav --backend basic-pitch --analyze
```

---

## Testing

All tests run deterministically offline against synthetic `.mid` fixtures with zero hardware required:

```bash
pytest -v
```

---

## Limitations

- **Single-pass assumption for DTW:** Full-score and subsequence DTW expect a continuous forward pass. Skipping repeats or restarting mid-take will degrade alignment — slice with `--bars` or record separate passes.
- **Solo-piano references:** Multi-instrument MIDI/MusicXML arrangements (strings, drums, accompaniment tracks) should be reduced to piano tracks/parts before passing to `--reference`.
- **Acoustic audio-to-MIDI (`transcribe`):** The built-in NumPy DSP backend is a lightweight prototype aimed at clean solo-piano `.wav` recordings (dry or lightly reverberant); dense polyphony and heavy sustain pedal benefit from installing the optional `[audio]` (`basic-pitch`) neural backend.
- **Score-free hand balance:** Without a two-track reference score, LH/RH attribution falls back to a fixed pitch split (`--split-pitch`, default MIDI 60 / C4).

---

## License

MIT — see [LICENSE](LICENSE).
