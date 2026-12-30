# midi-practice-analyzer

A CLI-first **MIDI piano practice analyzer** that converts recorded `.mid` performances (and optional live USB-MIDI or acoustic `.wav` captures) into bar-level practice feedback.

The tool answers a single question: **which bars need work, and what went wrong there** — accuracy, local timing, evenness, hand balance, chord synchrony, or pedalling. Expressive *rubato*, rolled chords, and inter-phrase pauses are separated from local rhythmic instability, and raw quantitative metrics are reported alongside configurable thresholds rather than rigid pass/fail grades.

![Real-piece piano-roll diff preview (Bach BWV 866, bars 1–3)](docs/bwv866-bars1-3-diff.svg)

*Inline SVG piano-roll diff generated from a real USB-MIDI practice excerpt of J. S. Bach's Prelude in B-flat major (BWV 866, auto-detected as `m.1–m.3` of 20 via subsequence DTW; 81 notes, 96.4% accuracy, 14.2 ms mean `|local timing|`): reference score ghosts, green on-time matches with inner duration ticks, red wrong pitch (`G2 → F2` in m.2), yellow late note, and pink dashed missed notes (`D3`, `E3` in m.3).*

---

## Features

- **Score-free analysis (any `.mid`):**
  - Tempo curve and rush/drag deviation windows against median tempo or `--target-bpm`.
  - Articulation evenness: median IOI, IQR, pause-filtered IOI CV alongside raw CV, plus overall and per-hand velocity standard deviation.
  - Hand balance (`LH` vs. `RH` mean velocity and ratio) with configurable `--split-pitch` (default MIDI 60 / C4).
  - Chord synchrony (onset spread in ms, separating tight chords, sloppy chords, and wide rolls).
  - Pedal tracking for sustain (`CC 64` — separate `key_release_s` / `pedal_release_s` and harmonic pedal-bleed detection), soft / *una corda* (`CC 67`), and sostenuto (`CC 66`).
- **Score-aligned DTW (`--reference <score.mid|score.musicxml|score.mxl>`):**
  - Supports `.mid` and zero-dependency stdlib MusicXML (`.xml`, `.musicxml`, `.mxl`) reference scores with engraved `(measure, beat)`, tied-note merging, and `<staff>` RH/LH attribution.
  - Coarse-to-fine Sakoe-Chiba DTW over 12-bin pitch-chroma frames, automatic subsequence DTW for partial practice excerpts, and explicit `--bars START-END` slicing.
  - Anchor-bounded chord rescue so rolled or pause-shifted block chords match cleanly instead of being double-counted as missed + extra.
  - Decouples **local bar-internal timing error** (Theil-Sen median-slope fit per bar, used in problem-bar scoring) from **cumulative global drift** (informational).
  - Uses score track/staff RH/LH attribution for hand balance when available (handles hand crossings over C4).
  - Transparent, weighted **Top Problem Bars** ranking.
- **Self-contained HTML/SVG visual report (`--html report.html`):** zero external plotting dependencies — inline SVG piano-roll diff with sticky pitch axis, sustain pedal lane, BPM-by-bar curve, and per-bar problem heatmap.
- **SQLite longitudinal practice log:** `log`, `history`, and `compare <take_a> <take_b>` with schema v2 migrations to track bar-by-bar progress across sessions.
- **Optional live capture, browser visualizer, and acoustic prototype:**
  - `record` CLI command (`python-rtmidi`) and `transcribe` acoustic `.wav`-to-`.mid` prototype (zero-dep NumPy DSP + optional `basic-pitch`).
  - Browser visualizer ([tools/live_visualizer.html](tools/live_visualizer.html)) served by [tools/serve_visualizer.py](tools/serve_visualizer.py): live USB-MIDI piano roll, **Microphone (Acoustic)** `.wav` capture, in-browser **Analyze…** modal, and **automatic reference score recommendation** (`POST /api/recommend` powered by `recommend.py`).
  - PipeWire/FluidSynth piano monitor ([tools/play_piano.py](tools/play_piano.py)).

---

## Measured Real-Repertoire Results

End-to-end timings (`parse_midi` + `load_reference_score` + `analyze_midi`, single-threaded Python/NumPy on Linux) measured on real USB-MIDI practice takes aligned against public-domain classical MIDI scores:

| Piece & take | Alignment mode | Bars aligned | Played notes (duration) | Accuracy | Matched / Wrong / Missed / Extra | Mean `\|local timing\|` | Runtime |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bach, Prelude in B-flat major (BWV 866) — drill | Auto-excerpt | `m.1–m.3 / 20` | 81 (12.6 s) | 96.4% | 80 / 1 / 2 / 0 | 14.2 ms | 0.21 s |
| Bach, Prelude in B-flat major (BWV 866) — full run | Full DTW | `m.1–m.20 / 20` | 642 (82.8 s) | 99.2% | 630 / 3 / 2 / 9 | 48.8 ms | 0.45 s |
| Brahms, Rhapsody in G minor (Op. 79 No. 2) — excerpt | Auto-excerpt | `m.33–m.73 / 155` | 1,009 (113.3 s) | 97.6% | 926 / 13 / 10 / 70 | 47.4 ms | 3.85 s |
| Chopin, Étude in F minor (Op. 10 No. 9) — full run | Full DTW | `m.1–m.69 / 69` | 1,183 (119.1 s) | 89.1% | 1,099 / 16 / 119 / 68 | 33.5 ms | 1.12 s |

---

## Real-World Edge Cases & Lessons Learned

Testing on real classical MIDI scores, live USB-MIDI takes, and acoustic microphone recordings uncovered failure modes that did not appear in clean synthetic fixtures:

- **0-tick notes vs. same-tick retriggers (`src/midi_practice_analyzer/parser.py`):** `_event_priority()` sorts `note_off` (priority 2) before `note_on` (priority 4) at equal ticks so legato same-pitch retriggers close the previous note before opening the next. However, real MIDI exports occasionally contain 0-tick notes (`note_on` immediately followed by `note_off` on the same track and tick), which that rule turns into dangling notes held until EOF. `_collect_timed_events()` tracks per-track `same_tick_on[(channel, pitch)]` counts and flips a matching same-tick `note_off` (or velocity-0 `note_on`) to priority 5 so it pairs immediately after its own `note_on`.
- **Alberti-bass / broken-chord guard in pedal-bleed detection (`src/midi_practice_analyzer/metrics.py`):** Flagging every new pitch class introduced during a `CC 64` hold produces constant false positives on arpeggios and Alberti accompaniments where upper voices oscillate over a sustained bass note. `_compute_pedal_metrics()` requires a bass-register shift (`cand_bass_pc != anchor_bass_pc` and `cand_bass_pitch <= anchor_bass_pitch + 2` semitones) paired with either `>= 2` new pitch classes or a new harmonic bass pitch class outside `held_pcs`, held for at least `0.10 s`.
- **Leading silence, subsequence teleportation, and anchor-bounded chord rescue (`src/midi_practice_analyzer/align.py`):**
  - `align_to_score()` trims leading/trailing silence before chroma extraction (keeping `pedal_release_s` capped at `+2.0 s` past `key_release_s`) so dead air after pressing Record does not warp path endpoints.
  - `_dtw_subsequence()` uses step set `{(1,1), (1,2), (2,1), (1,3), (3,1)}` (0.33×–3.0× tempo) and charges the full frame cost of every skipped reference frame on `(2,1)` / `(3,1)` steps so an expressive pause cannot cheaply teleport across a mismatched bar, plus a small `0.02` linear early bias to prefer the first occurrence on identical written-out repeats.
  - Stage 1b rescues rolled or pause-shifted block chords (`>= 2` shared pitches within `1.25 s`) strictly inside the performed-time bracket of adjacent matched anchors (`_anchor_perf_bounds()`), and per-bar timing errors are computed against a per-bar Theil-Sen median-slope linear fit so an expressive pause in one bar never penalizes downstream bars.
- **Deep-bass frequency resolution and harmonic gating (`src/midi_practice_analyzer/audio.py`):** In the zero-dependency STFT transcriber (`frame_size=4096`, `n_fft=16384`), semitones below C3 (MIDI 48) are close enough in Hz that a `±40`-cent bin window ties adjacent bass keys on the same FFT bin, while acoustic piano fundamentals are often weaker than their 2nd/3rd harmonics. Below MIDI 48, `_pitch_energy_matrix()` linearly interpolates the spectrum at exact `f0 / df` and applies a gated geometric boost `sqrt(e_f0 * (e_f0 + 0.5 * e_h2 + 0.3 * e_h3))` only when `e_f0 >= 0.04 * raw_global_max`, lifting genuine weak-fundamental bass notes without letting upper harmonics hallucinate false sub-octaves; `transcribe_audio_dsp()` then enforces strict pitch-axis peak superiority and suppresses `+12/+19/+24/+28` overtone ghosts.

---

## Architecture

```text
Recorded .mid / .wav (+ optional reference .mid / .musicxml / .mxl, or live USB-MIDI)
        │
        ▼
  models.py   ──▶ Shared dataclasses (TempoEvent, TimeSignatureEvent, ScoreNote, ReferenceScore)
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

# Optional system package for tools/play_piano.py (PipeWire/FluidSynth piano monitor):
#   Fedora:        sudo dnf install fluidsynth fluid-soundfont-gm
#   Debian/Ubuntu: sudo apt install libfluidsynth3 fluid-soundfont-gm
#   Arch:          sudo pacman -S fluidsynth soundfont-fluid
```

Regenerate the deterministic synthetic fixtures:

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

### 2. Score-aligned DTW + HTML/SVG visual report (reproducible synthetic fixture)

```bash
midi-analyze analyze fixtures/05_wrong_and_dropped_note.mid \
  --reference fixtures/05_reference.mid \
  --html report.html
```

![Synthetic 4-bar piano-roll diff](docs/piano-roll-diff-preview.svg)

*Synthetic 4-bar fixture (`fixtures/05_wrong_and_dropped_note.mid` vs. `fixtures/05_reference.mid`): injected wrong pitch (`E4 → F#4` in m.2) and dropped note (`C5` in m.3).*

CLI output on the synthetic fixture:

```text
MIDI Practice Analysis — 05_wrong_and_dropped_note.mid
========================================================
Duration: 7.92s | Notes: 15 | Onset clusters: 15

Tempo & Drift (score-aligned bars)
  Baseline (median bar): 120.0 BPM | Median bar: 120.0 BPM
  Bar range: 120.0–120.0 BPM | Max rush: +0.0% | Max drag: +0.0%
  Cluster IOI median: 120.0 BPM (local 120.0–120.0 BPM)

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

### 3. Practice log, history, and take-over-take comparison

```bash
# Log takes into SQLite (defaults to ~/.local/share/midi-practice-analyzer/practice.db)
midi-analyze log take1.mid --piece bwv-866 --reference score.mid --subdivision 8 --note "first pass"
midi-analyze log take2.mid --piece bwv-866 --reference score.mid --subdivision 8 --note "fixed m.2"

# Review history and compare two takes bar-by-bar
midi-analyze history --piece bwv-866
midi-analyze compare 1 2
```

### 4. Live USB-MIDI capture, browser visualizer, and automatic score recommendation

```bash
# CLI live capture (requires optional [live] extra)
midi-analyze record --list-ports
midi-analyze record --piece bwv-866 --reference score.mid --subdivision 8 --log --html report.html

# Browser visualizer + local analyzer server (USB-MIDI or Microphone acoustic recording)
python tools/serve_visualizer.py --scores-dir ./scores
# Open http://127.0.0.1:8765/live_visualizer.html
```

In the browser visualizer ([tools/live_visualizer.html](tools/live_visualizer.html) + [tools/serve_visualizer.py](tools/serve_visualizer.py)):
- **USB-MIDI or Microphone (Acoustic):** select a USB-MIDI controller for real-time scrolling keys and `.mid` recording, or select **`🎤 Microphone (Acoustic)`** in the **Input** dropdown to capture a 16-bit mono `.wav` take and transcribe it via `basic-pitch` (when installed) or the built-in DSP backend.
- **In-browser Analyze… modal:** analyze a just-recorded take (`.mid` or mic `.wav`) or upload any `.mid` / uncompressed `.wav` file (plus `.mp3`, `.m4a`, `.flac`, or `.ogg` when `[audio]` / `basic-pitch` is installed) against a `.mid` / `.musicxml` / `.mxl` reference score and open the generated HTML/SVG report.
- **Automatic reference score recommendation:** `tools/serve_visualizer.py` exposes `POST /api/recommend` (scanning `scores/`, `~/Downloads`, `~/Music`, plus any `--scores-dir` folders) so the **Analyze…** modal ranks the closest matching reference scores automatically. The same matcher is available from the CLI via `midi-analyze recommend <take.mid> --scores-dir ./scores` (and `midi-analyze --version`).

> **Acoustic silent-system piano without a MIDI OUT port?** See [docs/hardware-midi-tap.md](docs/hardware-midi-tap.md) for a non-destructive DIN-5 MIDI OUT tap (Yamaha b1 Silent SI) that feeds any standard DIN-5-to-USB MIDI interface.

### 5. Acoustic audio-to-MIDI prototype (`.wav` → `.mid`)

```bash
# Built-in zero-dependency NumPy DSP transcriber (uncompressed .wav)
midi-analyze transcribe recording.wav --analyze --reference score.musicxml --html report.html

# Or with optional neural backend (`pip install -e ".[audio]"`)
midi-analyze transcribe recording.wav --backend basic-pitch --analyze
```

---

## Testing

All tests run deterministically offline against synthetic `.mid` fixtures with no hardware required:

```bash
pytest -v
```

---

## Limitations

- **Single-pass assumption for DTW:** Full-score and subsequence DTW expect a continuous forward pass. Skipping repeats or restarting mid-take degrades alignment — slice with `--bars` or record separate passes.
- **Solo-piano references:** Multi-instrument MIDI/MusicXML arrangements should be reduced to piano tracks/parts before passing to `--reference`.
- **Acoustic audio-to-MIDI (`transcribe`):** The built-in NumPy DSP backend targets clean solo-piano `.wav` recordings; dense polyphony and heavy sustain pedal benefit from installing the optional `[audio]` (`basic-pitch`) neural backend.
- **Score-free hand balance:** Without a two-track reference score, LH/RH attribution falls back to a fixed pitch split (`--split-pitch`, default MIDI 60 / C4).

---

## License

MIT — see [LICENSE](LICENSE).
