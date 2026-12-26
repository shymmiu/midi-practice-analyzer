"""Acoustic audio-to-MIDI prototype (offline NumPy DSP + optional neural backend).

Converts a solo-piano ``.wav`` recording into a Standard MIDI File (``.mid``)
that can be analyzed with the full ``midi-practice-analyzer`` pipeline.

Default backend (``dsp``):
- Zero extra dependencies (stdlib ``wave`` + ``numpy`` + ``mido``).
- Pitch-locked Hann-windowed STFT mapped to MIDI keys A0..C8 (21..108).
- Positive spectral-flux onset detection with harmonic-overtone suppression
  (prevents strong fundamentals from spawning false +12/+19/+24 ghost notes).
- Energy-decay release tracking and log-energy velocity mapping.

Optional backend (``basic-pitch``):
- Uses Spotify's ``basic_pitch`` neural audio-to-MIDI model when installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import wave

import mido
import numpy as np

from .record import RecordedEvent, write_recorded_events

PITCH_MIN = 21  # A0
PITCH_MAX = 108  # C8
NUM_KEYS = PITCH_MAX - PITCH_MIN + 1


@dataclass(frozen=True, slots=True)
class TranscribeConfig:
    """Tuning parameters for the NumPy DSP piano transcriber."""

    frame_size: int = 4096
    hop_size: int = 512
    onset_threshold_ratio: float = 0.22  # relative to max pitch flux
    min_energy_ratio: float = 0.08  # relative to max pitch energy
    min_note_dur_s: float = 0.06
    refractory_s: float = 0.075
    release_drop_ratio: float = 0.16  # release when energy drops below 16% of peak
    harmonic_suppress_ratio: float = 0.62  # suppress +12/+19/+24 if weaker than this * fundamental

    def __post_init__(self) -> None:
        if self.frame_size <= 0:
            raise ValueError("TranscribeConfig.frame_size must be > 0")
        if self.hop_size <= 0:
            raise ValueError("TranscribeConfig.hop_size must be > 0")
        if self.min_note_dur_s <= 0:
            raise ValueError("TranscribeConfig.min_note_dur_s must be > 0")
        if self.refractory_s < 0:
            raise ValueError("TranscribeConfig.refractory_s must be >= 0")


@dataclass(frozen=True, slots=True)
class TranscribedNote:
    pitch: int
    onset_s: float
    release_s: float
    velocity: int


def read_wav_mono(path: str | Path) -> tuple[np.ndarray, int]:
    """Read an uncompressed PCM ``.wav`` file into a normalised mono float32 array."""
    wav_path = Path(path)
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if n_frames == 0:
        return np.zeros(0, dtype=np.float32), sample_rate

    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        # Unpack 24-bit little-endian signed PCM
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        ints = np.where(ints >= 0x800000, ints - 0x1000000, ints)
        arr = ints.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        arr = arr.reshape(-1, n_channels).mean(axis=1)

    arr = arr - float(np.mean(arr))
    peak = float(np.max(np.abs(arr)))
    if peak > 1e-8:
        arr = arr / peak
    return arr.astype(np.float32, copy=False), sample_rate


def _pitch_energy_matrix(
    audio: np.ndarray,
    sample_rate: int,
    cfg: TranscribeConfig,
) -> tuple[np.ndarray, float]:
    """Compute a ``(n_frames, 88)`` magnitude matrix aligned to MIDI keys 21..108.

    Center-pads audio by ``frame_size // 2`` (so frame ``t`` is centred at exact
    time ``t * hop_size / sample_rate``) and uses a zero-padded FFT for crisp
    low-register frequency resolution without adjacent-semitone smearing.
    """
    win = cfg.frame_size
    hop = cfg.hop_size
    n_fft = max(16384, win * 4)
    pad = win // 2
    padded = np.pad(audio, (pad, pad), mode="constant")
    n = padded.size
    if n < win:
        padded = np.pad(padded, (0, win - n), mode="constant")
        n = padded.size

    n_frames = 1 + (n - win) // hop
    hann = np.hanning(win).astype(np.float32)

    # Strided framing (zero-copy view) + batched zero-padded rFFT
    stride = padded.strides[0]
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, win),
        strides=(hop * stride, stride),
    )
    spec = np.abs(np.fft.rfft(frames * hann[None, :], n=n_fft, axis=1)).astype(np.float32)
    df = sample_rate / float(n_fft)
    max_bin = spec.shape[1] - 1

    # Sample exact narrow peak (±1 zero-padded bin ≈ ±2.7 Hz) around each MIDI fundamental.
    energy = np.zeros((n_frames, NUM_KEYS), dtype=np.float32)
    for k in range(NUM_KEYS):
        pitch = PITCH_MIN + k
        f0 = 440.0 * (2.0 ** ((pitch - 69) / 12.0))
        b = int(round(f0 / df))
        if b < 1 or b > max_bin:
            continue
        b_lo = max(0, b - 1)
        b_hi = min(max_bin + 1, b + 2)
        energy[:, k] = np.max(spec[:, b_lo:b_hi], axis=1)

    hop_s = hop / float(sample_rate)
    return energy, hop_s


def transcribe_audio_dsp(
    audio: np.ndarray,
    sample_rate: int,
    config: TranscribeConfig | None = None,
) -> list[TranscribedNote]:
    """Transcribe mono float audio into piano ``TranscribedNote`` events using DSP."""
    cfg = config or TranscribeConfig()
    if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-6:
        return []

    energy, hop_s = _pitch_energy_matrix(audio, sample_rate, cfg)
    n_frames = energy.shape[0]
    global_max = float(np.max(energy))
    if global_max < 1e-6:
        return []

    # Positive first-order onset flux per key.
    flux = np.zeros_like(energy)
    flux[0] = energy[0]
    flux[1:] = np.maximum(0.0, energy[1:] - energy[:-1])

    flux_max = float(np.max(flux))
    onset_thresh = max(flux_max * cfg.onset_threshold_ratio, global_max * cfg.min_energy_ratio)
    min_energy = global_max * cfg.min_energy_ratio
    refrac_frames = max(1, int(round(cfg.refractory_s / hop_s)))

    # Collect raw onset peaks per key (local maximum in BOTH time flux AND pitch axis
    # so spectral main-lobe leakage never triggers neighbouring semitones).
    frame_candidates: dict[int, list[tuple[int, float]]] = {}
    for k in range(NUM_KEYS):
        f_col = flux[:, k]
        e_col = energy[:, k]
        last_on = -refrac_frames - 1
        for t in range(n_frames):
            val = float(f_col[t])
            if val < onset_thresh or float(e_col[t]) < min_energy:
                continue
            prev_v = float(f_col[t - 1]) if t > 0 else 0.0
            next_v = float(f_col[t + 1]) if t + 1 < n_frames else 0.0
            if not (val >= prev_v and val >= next_v and (t - last_on) >= refrac_frames):
                continue

            # Look ahead 2 frames for full attack peak energy and require a pitch-axis peak.
            t_end = min(n_frames, t + 3)
            e_peak = float(np.max(e_col[t:t_end]))
            left_e = float(np.max(energy[t:t_end, k - 1])) if k > 0 else 0.0
            right_e = float(np.max(energy[t:t_end, k + 1])) if k + 1 < NUM_KEYS else 0.0
            if e_peak < left_e or e_peak < right_e:
                continue

            frame_candidates.setdefault(t, []).append((PITCH_MIN + k, e_peak))
            last_on = t

    # Suppress harmonic ghost notes within ±1 frame (octave +12, 12th +19, 2-oct +24, 17th +28).
    harmonic_intervals = (12, 19, 24, 28)
    accepted: list[tuple[int, int, float]] = []  # (frame_t, pitch, peak_energy)
    all_times = sorted(frame_candidates.keys())

    # Build a quick lookup of pitch energy in nearby frames to suppress harmonics cleanly.
    for t in all_times:
        cands = sorted(frame_candidates[t], key=lambda item: item[0])  # low pitch to high
        kept_here: list[tuple[int, float]] = []
        # Include fundamentals already accepted 1 frame earlier (rolled/windowed attack).
        nearby_fundamentals: dict[int, float] = {
            p: ep for ft, p, ep in accepted if abs(ft - t) <= 1
        }
        for pitch, e_peak in cands:
            suppressed = False
            for h in harmonic_intervals:
                fund_p = pitch - h
                fund_e = nearby_fundamentals.get(fund_p)
                if fund_e is None:
                    # Also check sustained fundamental already sounding strongly at frame t.
                    if PITCH_MIN <= fund_p <= PITCH_MAX:
                        cur_fe = float(energy[t, fund_p - PITCH_MIN])
                        if cur_fe > min_energy * 2.0:
                            fund_e = cur_fe
                if fund_e is not None and e_peak < fund_e * cfg.harmonic_suppress_ratio:
                    suppressed = True
                    break
            if not suppressed:
                kept_here.append((pitch, e_peak))
                nearby_fundamentals[pitch] = e_peak
        for pitch, e_peak in kept_here:
            accepted.append((t, pitch, e_peak))

    if not accepted:
        return []

    # Track release frame per accepted onset and map amplitude to velocity 38..112.
    peak_max = max(ep for _, _, ep in accepted)
    notes: list[TranscribedNote] = []

    # Index next onset frame per pitch so notes terminate before a retrigger.
    next_onset_by_pitch: dict[int, list[int]] = {}
    for t, p, _ in accepted:
        next_onset_by_pitch.setdefault(p, []).append(t)

    for t, pitch, e_peak in accepted:
        k = pitch - PITCH_MIN
        # Find next onset of same pitch
        p_times = next_onset_by_pitch[pitch]
        idx = p_times.index(t)
        limit_t = p_times[idx + 1] if idx + 1 < len(p_times) else n_frames

        release_thresh = e_peak * cfg.release_drop_ratio
        rel_t = limit_t
        start_check = min(limit_t, t + max(2, int(round(cfg.min_note_dur_s / hop_s))))
        for u in range(start_check, limit_t):
            if float(energy[u, k]) < release_thresh:
                rel_t = u
                break

        onset_s = t * hop_s
        release_s = max(onset_s + cfg.min_note_dur_s, rel_t * hop_s)
        norm = max(0.0, min(1.0, e_peak / max(peak_max, 1e-8)))
        vel = int(round(38 + (norm ** 0.5) * 74))
        notes.append(TranscribedNote(pitch=pitch, onset_s=onset_s, release_s=release_s, velocity=vel))

    notes.sort(key=lambda n: (n.onset_s, n.pitch))
    return notes


def transcribe_wav_to_midi(
    audio_path: str | Path,
    output_midi_path: str | Path,
    *,
    backend: str = "auto",
    config: TranscribeConfig | None = None,
) -> tuple[Path, list[TranscribedNote], str]:
    """Transcribe an acoustic piano audio file to ``.mid``.

    Parameters
    ----------
    backend:
        ``"dsp"`` (built-in NumPy harmonic-suppressed STFT transcriber for ``.wav``),
        ``"basic-pitch"`` (optional Spotify neural backend), or ``"auto"`` (uses
        ``basic-pitch`` if installed, otherwise ``dsp``).

    Returns ``(output_midi_path, notes, backend_used)``.
    """
    in_path = Path(audio_path)
    out_path = Path(output_midi_path)
    if not in_path.exists():
        raise FileNotFoundError(f"Audio file not found: {in_path}")

    chosen = backend.lower()
    if chosen == "auto":
        try:
            import basic_pitch  # noqa: F401
            chosen = "basic-pitch"
        except ImportError:
            chosen = "dsp"

    if chosen == "basic-pitch":
        try:
            from basic_pitch.inference import predict
        except ImportError as exc:
            raise RuntimeError(
                "Backend 'basic-pitch' requires the optional [audio] extra "
                "(`pip install basic-pitch`). Use `--backend dsp` for zero-dep WAV transcription."
            ) from exc
        _model_out, midi_data, note_events = predict(
            str(in_path),
            onset_threshold=0.50,
            frame_threshold=0.30,
            minimum_note_length=65.0,
            minimum_frequency=27.5,
            maximum_frequency=4200.0,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        midi_data.write(str(out_path))
        transcribed = [
            TranscribedNote(
                pitch=int(ev[2]),
                onset_s=float(ev[0]),
                release_s=float(ev[1]),
                velocity=max(1, min(127, int(round(float(ev[3]) * 127)))),
            )
            for ev in note_events
        ]
        transcribed.sort(key=lambda n: (n.onset_s, n.pitch))
        return out_path, transcribed, "basic-pitch"

    if chosen != "dsp":
        raise ValueError(f"Unknown audio transcription backend '{backend}' (use auto, dsp, or basic-pitch).")

    if in_path.suffix.lower() != ".wav":
        raise ValueError(
            f"Built-in DSP backend supports uncompressed .wav files (got '{in_path.suffix}'). "
            "Convert with ffmpeg (`ffmpeg -i input.mp3 output.wav`) or install the optional [audio] backend."
        )

    audio, sr = read_wav_mono(in_path)
    notes = transcribe_audio_dsp(audio, sr, config=config)

    events: list[RecordedEvent] = []
    for n in notes:
        events.append(RecordedEvent(n.onset_s, mido.Message("note_on", note=n.pitch, velocity=n.velocity, channel=0)))
        events.append(RecordedEvent(n.release_s, mido.Message("note_off", note=n.pitch, velocity=0, channel=0)))

    saved = write_recorded_events(events, out_path)
    return saved, notes, "dsp"
