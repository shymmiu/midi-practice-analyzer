"""Automatic reference score recommendation for recorded MIDI/audio takes.

Matches a performed take against a library of candidate reference scores
(``.mid``, ``.midi``, ``.musicxml``, ``.mxl``, ``.xml``) using a fast coarse
subsequence chroma alignment so partial practice excerpts and different tempos
match reliably in milliseconds.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np

from .align import (
    DTWConfig,
    ReferenceScore,
    _dtw_subsequence,
    _extract_chroma_frames,
    load_reference_score,
)
from .parser import ParsedMidi

SCORE_EXTENSIONS = frozenset({".mid", ".midi", ".musicxml", ".mxl", ".xml"})
_USER_TAKE_PREFIX_RE = re.compile(r"^(practice-take|live-take|acoustic-take|take)[-_]", re.IGNORECASE)

_COARSE_CFG = DTWConfig(frame_s=0.15, onset_weight=1.6, sustain_weight=1.0)


@dataclass(frozen=True, slots=True)
class ScoreRecommendation:
    """A ranked reference score candidate with similarity confidence (0..100%)."""

    path: str
    name: str
    confidence_pct: float
    note_count: int
    measure_count: int


def discover_reference_scores(search_dirs: list[Path]) -> list[Path]:
    """Find candidate reference score files across ``search_dirs`` (non-recursive).

    Skips files whose names look like exported user practice takes.
    """
    seen: set[Path] = set()
    results: list[Path] = []
    for raw_dir in search_dirs:
        d = Path(raw_dir).expanduser()
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if not p.is_file():
                continue
            if p.suffix.lower() not in SCORE_EXTENSIONS:
                continue
            if _USER_TAKE_PREFIX_RE.match(p.name):
                continue
            resolved = p.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            results.append(resolved)
    return results


def _score_chroma_similarity(
    perf_feats: np.ndarray,
    perf_open_pc: np.ndarray,
    ref_feats: np.ndarray,
    ref_open_pc: np.ndarray,
) -> float:
    """Return a 0..1 similarity score between coarse chroma matrices."""
    if perf_feats.shape[0] == 0 or ref_feats.shape[0] == 0:
        return 0.0

    # Cap perf window to first ~25 seconds (166 coarse frames) for instant matching
    # even on multi-minute recordings.
    p_sub = perf_feats[:166]
    # Subsequence DTW finds the best-matching segment anywhere inside the candidate score.
    if ref_feats.shape[0] < 2 or p_sub.shape[0] < 2:
        sim = float(np.dot(perf_open_pc, ref_open_pc))
        return max(0.0, min(1.0, sim))

    path = _dtw_subsequence(ref_feats, p_sub)
    if not path:
        return 0.0

    r_idx = np.array([ri for ri, _ in path], dtype=int)
    p_idx = np.array([pi for _, pi in path], dtype=int)
    dots = np.sum(ref_feats[r_idx] * p_sub[p_idx], axis=1)
    dtw_sim = float(np.mean(np.clip(dots, 0.0, 1.0)))

    # Small bonus if the opening pitch-class profile matches closely (distinguishes
    # variations or multiple versions of the same piece cleanly).
    open_sim = float(np.clip(np.dot(perf_open_pc, ref_open_pc), 0.0, 1.0))
    return max(0.0, min(1.0, 0.85 * dtw_sim + 0.15 * open_sim))


def _opening_pc_vector(pitches: list[int], n: int = 16) -> np.ndarray:
    vec = np.zeros(12, dtype=np.float32)
    for p in pitches[:n]:
        vec[p % 12] += 1.0
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _extract_coarse_features(
    tuples: list[tuple[int, float, float]],
) -> tuple[np.ndarray, np.ndarray]:
    if not tuples:
        return np.zeros((0, 12), dtype=np.float32), np.zeros(12, dtype=np.float32)
    t0 = tuples[0][1]
    t1 = max(on + dur for _, on, dur in tuples)
    shifted = [(p, on - t0, dur) for p, on, dur in tuples]
    feats = _extract_chroma_frames(shifted, max(_COARSE_CFG.frame_s, t1 - t0), _COARSE_CFG)
    open_pc = _opening_pc_vector([p for p, _, _ in tuples])
    return feats, open_pc


class ReferenceLibrary:
    """In-memory cached index of candidate reference scores for fast recommendation."""

    def __init__(self, search_dirs: list[Path] | None = None) -> None:
        self.search_dirs = search_dirs or []
        # path -> (mtime_ns, ReferenceScore, coarse_feats, open_pc)
        self._cache: dict[Path, tuple[int, ReferenceScore, np.ndarray, np.ndarray]] = {}

    def _get_entry(self, path: Path) -> tuple[ReferenceScore, np.ndarray, np.ndarray] | None:
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return None
        cached = self._cache.get(path)
        if cached is not None and cached[0] == mtime:
            return cached[1], cached[2], cached[3]
        try:
            score = load_reference_score(path)
        except Exception:
            return None
        if not score.notes:
            return None
        tuples = [(n.pitch, n.onset_s, n.duration_s) for n in score.notes]
        feats, open_pc = _extract_coarse_features(tuples)
        self._cache[path] = (mtime, score, feats, open_pc)
        return score, feats, open_pc

    def recommend(
        self,
        parsed: ParsedMidi,
        *,
        candidate_paths: list[Path] | None = None,
        top_k: int = 3,
    ) -> list[ScoreRecommendation]:
        """Rank candidate reference scores by coarse chroma DTW similarity."""
        if not parsed.notes:
            return []

        paths = candidate_paths if candidate_paths is not None else discover_reference_scores(self.search_dirs)
        if not paths:
            return []

        perf_tuples = [(n.pitch, n.onset_s, n.duration_s) for n in parsed.notes]
        perf_feats, perf_open = _extract_coarse_features(perf_tuples)

        scored: list[ScoreRecommendation] = []
        for p in paths:
            entry = self._get_entry(p)
            if entry is None:
                continue
            score, ref_feats, ref_open = entry
            sim = _score_chroma_similarity(perf_feats, perf_open, ref_feats, ref_open)
            scored.append(
                ScoreRecommendation(
                    path=str(p),
                    name=p.name,
                    confidence_pct=round(sim * 100.0, 1),
                    note_count=len(score.notes),
                    measure_count=len(score.measure_bounds_s),
                )
            )

        scored.sort(key=lambda r: (-r.confidence_pct, r.name))
        return scored[: max(1, top_k)]


def recommend_references(
    parsed: ParsedMidi,
    search_dirs: list[Path],
    *,
    top_k: int = 3,
) -> list[ScoreRecommendation]:
    """One-shot helper to recommend top reference scores from ``search_dirs``."""
    return ReferenceLibrary(search_dirs).recommend(parsed, top_k=top_k)
