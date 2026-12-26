"""SQLite longitudinal practice log for take-over-take progress tracking."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from .metrics import AnalysisReport

DEFAULT_DB_PATH = Path.home() / ".local" / "share" / "midi-practice-analyzer" / "practice.db"


def resolve_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve the SQLite database path from arg, env var, or default."""
    if db_path is not None:
        return Path(":memory:") if str(db_path) == ":memory:" else Path(db_path)
    env_val = os.environ.get("MIDI_PRACTICE_DB")
    if env_val:
        return Path(":memory:") if env_val == ":memory:" else Path(env_val)
    return DEFAULT_DB_PATH


@dataclass(frozen=True, slots=True)
class TakeRecord:
    id: int
    piece_id: str
    recorded_at: str
    midi_path: str | None
    reference_path: str | None
    duration_s: float
    note_count: int
    target_bpm: float | None
    median_bpm: float
    ioi_cv: float
    velocity_std: float
    lh_minus_rh: float | None
    balance_source: str
    sloppy_chords: int
    pedal_bleeds: int
    accuracy_pct: float | None
    matched_count: int | None
    wrong_count: int | None
    missed_count: int | None
    extra_count: int | None
    mean_abs_timing_ms: float | None
    note: str | None
    ioi_filtered_cv: float | None = None
    tempo_ratio: float | None = None
    mean_abs_global_drift_ms: float | None = None
    soft_pedal_coverage_pct: float | None = None
    is_excerpt: bool | None = None


@dataclass(frozen=True, slots=True)
class StoredBarStats:
    measure: int
    matched_count: int
    wrong_count: int
    missed_count: int
    extra_count: int
    bar_bpm: float | None
    bpm_delta_pct: float | None
    mean_abs_timing_ms: float | None
    velocity_std: float | None
    problem_score: float
    reasons: list[str]
    mean_global_drift_ms: float | None = None


@dataclass(frozen=True, slots=True)
class BarDiff:
    measure: int
    score_a: float | None
    score_b: float | None
    score_delta: float | None  # negative = improved
    bpm_a: float | None
    bpm_b: float | None
    errors_a: int | None
    errors_b: int | None
    status: str  # "improved", "regressed", "unchanged", "only_a", "only_b"
    reasons_a: list[str]
    reasons_b: list[str]


@dataclass(frozen=True, slots=True)
class TakeComparison:
    take_a: TakeRecord
    take_b: TakeRecord
    accuracy_delta_pct: float | None
    median_bpm_delta: float
    ioi_cv_delta: float
    velocity_std_delta: float
    lh_minus_rh_delta: float | None
    sloppy_chords_delta: int
    pedal_bleeds_delta: int
    bar_diffs: list[BarDiff]
    improved_bars: list[int]
    regressed_bars: list[int]
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


SCHEMA_VERSION = 2

_TAKES_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("ioi_filtered_cv", "REAL"),
    ("tempo_ratio", "REAL"),
    ("mean_abs_global_drift_ms", "REAL"),
    ("soft_pedal_coverage_pct", "REAL"),
    ("is_excerpt", "INTEGER"),
)
_TAKE_BARS_V2_COLUMNS: tuple[tuple[str, str], ...] = (
    ("mean_global_drift_ms", "REAL"),
)


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS takes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    piece_id TEXT NOT NULL,
    recorded_at TEXT NOT NULL,
    midi_path TEXT,
    reference_path TEXT,
    duration_s REAL NOT NULL,
    note_count INTEGER NOT NULL,
    target_bpm REAL,
    median_bpm REAL NOT NULL,
    ioi_cv REAL NOT NULL,
    velocity_std REAL NOT NULL,
    lh_minus_rh REAL,
    balance_source TEXT NOT NULL,
    sloppy_chords INTEGER NOT NULL,
    pedal_bleeds INTEGER NOT NULL,
    accuracy_pct REAL,
    matched_count INTEGER,
    wrong_count INTEGER,
    missed_count INTEGER,
    extra_count INTEGER,
    mean_abs_timing_ms REAL,
    note TEXT,
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_takes_piece_time ON takes(piece_id, recorded_at);

CREATE TABLE IF NOT EXISTS take_bars (
    take_id INTEGER NOT NULL REFERENCES takes(id) ON DELETE CASCADE,
    measure INTEGER NOT NULL,
    matched_count INTEGER NOT NULL,
    wrong_count INTEGER NOT NULL,
    missed_count INTEGER NOT NULL,
    extra_count INTEGER NOT NULL,
    bar_bpm REAL,
    bpm_delta_pct REAL,
    mean_abs_timing_ms REAL,
    velocity_std REAL,
    problem_score REAL NOT NULL,
    reasons_json TEXT NOT NULL,
    PRIMARY KEY (take_id, measure)
);
"""


def _row_opt_float(row: sqlite3.Row, col: str) -> float | None:
    if col not in row.keys() or row[col] is None:
        return None
    return float(row[col])


def _row_to_take(row: sqlite3.Row) -> TakeRecord:
    keys = set(row.keys())
    is_ex_raw = row["is_excerpt"] if "is_excerpt" in keys else None
    return TakeRecord(
        id=int(row["id"]),
        piece_id=str(row["piece_id"]),
        recorded_at=str(row["recorded_at"]),
        midi_path=row["midi_path"],
        reference_path=row["reference_path"],
        duration_s=float(row["duration_s"]),
        note_count=int(row["note_count"]),
        target_bpm=float(row["target_bpm"]) if row["target_bpm"] is not None else None,
        median_bpm=float(row["median_bpm"]),
        ioi_cv=float(row["ioi_cv"]),
        velocity_std=float(row["velocity_std"]),
        lh_minus_rh=float(row["lh_minus_rh"]) if row["lh_minus_rh"] is not None else None,
        balance_source=str(row["balance_source"]),
        sloppy_chords=int(row["sloppy_chords"]),
        pedal_bleeds=int(row["pedal_bleeds"]),
        accuracy_pct=float(row["accuracy_pct"]) if row["accuracy_pct"] is not None else None,
        matched_count=int(row["matched_count"]) if row["matched_count"] is not None else None,
        wrong_count=int(row["wrong_count"]) if row["wrong_count"] is not None else None,
        missed_count=int(row["missed_count"]) if row["missed_count"] is not None else None,
        extra_count=int(row["extra_count"]) if row["extra_count"] is not None else None,
        mean_abs_timing_ms=float(row["mean_abs_timing_ms"]) if row["mean_abs_timing_ms"] is not None else None,
        note=row["note"],
        ioi_filtered_cv=_row_opt_float(row, "ioi_filtered_cv"),
        tempo_ratio=_row_opt_float(row, "tempo_ratio"),
        mean_abs_global_drift_ms=_row_opt_float(row, "mean_abs_global_drift_ms"),
        soft_pedal_coverage_pct=_row_opt_float(row, "soft_pedal_coverage_pct"),
        is_excerpt=bool(is_ex_raw) if is_ex_raw is not None else None,
    )


class PracticeStore:
    """SQLite-backed store of analyzed practice takes and per-bar stats."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        self.db_path = resolve_db_path(db_path)
        self._is_memory = str(self.db_path) == ":memory:"
        self._mem_conn: sqlite3.Connection | None = None
        if self._is_memory:
            self._mem_conn = self._open_connection()
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _connect(self) -> sqlite3.Connection:
        if self._is_memory:
            assert self._mem_conn is not None
            return self._mem_conn
        return self._open_connection()

    @contextmanager
    def _session(self) -> Iterator[sqlite3.Connection]:
        conn = self._connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            if not self._is_memory:
                conn.close()

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    def __enter__(self) -> PracticeStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._session() as conn:
            conn.executescript(_SCHEMA_SQL)
            ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if ver < SCHEMA_VERSION:
                takes_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(takes)").fetchall()
                }
                for col_name, col_type in _TAKES_V2_COLUMNS:
                    if col_name not in takes_cols:
                        conn.execute(f"ALTER TABLE takes ADD COLUMN {col_name} {col_type}")
                bar_cols = {
                    str(r["name"]) for r in conn.execute("PRAGMA table_info(take_bars)").fetchall()
                }
                for col_name, col_type in _TAKE_BARS_V2_COLUMNS:
                    if col_name not in bar_cols:
                        conn.execute(f"ALTER TABLE take_bars ADD COLUMN {col_name} {col_type}")
                conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def log_take(
        self,
        piece_id: str,
        report: AnalysisReport,
        *,
        recorded_at: str | None = None,
        note: str | None = None,
    ) -> TakeRecord:
        """Persist an analyzed take and its per-bar metrics."""
        ts = recorded_at or datetime.now(UTC).replace(microsecond=0).isoformat()
        sa = report.score_alignment

        # Store a compact summary JSON (omitting aligned_notes list to keep DB light).
        summary_dict = report.to_dict()
        if summary_dict.get("score_alignment") is not None:
            summary_dict["score_alignment"].pop("aligned_notes", None)

        with self._session() as conn:
            cur = conn.execute(
                """
                INSERT INTO takes (
                    piece_id, recorded_at, midi_path, reference_path,
                    duration_s, note_count, target_bpm, median_bpm,
                    ioi_cv, velocity_std, lh_minus_rh, balance_source,
                    sloppy_chords, pedal_bleeds,
                    accuracy_pct, matched_count, wrong_count, missed_count, extra_count,
                    mean_abs_timing_ms, note, report_json,
                    ioi_filtered_cv, tempo_ratio, mean_abs_global_drift_ms,
                    soft_pedal_coverage_pct, is_excerpt
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    piece_id,
                    ts,
                    report.path,
                    sa.reference_path if sa is not None else None,
                    report.duration_s,
                    report.note_count,
                    report.config.target_bpm,
                    report.tempo.median_bpm,
                    report.evenness.ioi_cv,
                    report.evenness.velocity_std,
                    report.balance.lh_minus_rh,
                    report.balance.source,
                    report.chords.sloppy_count,
                    len(report.pedal.bleed_events),
                    sa.accuracy_pct if sa is not None else None,
                    sa.matched_count if sa is not None else None,
                    sa.wrong_count if sa is not None else None,
                    sa.missed_count if sa is not None else None,
                    sa.extra_count if sa is not None else None,
                    sa.mean_abs_timing_ms if sa is not None else None,
                    note,
                    json.dumps(summary_dict),
                    report.evenness.ioi_filtered_cv,
                    sa.tempo_ratio if sa is not None else None,
                    sa.mean_abs_global_drift_ms if sa is not None else None,
                    report.pedal.soft_pedal_coverage_pct,
                    int(sa.is_excerpt) if sa is not None else None,
                ),
            )
            assert cur.lastrowid is not None
            take_id = int(cur.lastrowid)

            if sa is not None and sa.bar_stats:
                conn.executemany(
                    """
                    INSERT INTO take_bars (
                        take_id, measure, matched_count, wrong_count, missed_count, extra_count,
                        bar_bpm, bpm_delta_pct, mean_abs_timing_ms, velocity_std,
                        problem_score, reasons_json, mean_global_drift_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            take_id,
                            b.measure,
                            b.matched_count,
                            b.wrong_count,
                            b.missed_count,
                            b.extra_count,
                            b.bar_bpm,
                            b.bpm_delta_pct,
                            b.mean_abs_timing_ms,
                            b.velocity_std,
                            b.problem_score,
                            json.dumps(b.reasons),
                            b.mean_global_drift_ms,
                        )
                        for b in sa.bar_stats
                    ],
                )

            row = conn.execute("SELECT * FROM takes WHERE id = ?", (take_id,)).fetchone()
            assert row is not None
            return _row_to_take(row)

    def get_take(self, take_id: int) -> TakeRecord | None:
        with self._session() as conn:
            row = conn.execute("SELECT * FROM takes WHERE id = ?", (take_id,)).fetchone()
            return _row_to_take(row) if row is not None else None

    def list_takes(
        self,
        *,
        piece_id: str | None = None,
        limit: int = 20,
    ) -> list[TakeRecord]:
        if limit <= 0:
            return []
        with self._session() as conn:
            if piece_id is not None:
                rows = conn.execute(
                    "SELECT * FROM takes WHERE piece_id = ? ORDER BY recorded_at DESC, id DESC LIMIT ?",
                    (piece_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM takes ORDER BY recorded_at DESC, id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [_row_to_take(r) for r in rows]

    def get_bar_stats(self, take_id: int) -> list[StoredBarStats]:
        with self._session() as conn:
            rows = conn.execute(
                "SELECT * FROM take_bars WHERE take_id = ? ORDER BY measure ASC",
                (take_id,),
            ).fetchall()
            return [
                StoredBarStats(
                    measure=int(r["measure"]),
                    matched_count=int(r["matched_count"]),
                    wrong_count=int(r["wrong_count"]),
                    missed_count=int(r["missed_count"]),
                    extra_count=int(r["extra_count"]),
                    bar_bpm=float(r["bar_bpm"]) if r["bar_bpm"] is not None else None,
                    bpm_delta_pct=float(r["bpm_delta_pct"]) if r["bpm_delta_pct"] is not None else None,
                    mean_abs_timing_ms=float(r["mean_abs_timing_ms"]) if r["mean_abs_timing_ms"] is not None else None,
                    velocity_std=float(r["velocity_std"]) if r["velocity_std"] is not None else None,
                    problem_score=float(r["problem_score"]),
                    reasons=list(json.loads(r["reasons_json"])),
                    mean_global_drift_ms=_row_opt_float(r, "mean_global_drift_ms"),
                )
                for r in rows
            ]

    def delete_take(self, take_id: int) -> bool:
        """Delete a take and its associated per-bar rows; returns True if deleted."""
        with self._session() as conn:
            cur = conn.execute("DELETE FROM takes WHERE id = ?", (take_id,))
            return cur.rowcount > 0

    def update_note(self, take_id: int, note: str | None) -> bool:
        """Update the free-form note attached to a logged take."""
        with self._session() as conn:
            cur = conn.execute("UPDATE takes SET note = ? WHERE id = ?", (note, take_id))
            return cur.rowcount > 0

    def list_pieces(self) -> list[str]:
        """Return sorted distinct piece identifiers stored in the database."""
        with self._session() as conn:
            rows = conn.execute("SELECT DISTINCT piece_id FROM takes ORDER BY piece_id ASC").fetchall()
            return [str(r["piece_id"]) for r in rows]

    def compare_takes(self, take_a_id: int, take_b_id: int) -> TakeComparison:
        """Compare take B against baseline take A (positive accuracy delta = improved)."""
        take_a = self.get_take(take_a_id)
        take_b = self.get_take(take_b_id)
        if take_a is None:
            raise KeyError(f"Take #{take_a_id} not found in {self.db_path}")
        if take_b is None:
            raise KeyError(f"Take #{take_b_id} not found in {self.db_path}")

        bars_a = {b.measure: b for b in self.get_bar_stats(take_a_id)}
        bars_b = {b.measure: b for b in self.get_bar_stats(take_b_id)}
        all_measures = sorted(set(bars_a.keys()) | set(bars_b.keys()))

        bar_diffs: list[BarDiff] = []
        improved_bars: list[int] = []
        regressed_bars: list[int] = []

        for m in all_measures:
            ba = bars_a.get(m)
            bb = bars_b.get(m)
            if ba is not None and bb is not None:
                delta = round(bb.problem_score - ba.problem_score, 3)
                if delta <= -0.5:
                    status = "improved"
                    improved_bars.append(m)
                elif delta >= 0.5:
                    status = "regressed"
                    regressed_bars.append(m)
                else:
                    status = "unchanged"
                bar_diffs.append(
                    BarDiff(
                        measure=m,
                        score_a=ba.problem_score,
                        score_b=bb.problem_score,
                        score_delta=delta,
                        bpm_a=ba.bar_bpm,
                        bpm_b=bb.bar_bpm,
                        errors_a=ba.wrong_count + ba.missed_count + ba.extra_count,
                        errors_b=bb.wrong_count + bb.missed_count + bb.extra_count,
                        status=status,
                        reasons_a=ba.reasons,
                        reasons_b=bb.reasons,
                    )
                )
            elif ba is not None:
                bar_diffs.append(
                    BarDiff(
                        measure=m,
                        score_a=ba.problem_score,
                        score_b=None,
                        score_delta=None,
                        bpm_a=ba.bar_bpm,
                        bpm_b=None,
                        errors_a=ba.wrong_count + ba.missed_count + ba.extra_count,
                        errors_b=None,
                        status="only_a",
                        reasons_a=ba.reasons,
                        reasons_b=[],
                    )
                )
            else:
                assert bb is not None
                bar_diffs.append(
                    BarDiff(
                        measure=m,
                        score_a=None,
                        score_b=bb.problem_score,
                        score_delta=None,
                        bpm_a=None,
                        bpm_b=bb.bar_bpm,
                        errors_a=None,
                        errors_b=bb.wrong_count + bb.missed_count + bb.extra_count,
                        status="only_b",
                        reasons_a=[],
                        reasons_b=bb.reasons,
                    )
                )

        acc_delta = (
            take_b.accuracy_pct - take_a.accuracy_pct
            if take_a.accuracy_pct is not None and take_b.accuracy_pct is not None
            else None
        )
        bal_delta = (
            take_b.lh_minus_rh - take_a.lh_minus_rh
            if take_a.lh_minus_rh is not None and take_b.lh_minus_rh is not None
            else None
        )

        warnings: list[str] = []
        if take_a.piece_id != take_b.piece_id:
            warnings.append(
                f"Comparing different piece IDs: '{take_a.piece_id}' vs '{take_b.piece_id}'"
            )
        if take_a.reference_path != take_b.reference_path:
            warnings.append(
                f"Reference scores differ: '{take_a.reference_path or 'none'}' vs "
                f"'{take_b.reference_path or 'none'}'"
            )

        return TakeComparison(
            take_a=take_a,
            take_b=take_b,
            accuracy_delta_pct=acc_delta,
            median_bpm_delta=take_b.median_bpm - take_a.median_bpm,
            ioi_cv_delta=take_b.ioi_cv - take_a.ioi_cv,
            velocity_std_delta=take_b.velocity_std - take_a.velocity_std,
            lh_minus_rh_delta=bal_delta,
            sloppy_chords_delta=take_b.sloppy_chords - take_a.sloppy_chords,
            pedal_bleeds_delta=take_b.pedal_bleeds - take_a.pedal_bleeds,
            bar_diffs=bar_diffs,
            improved_bars=improved_bars,
            regressed_bars=regressed_bars,
            warnings=warnings,
        )
