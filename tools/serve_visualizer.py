#!/usr/bin/env python3
"""Local HTTP server for tools/live_visualizer.html with built-in /api/analyze endpoint.

Run from the repo root with the project's virtual environment:
    .venv/bin/python tools/serve_visualizer.py

Serves static files from tools/ on http://127.0.0.1:8765 and exposes:
    POST /api/analyze        Analyze a recorded/uploaded .mid (+ optional reference .mid)
    GET  /reports/<id>.html  Serve generated HTML/SVG practice reports from memory
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
from typing import Any
import uuid

from midi_practice_analyzer.align import load_reference_score, slice_reference_score
from midi_practice_analyzer.audio import transcribe_wav_to_midi
from midi_practice_analyzer.metrics import AnalysisConfig, analyze_midi, summarize_bar_tempo
from midi_practice_analyzer.parser import parse_midi
from midi_practice_analyzer.recommend import ReferenceLibrary, discover_reference_scores
from midi_practice_analyzer.report import render_html_report
from midi_practice_analyzer.store import PracticeStore

TOOLS_DIR = Path(__file__).resolve().parent
REPO_DIR = TOOLS_DIR.parent
DEFAULT_SCORE_DIRS = [REPO_DIR / "scores", Path.home() / "Downloads", Path.home() / "Music"]
_REPORTS_LOCK = threading.Lock()
_REPORTS: dict[str, str] = {}
_MAX_CACHED_REPORTS = 20
_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}
_LIBRARY = ReferenceLibrary(DEFAULT_SCORE_DIRS)


def analyze_payload(payload: dict[str, Any], *, db_path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Run midi_practice_analyzer on a JSON payload containing base64 MIDI bytes.

    Returns ``(summary_dict, report_html)``.
    """
    take_b64 = payload.get("take_b64")
    if not take_b64 or not isinstance(take_b64, str):
        raise ValueError("Missing 'take_b64' MIDI payload.")

    take_name = Path(str(payload.get("take_name") or "recording.mid")).name
    take_bytes = base64.b64decode(take_b64)

    ref_b64 = payload.get("ref_b64")
    ref_path_arg = str(payload.get("ref_path") or "").strip()
    ref_name = Path(str(payload.get("ref_name") or "reference.mid")).name if ref_b64 else None
    ref_bytes = base64.b64decode(ref_b64) if ref_b64 else None

    resolved_server_ref: Path | None = None
    if not ref_bytes and ref_path_arg:
        allowed = {p.resolve() for p in discover_reference_scores(_LIBRARY.search_dirs)}
        cand = Path(ref_path_arg).resolve()
        if cand not in allowed:
            raise ValueError(f"Reference score not in allowed score directories: {cand.name}")
        resolved_server_ref = cand
        ref_name = cand.name

    subdivision = float(payload.get("subdivision") or 1.0)
    if subdivision <= 0:
        raise ValueError("subdivision must be > 0")

    target_bpm_raw = payload.get("target_bpm")
    target_bpm = float(target_bpm_raw) if target_bpm_raw not in (None, "") else None

    bars_raw = str(payload.get("bars") or "").strip()
    full_score = bool(payload.get("full_score", False))
    log_piece = str(payload.get("log_piece") or "").strip()
    note = str(payload.get("note") or "").strip() or None

    with tempfile.TemporaryDirectory(prefix="midi_viz_") as td:
        tmp_dir = Path(td)
        take_path = tmp_dir / take_name
        take_path.write_bytes(take_bytes)

        transcribed_backend: str | None = None
        if take_path.suffix.lower() in _AUDIO_EXTS:
            midi_out = tmp_dir / f"{take_path.stem}.mid"
            audio_backend = str(payload.get("audio_backend") or "auto")
            take_path, _tnotes, transcribed_backend = transcribe_wav_to_midi(
                take_path, midi_out, backend=audio_backend
            )

        score = None
        if ref_bytes is not None and ref_name is not None:
            ref_path = tmp_dir / ref_name
            ref_path.write_bytes(ref_bytes)
            score = load_reference_score(ref_path)
        elif resolved_server_ref is not None:
            score = load_reference_score(resolved_server_ref)

        if score is not None and bars_raw:
            parts = bars_raw.split("-")
            start_m = int(parts[0])
            end_m = int(parts[1]) if len(parts) == 2 else start_m
            score = slice_reference_score(score, start_m, end_m)

        cfg = AnalysisConfig(target_bpm=target_bpm, subdivision=subdivision)
        parsed = parse_midi(take_path)
        excerpt_mode: bool | str = False if (full_score or bars_raw) else "auto"
        report = analyze_midi(parsed, config=cfg, score=score, excerpt=excerpt_mode)
        html = render_html_report(parsed, report, score=score)

        logged_id: int | None = None
        if log_piece:
            store = PracticeStore(db_path)
            rec = store.log_take(log_piece, report, note=note)
            logged_id = rec.id

    sa = report.score_alignment
    bar_tempo = summarize_bar_tempo(report)
    summary: dict[str, Any] = {
        "take_name": take_name,
        "ref_name": ref_name,
        "duration_s": round(report.duration_s, 2),
        "note_count": report.note_count,
        "median_bpm": round(bar_tempo.median_bpm if bar_tempo is not None else report.tempo.median_bpm, 1),
        "ioi_median_bpm": round(report.tempo.median_bpm, 1),
        "ioi_filtered_cv_pct": round(report.evenness.ioi_filtered_cv * 100.0, 1),
        "ioi_raw_cv_pct": round(report.evenness.ioi_cv * 100.0, 1),
        "ioi_pause_count": report.evenness.ioi_pause_count,
        "velocity_std": round(report.evenness.velocity_std, 1),
        "lh_mean_velocity": round(report.balance.lh_mean_velocity, 1) if report.balance.lh_mean_velocity is not None else None,
        "rh_mean_velocity": round(report.balance.rh_mean_velocity, 1) if report.balance.rh_mean_velocity is not None else None,
        "balance_source": report.balance.source,
        "sloppy_chords": report.chords.sloppy_count,
        "pedal_bleeds": len(report.pedal.bleed_events),
        "logged_take_id": logged_id,
        "transcribed_backend": transcribed_backend,
        "score_alignment": (
            {
                "accuracy_pct": round(sa.accuracy_pct, 1),
                "matched_count": sa.matched_count,
                "wrong_count": sa.wrong_count,
                "missed_count": sa.missed_count,
                "extra_count": sa.extra_count,
                "mean_abs_timing_ms": round(sa.mean_abs_timing_ms, 1),
                "is_excerpt": sa.is_excerpt,
                "measure_range": list(sa.aligned_measure_range),
                "total_score_measures": sa.total_score_measures,
                "top_problem_bars": [
                    {
                        "measure": b.measure,
                        "score": b.problem_score,
                        "bar_bpm": round(b.bar_bpm, 1) if b.bar_bpm is not None else None,
                        "reasons": b.reasons,
                    }
                    for b in sa.problem_bars[:5]
                ],
            }
            if sa is not None
            else None
        ),
    }
    return summary, html


def recommend_payload(
    payload: dict[str, Any],
    *,
    library: ReferenceLibrary | None = None,
) -> dict[str, Any]:
    """Recommend best-matching reference scores for a base64 MIDI/audio take."""
    take_b64 = payload.get("take_b64")
    if not take_b64 or not isinstance(take_b64, str):
        raise ValueError("Missing 'take_b64' payload.")

    take_name = Path(str(payload.get("take_name") or "recording.mid")).name
    take_bytes = base64.b64decode(take_b64)
    top_k = int(payload.get("top_k") or 3)
    lib = library or _LIBRARY

    with tempfile.TemporaryDirectory(prefix="midi_rec_") as td:
        tmp_dir = Path(td)
        take_path = tmp_dir / take_name
        take_path.write_bytes(take_bytes)
        if take_path.suffix.lower() in _AUDIO_EXTS:
            midi_out = tmp_dir / f"{take_path.stem}.mid"
            audio_backend = str(payload.get("audio_backend") or "auto")
            take_path, _, _ = transcribe_wav_to_midi(take_path, midi_out, backend=audio_backend)
        parsed = parse_midi(take_path)
        recs = lib.recommend(parsed, top_k=top_k)

    return {"recommendations": [asdict(r) for r in recs]}


def _store_report(html: str) -> str:
    report_id = uuid.uuid4().hex[:12]
    with _REPORTS_LOCK:
        _REPORTS[report_id] = html
        while len(_REPORTS) > _MAX_CACHED_REPORTS:
            oldest = next(iter(_REPORTS))
            del _REPORTS[oldest]
    return report_id


class VisualizerHandler(SimpleHTTPRequestHandler):
    """Serves tools/ files plus /api/analyze and cached /reports/<id>.html."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, directory=str(TOOLS_DIR), **kwargs)

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/":
            self.path = "/live_visualizer.html"
            super().do_GET()
            return
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if self.path.startswith("/reports/") and self.path.endswith(".html"):
            rid = self.path.removeprefix("/reports/").removesuffix(".html")
            with _REPORTS_LOCK:
                html = _REPORTS.get(rid)
            if html is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Report not found or expired")
                return
            raw = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        if self.path not in ("/api/analyze", "/api/recommend"):
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 25 * 1024 * 1024:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid payload size"})
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if self.path == "/api/recommend":
                result = recommend_payload(payload)
                self._send_json(HTTPStatus.OK, result)
                return
            summary, html = analyze_payload(payload)
            rid = _store_report(html)
            summary["report_url"] = f"/reports/{rid}.html"
            self._send_json(HTTPStatus.OK, summary)
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve live MIDI visualizer with /api/analyze.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Port (default: 8765).")
    parser.add_argument(
        "--scores-dir",
        action="append",
        default=None,
        help="Additional directory to scan for reference score recommendations.",
    )
    args = parser.parse_args(argv)

    if args.scores_dir:
        for d in args.scores_dir:
            p = Path(d).expanduser()
            if p not in _LIBRARY.search_dirs:
                _LIBRARY.search_dirs.insert(0, p)

    server = ThreadingHTTPServer((args.host, args.port), VisualizerHandler)
    print(f"Serving MIDI Visualizer + Analyzer on http://{args.host}:{args.port}/live_visualizer.html", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
