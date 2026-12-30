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
import binascii
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import traceback
from typing import Any
from urllib.parse import urlsplit
import uuid

from midi_practice_analyzer.align import load_reference_score, parse_bar_range, slice_reference_score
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
_LIBRARY_LOCK = threading.Lock()
_LIBRARY = ReferenceLibrary(DEFAULT_SCORE_DIRS)
_ALLOWED_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _sanitize_filename(raw: Any, default: str) -> str:
    """Return a safe single-segment filename or raise ValueError on traversal."""
    if raw is None or str(raw).strip() == "":
        return default
    name = Path(str(raw)).name
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"Invalid filename: {raw!r}")
    if name.startswith(".") and Path(name).stem == name:
        raise ValueError(f"Invalid filename: {raw!r}")
    return name


def analyze_payload(payload: dict[str, Any], *, db_path: str | Path | None = None) -> tuple[dict[str, Any], str]:
    """Run midi_practice_analyzer on a JSON payload containing base64 MIDI bytes.

    Returns ``(summary_dict, report_html)``.
    """
    take_b64 = payload.get("take_b64")
    if not take_b64 or not isinstance(take_b64, str):
        raise ValueError("Missing 'take_b64' MIDI payload.")

    take_name = _sanitize_filename(payload.get("take_name"), "recording.mid")
    take_bytes = base64.b64decode(take_b64)

    ref_b64 = payload.get("ref_b64")
    ref_path_arg = str(payload.get("ref_path") or "").strip()
    ref_name = _sanitize_filename(payload.get("ref_name"), "reference.mid") if ref_b64 else None
    ref_bytes = base64.b64decode(ref_b64) if ref_b64 else None

    resolved_server_ref: Path | None = None
    if not ref_bytes and ref_path_arg:
        with _LIBRARY_LOCK:
            allowed = {p.resolve() for p in discover_reference_scores(_LIBRARY.search_dirs)}
        cand = Path(ref_path_arg).resolve()
        if cand not in allowed:
            raise ValueError(f"Reference score not in allowed score directories: {cand.name}")
        resolved_server_ref = cand
        ref_name = cand.name

    sub_raw = payload.get("subdivision")
    subdivision = 1.0 if sub_raw in (None, "") else float(sub_raw)
    if subdivision <= 0:
        raise ValueError("subdivision must be > 0")

    target_bpm_raw = payload.get("target_bpm")
    target_bpm = float(target_bpm_raw) if target_bpm_raw not in (None, "") else None
    split_pitch_raw = payload.get("split_pitch")
    split_pitch = 60 if split_pitch_raw in (None, "") else int(split_pitch_raw)

    bars_raw = str(payload.get("bars") or "").strip()
    full_score = bool(payload.get("full_score", False))
    log_piece = str(payload.get("log_piece") or "").strip()
    note = str(payload.get("note") or "").strip() or None

    with tempfile.TemporaryDirectory(prefix="midi_viz_") as td:
        tmp_dir = Path(td)
        take_path = tmp_dir / take_name
        take_path.write_bytes(take_bytes)

        transcribed_backend: str | None = None
        suffix_l = take_path.suffix.lower()
        if suffix_l in _AUDIO_EXTS:
            if suffix_l != ".wav" and importlib.util.find_spec("basic_pitch") is None:
                raise ValueError(
                    f"Non-WAV audio format '{suffix_l}' requires basic-pitch "
                    "(`pip install -e '.[audio]'`)."
                )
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
            start_m, end_m = parse_bar_range(bars_raw)
            score = slice_reference_score(score, start_m, end_m)

        cfg = AnalysisConfig(target_bpm=target_bpm, subdivision=subdivision, split_pitch=split_pitch)
        parsed = parse_midi(take_path)
        excerpt_mode: bool | str = False if (full_score or bars_raw) else "auto"
        report = analyze_midi(parsed, config=cfg, score=score, excerpt=excerpt_mode)
        html = render_html_report(parsed, report, score=score)

        logged_id: int | None = None
        if log_piece:
            # Persist logical take_name instead of the ephemeral /tmp/midi_viz_* path.
            report_to_log = replace(report, path=take_name)
            with PracticeStore(db_path) as store:
                rec = store.log_take(log_piece, report_to_log, note=note)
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

    take_name = _sanitize_filename(payload.get("take_name"), "recording.mid")
    take_bytes = base64.b64decode(take_b64)
    top_k_raw = payload.get("top_k")
    top_k = 3 if top_k_raw in (None, "") else int(top_k_raw)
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
        if lib is _LIBRARY:
            with _LIBRARY_LOCK:
                recs = lib.recommend(parsed, top_k=top_k)
        else:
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


def _hostname_from_header(value: str) -> str | None:
    if not value:
        return None
    parsed = urlsplit(value if "://" in value else f"http://{value}")
    return parsed.hostname.lower() if parsed.hostname else None


class VisualizerHandler(BaseHTTPRequestHandler):
    """Serves allowlisted live_visualizer.html plus /api/* and cached /reports/<id>.html."""

    def _send_json(self, status: int, body: dict[str, Any]) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, status: int, html_bytes: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.end_headers()
        self.wfile.write(html_bytes)

    def _is_same_local_origin(self) -> bool:
        allowed_hosts = set(_ALLOWED_LOCAL_HOSTS)
        bound = getattr(self.server, "server_address", None)
        if isinstance(bound, tuple) and bound:
            allowed_hosts.add(str(bound[0]).lower())
        host = self.headers.get("Host", "")
        if host:
            host_name = _hostname_from_header(host)
            if host_name not in allowed_hosts:
                return False
        origin = self.headers.get("Origin", "")
        if origin:
            origin_host = _hostname_from_header(origin)
            if origin_host not in allowed_hosts:
                return False
        return True

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_same_local_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin or untrusted Host request blocked"})
            return
        route = urlsplit(self.path).path
        if route in ("/", "/live_visualizer.html"):
            viz_path = TOOLS_DIR / "live_visualizer.html"
            if not viz_path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "live_visualizer.html not found")
                return
            self._send_html(HTTPStatus.OK, viz_path.read_bytes())
            return
        if route == "/api/health":
            self._send_json(HTTPStatus.OK, {"ok": True})
            return
        if route.startswith("/reports/") and route.endswith(".html"):
            rid = route.removeprefix("/reports/").removesuffix(".html")
            with _REPORTS_LOCK:
                html = _REPORTS.get(rid)
            if html is None:
                self.send_error(HTTPStatus.NOT_FOUND, "Report not found or expired")
                return
            self._send_html(HTTPStatus.OK, html.encode("utf-8"))
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        route = urlsplit(self.path).path
        if route not in ("/api/analyze", "/api/recommend"):
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return
        if not self._is_same_local_origin():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Cross-origin or untrusted Host request blocked"})
            return
        ctype = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            self._send_json(
                HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                {"error": "Content-Type must be application/json"},
            )
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 25 * 1024 * 1024:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid payload size"})
                return
            raw = self.rfile.read(length)
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON payload must be an object")
            if route == "/api/recommend":
                result = recommend_payload(payload)
                self._send_json(HTTPStatus.OK, result)
                return
            summary, html = analyze_payload(payload)
            rid = _store_report(html)
            summary["report_url"] = f"/reports/{rid}.html"
            self._send_json(HTTPStatus.OK, summary)
        except (ValueError, json.JSONDecodeError, binascii.Error, KeyError, FileNotFoundError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception as exc:
            traceback.print_exc()
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Internal error: {exc}"})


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
        with _LIBRARY_LOCK:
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
