"""Tests for tools/serve_visualizer.py HTTP routing, security, and concurrency."""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import threading
import urllib.error
import urllib.request

import mido
import pytest

from midi_practice_analyzer.record import RecordedEvent, write_recorded_events


def _load_serve_mod():
    script_path = Path(__file__).resolve().parent.parent / "tools" / "serve_visualizer.py"
    spec = importlib.util.spec_from_file_location("serve_visualizer_test_mod", script_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_mid_b64(tmp_path: Path) -> str:
    p = tmp_path / "sample.mid"
    write_recorded_events(
        [
            RecordedEvent(0.0, mido.Message("note_on", note=60, velocity=80)),
            RecordedEvent(0.3, mido.Message("note_off", note=60, velocity=0)),
            RecordedEvent(0.5, mido.Message("note_on", note=64, velocity=82)),
            RecordedEvent(0.8, mido.Message("note_off", note=64, velocity=0)),
        ],
        p,
    )
    return base64.b64encode(p.read_bytes()).decode("ascii")


@pytest.fixture()
def server_url():
    mod = _load_serve_mod()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), mod.VisualizerHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        yield f"http://127.0.0.1:{port}", mod
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)


def _http_req(url: str, *, method: str = "GET", data: bytes | None = None, headers: dict[str, str] | None = None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def test_get_allowlist_and_query_strings(server_url, tmp_path: Path) -> None:
    base, _mod = server_url
    status, body = _http_req(f"{base}/")
    assert status == 200
    assert b"live" in body.lower()

    status, body = _http_req(f"{base}/api/health?x=1")
    assert status == 200
    assert json.loads(body.decode("utf-8")) == {"ok": True}

    for blocked in ("/serve_visualizer.py", "/play_piano.py"):
        status, _ = _http_req(f"{base}{blocked}")
        assert status == 404

    # Create a cached report and verify GET serves it for localhost,
    # while spoofed Host and foreign Origin headers are rejected with 403.
    b64 = _sample_mid_b64(tmp_path)
    payload = json.dumps({"take_b64": b64}).encode("utf-8")
    status, body = _http_req(
        f"{base}/api/analyze",
        method="POST",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    report_url = json.loads(body.decode("utf-8"))["report_url"]

    status, html = _http_req(f"{base}{report_url}")
    assert status == 200
    assert b"<svg" in html

    for path in ("/", "/api/health", report_url):
        status, _ = _http_req(f"{base}{path}", headers={"Origin": "https://evil.example"})
        assert status == 403

        req = urllib.request.Request(f"{base}{path}", method="GET")
        req.add_unredirected_header("Host", "evil.example:8765")
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(req, timeout=5)
        assert exc_info.value.code == 403


def test_post_security_and_validation(server_url, tmp_path: Path) -> None:
    base, _mod = server_url
    b64 = _sample_mid_b64(tmp_path)

    # Wrong Content-Type rejected (415)
    status, _ = _http_req(
        f"{base}/api/analyze",
        method="POST",
        data=b"not json",
        headers={"Content-Type": "text/plain"},
    )
    assert status == 415

    # Cross-origin Origin header rejected (403)
    payload = json.dumps({"take_b64": b64}).encode("utf-8")
    status, _ = _http_req(
        f"{base}/api/analyze",
        method="POST",
        data=payload,
        headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
    )
    assert status == 403

    # Traversal take_name=".." rejected (400)
    bad_name = json.dumps({"take_b64": b64, "take_name": ".."}).encode("utf-8")
    status, body = _http_req(
        f"{base}/api/analyze",
        method="POST",
        data=bad_name,
        headers={"Content-Type": "application/json"},
    )
    assert status == 400
    assert "error" in json.loads(body.decode("utf-8"))

    # subdivision=0 rejected (400), not silently coerced to 1.0
    bad_sub = json.dumps({"take_b64": b64, "subdivision": 0}).encode("utf-8")
    status, _ = _http_req(
        f"{base}/api/analyze",
        method="POST",
        data=bad_sub,
        headers={"Content-Type": "application/json"},
    )
    assert status == 400

    # Valid POST /api/analyze + cached report fetch with query string
    status, body = _http_req(
        f"{base}/api/analyze?v=1",
        method="POST",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    assert status == 200
    summary = json.loads(body.decode("utf-8"))
    report_url = summary["report_url"]
    status, html = _http_req(f"{base}{report_url}?cache=bust")
    assert status == 200
    assert b"<svg" in html


def test_concurrent_recommend_requests(server_url, tmp_path: Path) -> None:
    base, _mod = server_url
    b64 = _sample_mid_b64(tmp_path)
    payload = json.dumps({"take_b64": b64, "top_k": 2}).encode("utf-8")

    def _call(_i: int) -> int:
        status, _ = _http_req(
            f"{base}/api/recommend",
            method="POST",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        return status

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(_call, range(6)))
    assert statuses == [200] * 6
