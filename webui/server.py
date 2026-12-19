"""Web UI lokal beng-voice (stdlib saja).

Jalankan:  python webui\\server.py            -> http://127.0.0.1:8765
           python webui\\server.py --host 0.0.0.0   (bisa dibuka dari HP via Tailscale)
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import signal
import sys
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner  # noqa: E402

STATIC = runner.WEBUI / "static"
MANAGER = runner.JobManager()
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("application/javascript", ".js")


def safe_child(root: Path, rel: str) -> Path | None:
    try:
        p = (root / rel).resolve()
        p.relative_to(root.resolve())
        return p if p.is_file() else None
    except (ValueError, OSError):
        return None


class Handler(BaseHTTPRequestHandler):
    server_version = "BengVoiceUI/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # tenang, kecuali error
        if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
            sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------------------------------------------------------------- helpers
    def _send(self, status: int, body: bytes, ctype: str, extra: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, status: int = 200) -> None:
        self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _err(self, msg: str, status: int = 400) -> None:
        self._json({"error": msg}, status)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 4_000_000:
            raise ValueError("Body terlalu besar")
        raw = self.rfile.read(n) if n else b"{}"
        return json.loads(raw.decode("utf-8") or "{}")

    def _file(self, path: Path) -> None:
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        rng = self.headers.get("Range")
        if rng and rng.startswith("bytes=") and "," not in rng:
            try:
                start_s, sep, end_s = rng[6:].strip().partition("-")
                if sep:
                    if not start_s and end_s:
                        suffix = int(end_s)
                        start = max(0, size - suffix)
                        end = size - 1
                    else:
                        start = int(start_s or 0)
                        end = min(int(end_s) if end_s else size - 1, size - 1)
                    if start < 0 or start >= size or end < start:
                        self._send(416, b"", ctype, {"Content-Range": f"bytes */{size}"})
                        return
                    with open(path, "rb") as f:
                        f.seek(start)
                        data = f.read(end - start + 1)
                    self._send(206, data, ctype, {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
                    return
            except ValueError:
                pass
        self._send(200, path.read_bytes(), ctype, {"Accept-Ranges": "bytes"})

    # ---------------------------------------------------------------- GET
    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        path = unquote(urlparse(self.path).path)
        try:
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                p = safe_child(STATIC, path[len("/static/"):])
                return self._file(p) if p else self._err("not found", 404)
            if path.startswith("/out/"):
                p = safe_child(runner.OUT_DIR, path[len("/out/"):])
                return self._file(p) if p else self._err("not found", 404)
            if path == "/api/init":
                return self._json(runner.init_payload())
            if path == "/api/lexicon":
                return self._json(runner.get_lexicons())
            if path == "/api/job":
                job = MANAGER.current
                return self._json(job.to_dict() if job else {"status": "idle"})
            if path == "/api/jobs":
                return self._json(MANAGER.history())
            if path == "/api/colab/status":
                return self._json(runner.colab_status())
            return self._err("not found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._err(str(exc), 500)

    # ---------------------------------------------------------------- POST
    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            body = self._body()
            if path == "/api/preview":
                return self._json(runner.preview(body))
            if path == "/api/render":
                job = MANAGER.start(body.get("params") or {}, bool(body.get("dry_run")))
                return self._json({"ok": True, "id": job.id})
            if path == "/api/job/oauth-continue":
                job = MANAGER.current
                if not job:
                    return self._err("tidak ada job")
                job.oauth_event.set()
                job.log("Tombol 'Sudah izin, lanjutkan' ditekan.")
                return self._json({"ok": True})
            if path == "/api/job/cancel":
                job = MANAGER.current
                if not job:
                    return self._err("tidak ada job")
                job.cancel_event.set()
                job.log("Permintaan batal diterima; Colab akan tetap dimatikan.")
                return self._json({"ok": True})
            if path == "/api/lexicon":
                return self._json(runner.save_lexicon(body.get("kind", ""), body.get("entries")))
            if path == "/api/presets/save":
                return self._json(runner.save_preset(body.get("name", ""), body.get("label", ""), body.get("params") or {}))
            if path == "/api/colab/stop":
                job = MANAGER.current
                if job and job.status in ("running", "need_oauth"):
                    job.cancel_event.set()
                return self._json(runner.colab_stop_all_verified())
            return self._err("not found", 404)
        except (ValueError, RuntimeError) as exc:
            return self._err(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._err(str(exc), 500)


def main() -> None:
    ap = argparse.ArgumentParser(description="beng-voice Web UI lokal")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 agar bisa diakses via Tailscale/LAN")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True

    def _stop_signal(_sig, _frame) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop_signal)
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signal.signal(sigbreak, _stop_signal)

    url = f"http://127.0.0.1:{args.port}/"
    print(f"beng-voice Web UI aktif: {url}" + (f"  (bind {args.host})" if args.host != "127.0.0.1" else ""))
    print("Tutup jendela ini / Ctrl+C untuk berhenti. Colab dimatikan otomatis di akhir tiap job.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        job = MANAGER.current
        if job and job.status in ("running", "need_oauth"):
            print("Job masih berjalan -> mematikan Colab demi keamanan CCU...")
            job.cancel_event.set()
            print(runner.colab_stop_all_verified())
        srv.server_close()


if __name__ == "__main__":
    main()
