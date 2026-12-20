"""Web UI lokal beng-voice (stdlib saja).

Jalankan:  python webui\\server.py            -> http://127.0.0.1:8765
           python webui\\server.py --host 0.0.0.0   (bisa dibuka dari HP via Tailscale)
"""

from __future__ import annotations

import argparse
import hmac
import json
import mimetypes
import os
import secrets
import signal
import sys
import threading
import traceback
import webbrowser
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import runner  # noqa: E402

STATIC = runner.WEBUI / "static"
WARM_SESSION = runner.WarmSessionManager()
MANAGER = runner.JobManager(warm_session=WARM_SESSION)
mimetypes.add_type("audio/mpeg", ".mp3")
mimetypes.add_type("audio/wav", ".wav")
mimetypes.add_type("application/javascript", ".js")


def is_loopback_host(host: str) -> bool:
    return (host or "").strip().lower() in ("127.0.0.1", "localhost", "::1", "[::1]")


def is_loopback_client(addr: str) -> bool:
    a = (addr or "").strip().lower()
    return a in ("127.0.0.1", "::1") or a.startswith("127.")


def create_server(host: str, port: int, auth_token: str | None = None) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    srv.auth_token = auth_token or None  # type: ignore[attr-defined]
    srv.require_token_for_all = bool(auth_token)  # type: ignore[attr-defined]
    return srv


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

    def _err(self, msg: str, status: int = 400, extra_obj: dict | None = None) -> None:
        payload = {"error": msg}
        if extra_obj:
            payload.update(extra_obj)
        self._json(payload, status)

    def _extract_token(self, query_str: str = "") -> str:
        hdr = (self.headers.get("X-Auth-Token") or "").strip()
        if hdr:
            return hdr
        auth = (self.headers.get("Authorization") or "").strip()
        if auth.lower().startswith("bearer "):
            return auth[7:].strip()
        cookie_hdr = self.headers.get("Cookie") or ""
        if cookie_hdr:
            try:
                c = SimpleCookie()
                c.load(cookie_hdr)
                if "bv_token" in c:
                    return c["bv_token"].value.strip()
            except Exception:  # noqa: BLE001
                pass
        if query_str:
            qs = parse_qs(query_str)
            if "token" in qs and qs["token"]:
                return qs["token"][0].strip()
        return ""

    def _check_auth(self, parsed_url) -> bool:
        expected: str | None = getattr(self.server, "auth_token", None)
        require_all: bool = bool(getattr(self.server, "require_token_for_all", False))
        client_ip = self.client_address[0] if self.client_address else ""
        if not expected:
            return True
        if is_loopback_client(client_ip) and not require_all:
            return True
        provided = self._extract_token(parsed_url.query)
        if provided and hmac.compare_digest(provided, expected):
            return True
        self._err("Token akses diperlukan untuk akses non-lokal.", 401, {"auth_required": True})
        return False

    def _check_origin(self) -> bool:
        origin = (self.headers.get("Origin") or "").strip()
        if not origin:
            return True
        host = (self.headers.get("Host") or "").strip().lower()
        orig_netloc = (urlparse(origin).netloc or "").strip().lower()
        if not host or orig_netloc != host:
            self._err(f"Origin tidak diizinkan: {origin}", 403)
            return False
        return True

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
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            expected: str | None = getattr(self.server, "auth_token", None)
            if expected and path in ("/", "/index.html"):
                qs = parse_qs(parsed.query)
                if "token" in qs and qs["token"] and hmac.compare_digest(qs["token"][0].strip(), expected):
                    self._send(
                        302,
                        b"",
                        "text/plain; charset=utf-8",
                        {
                            "Location": "/",
                            "Set-Cookie": f"bv_token={expected}; HttpOnly; SameSite=Strict; Path=/",
                        },
                    )
                    return
                return self._file(STATIC / "index.html")
            if path in ("/", "/index.html"):
                return self._file(STATIC / "index.html")
            if path.startswith("/static/"):
                p = safe_child(STATIC, path[len("/static/"):])
                return self._file(p) if p else self._err("not found", 404)
            if not self._check_auth(parsed):
                return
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
            if path == "/api/session/status":
                return self._json(WARM_SESSION.status())
            return self._err("not found", 404)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._err(str(exc), 500)

    # ---------------------------------------------------------------- POST
    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if not self._check_origin():
                return
            if not self._check_auth(parsed):
                return
            body = self._body()
            if path == "/api/preview":
                return self._json(runner.preview(body, warm_session=WARM_SESSION))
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
            if path == "/api/lexicon/add":
                return self._json(runner.add_lexicon_entry(body.get("kind", "word"), body.get("key", ""), body.get("value", "")))
            if path == "/api/table-convert":
                return self._json(runner.preview_table_conversion(body.get("text", "")))
            if path == "/api/presets/save":
                return self._json(runner.save_preset(body.get("name", ""), body.get("label", ""), body.get("params") or {}))
            if path == "/api/chunk/rerender":
                bumped = runner.bump_chunk_seed_for_rerender(body.get("slot_id", ""), int(body.get("default_seed") or 1500))
                if body.get("start_render"):
                    p = dict(body.get("params") or {})
                    p["force_full"] = False
                    job = MANAGER.start(p, bool(body.get("dry_run")))
                    bumped["job_id"] = job.id
                return self._json(bumped)
            if path == "/api/session/stop":
                job = MANAGER.current
                if job and job.status in ("running", "need_oauth"):
                    job.cancel_event.set()
                return self._json(WARM_SESSION.stop(reason="user", force_colab_stop=True))
            if path == "/api/colab/stop":
                job = MANAGER.current
                if job and job.status in ("running", "need_oauth"):
                    job.cancel_event.set()
                return self._json(WARM_SESSION.stop(reason="emergency", force_colab_stop=True))
            return self._err("not found", 404)
        except (ValueError, RuntimeError) as exc:
            return self._err(str(exc), 400)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._err(str(exc), 500)


def main() -> None:
    ap = argparse.ArgumentParser(description="beng-voice Web UI lokal")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (gunakan IP Tailscale spesifik atau 0.0.0.0 dengan token)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default="", help="Token akses opsional (otomatis dibuat jika --host non-lokal)")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    token = (args.token or os.environ.get("BENG_VOICE_TOKEN") or "").strip()
    non_local = not is_loopback_host(args.host)
    if non_local and not token:
        token = secrets.token_urlsafe(24)

    srv = create_server(args.host, args.port, auth_token=token or None)
    # Jika hanya non-local auto-token (bukan --token eksplisit), loopback tetap bebas token
    if non_local and not (args.token or os.environ.get("BENG_VOICE_TOKEN")):
        srv.require_token_for_all = False  # type: ignore[attr-defined]

    def _stop_signal(_sig, _frame) -> None:
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _stop_signal)
    sigbreak = getattr(signal, "SIGBREAK", None)
    if sigbreak is not None:
        signal.signal(sigbreak, _stop_signal)

    url = f"http://127.0.0.1:{args.port}/"
    print(f"beng-voice Web UI aktif: {url}" + (f"  (bind {args.host})" if args.host != "127.0.0.1" else ""))
    if token:
        print(f"Auth token aktif (wajib untuk akses non-lokal): {token}")
        print(f"Contoh buka dari HP/Tailscale: http://<IP-TAILSCALE>:{args.port}/?token={token}")
    print("Tutup jendela ini / Ctrl+C untuk berhenti. Sesi Colab hangat otomatis mati saat idle/60m atau saat server ditutup.")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        job = MANAGER.current
        if (job and job.status in ("running", "need_oauth")) or WARM_SESSION.active:
            print("Job/sesi Colab masih aktif -> mematikan Colab demi keamanan CCU...")
            if job and job.status in ("running", "need_oauth"):
                job.cancel_event.set()
            print(WARM_SESSION.stop(reason="server_shutdown", force_colab_stop=True))
        srv.server_close()


if __name__ == "__main__":
    main()
