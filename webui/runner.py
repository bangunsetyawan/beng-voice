"""Orkestrasi job render beng-voice: Colab T4 -> render v3.1 -> unduh -> stop Colab -> mastering lokal.

Hanya pakai stdlib + colab-cli + ffmpeg lokal. Tidak pernah mengunduh .safetensors.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent.parent
FT = BASE / "finetune"
WEBUI = BASE / "webui"
JOBS_DIR = WEBUI / "jobs"
REMOTE_DIR = WEBUI / "remote"
CHUNK_CACHE_DIR = WEBUI / "chunk_cache"
OUT_DIR = BASE / "out_ui"
BANK_DIR = BASE / "bank"
BACKUP_DIR = FT / "_backup_webui"

PRESETS_PATH = FT / "voice_presets_v2.json"
LEXICON_PATH = FT / "pronunciation_lexicon.json"
ETALING_PATH = FT / "etaling_lexicon.json"

sys.path.insert(0, str(FT))
import chunk_cache as cc  # noqa: E402  (stdlib)
import infer_v2  # noqa: E402  (stdlib-safe)
import master_audio  # noqa: E402  (stdlib + ffmpeg)
import text_normalizer as tn  # noqa: E402  (stdlib)

COLAB_BIN = shutil.which("colab") or str(Path.home() / ".local" / "bin" / "colab.exe")
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

# Path model di Drive (read-only; file ini TIDAK pernah diunduh / ditimpa).
MODELS = {
    "v4": "/content/drive/MyDrive/beng-voice/models/beng_t3_v4.safetensors",
    "v3_1": "/content/drive/MyDrive/beng-voice/models/beng_t3_v3_1.safetensors",
    "v3": "/content/drive/MyDrive/beng-voice/models/beng_t3_v3.safetensors",
    "v2": "/content/drive/MyDrive/beng-voice/models/beng_t3_v2.safetensors",
}
DEFAULT_MODEL = "v3_1"
DEFAULT_PRESET = "narator_hidup_v31"
DEFAULT_SIMPLE_PRESET = "sederhana_narator_hidup"
DEFAULT_MASTER = "master_dokumenter_dinamis"
DRIVEMOUNT_DEADLINE_SEC = 300
IDLE_TIMEOUT_SEC = 900
HARD_SESSION_LIMIT_SEC = 3600
WORKER_POLL_INTERVAL_SEC = 0.15
CLIENT_IN_VM_WAIT_SLICE_SEC = 25
CLIENT_IN_VM_WAIT_POLL_SEC = 0.15


def build_worker_wait_script(
    job_id: str,
    wait_slice_sec: float = CLIENT_IN_VM_WAIT_SLICE_SEC,
    poll_sec: float = CLIENT_IN_VM_WAIT_POLL_SEC,
) -> str:
    """Build bounded in-VM poll script (0.15s local check, <=25s slice) to avoid multi-second client RPC tail latency."""
    return (
        "import json, time\n"
        "from pathlib import Path\n"
        f"jid = {json.dumps(job_id)}\n"
        "d = Path(f'/content/worker_queue/done/{jid}.json')\n"
        "f = Path(f'/content/worker_queue/failed/{jid}.json')\n"
        "sf = Path('/content/worker_state.json')\n"
        "t0 = time.monotonic()\n"
        f"deadline = t0 + {float(wait_slice_sec):.2f}\n"
        "stat = 'PENDING'\n"
        "while True:\n"
        "    if d.exists():\n"
        "        stat = json.dumps(json.loads(d.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "        break\n"
        "    if f.exists():\n"
        "        stat = json.dumps(json.loads(f.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "        break\n"
        "    if time.monotonic() >= deadline:\n"
        "        break\n"
        f"    time.sleep({float(poll_sec):.3f})\n"
        "wstate = '{}'\n"
        "try:\n"
        "    if sf.exists():\n"
        "        wstate = json.dumps(json.loads(sf.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "except Exception:\n"
        "    wstate = '{}'\n"
        "print('WSTATE=' + wstate, flush=True)\n"
        "print('VM_WAIT_SEC=' + f'{time.monotonic() - t0:.3f}', flush=True)\n"
        "print('JOBSTAT=' + stat, flush=True)\n"
    )


def build_worker_submit_wait_script(
    job_id: str,
    job_payload: dict[str, Any],
    wait_slice_sec: float = CLIENT_IN_VM_WAIT_SLICE_SEC,
    poll_sec: float = CLIENT_IN_VM_WAIT_POLL_SEC,
) -> str:
    """Atomically enqueue a worker job with VM-synced enqueued_ts and immediately wait inside the VM."""
    payload_json = json.dumps(job_payload, ensure_ascii=False)
    return (
        "import json, time\n"
        "from pathlib import Path\n"
        f"jid = {json.dumps(job_id)}\n"
        f"payload = json.loads({json.dumps(payload_json)})\n"
        "payload['enqueued_ts'] = time.time()\n"
        "pdir = Path('/content/worker_queue/pending')\n"
        "pdir.mkdir(parents=True, exist_ok=True)\n"
        "tmp = pdir / f'{jid}.json.tmp'\n"
        "dst = pdir / f'{jid}.json'\n"
        "tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')\n"
        "tmp.replace(dst)\n"
        "d = Path(f'/content/worker_queue/done/{jid}.json')\n"
        "f = Path(f'/content/worker_queue/failed/{jid}.json')\n"
        "sf = Path('/content/worker_state.json')\n"
        "t0 = time.monotonic()\n"
        f"deadline = t0 + {float(wait_slice_sec):.2f}\n"
        "stat = 'PENDING'\n"
        "while True:\n"
        "    if d.exists():\n"
        "        stat = json.dumps(json.loads(d.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "        break\n"
        "    if f.exists():\n"
        "        stat = json.dumps(json.loads(f.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "        break\n"
        "    if time.monotonic() >= deadline:\n"
        "        break\n"
        f"    time.sleep({float(poll_sec):.3f})\n"
        "wstate = '{}'\n"
        "try:\n"
        "    if sf.exists():\n"
        "        wstate = json.dumps(json.loads(sf.read_text(encoding='utf-8')), separators=(',', ':'))\n"
        "except Exception:\n"
        "    wstate = '{}'\n"
        "print('WSTATE=' + wstate, flush=True)\n"
        "print('VM_WAIT_SEC=' + f'{time.monotonic() - t0:.3f}', flush=True)\n"
        "print('JOBSTAT=' + stat, flush=True)\n"
    )

_OAUTH_URL_RE = re.compile(
    r"(https://(?:accounts\.google\.com|colab\.research\.google\.com)[^\s\"']+?)\?[^\s\"']+",
    flags=re.IGNORECASE,
)


def redact_oauth_url(text: str | None) -> str | None:
    """Redact OAuth query parameters/tokens before persisting logs or state.json to disk."""
    if text is None:
        return None
    return _OAUTH_URL_RE.sub(r"\1?[REDACTED]", text)

PARAM_LIMITS = {
    "exaggeration": (0.20, 0.95),
    "cfg_weight": (0.20, 0.90),
    "temperature": (0.40, 1.00),
    "speed": (0.80, 1.20),
    "pitch_semitone": (-3.0, 3.0),
    "pause_clause_sec": (0.0, 3.0),
    "pause_colon_sec": (0.0, 3.0),
    "pause_sentence_sec": (0.0, 3.0),
    "pause_exclamation_sec": (0.0, 3.0),
    "pause_question_sec": (0.0, 3.0),
    "pause_paragraph_sec": (0.0, 4.0),
}
BOOST_LIMITS = (0.0, 0.30)
MAX_TEXT_CHARS = 8000

STEPS = [
    ("persiapan", "Persiapan naskah & paket"),
    ("nyalakan_colab", "Nyalakan Colab T4"),
    ("unggah", "Unggah paket ke VM"),
    ("mount_drive", "Mount Google Drive"),
    ("render", "Render suara"),
    ("unduh", "Unduh hasil"),
    ("matikan_colab", "Sesi Colab / Matikan"),
    ("mastering", "Mastering lokal FFmpeg"),
]

REMOTE_BUNDLE = "/content/bv_bundle.zip"
REMOTE_OUT = "/content/out_infer_v2"


# ----------------------------------------------------------------------------- utilitas


def now_iso() -> str:
    return _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def backup_file(path: Path) -> Path:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    dst = BACKUP_DIR / f"{path.stem}_{stamp}{path.suffix}"
    shutil.copy2(path, dst)
    return dst


def slugify(text: str, default: str = "narasi") -> str:
    s = re.sub(r"[^a-z0-9_-]+", "_", (text or "").strip().lower()).strip("_-")
    return (s or default)[:48]


def clamp(v: Any, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(v)))


def split_sections(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", (text or "").strip()) if p.strip()]


def colab_env() -> dict:
    env = os.environ.copy()
    env.update({
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "COLUMNS": "2000",
        "NO_COLOR": "1",
        "TERM": "dumb",
    })
    return env


def run_colab(args: list[str], timeout: float = 180, cancel_event: threading.Event | None = None) -> tuple[int, str]:
    try:
        if cancel_event is None:
            p = subprocess.run(
                [COLAB_BIN, *args],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=colab_env(),
                stdin=subprocess.DEVNULL,
                creationflags=CREATE_NO_WINDOW,
            )
            return p.returncode, ((p.stdout or "") + (p.stderr or "")).strip()

        proc = subprocess.Popen(
            [COLAB_BIN, *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=colab_env(),
            stdin=subprocess.DEVNULL,
            creationflags=CREATE_NO_WINDOW,
        )
        chunks: list[str] = []

        def _drain() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                chunks.append(ln)

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        deadline = time.time() + timeout
        while True:
            if cancel_event.is_set():
                proc.kill()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    pass
                t.join(timeout=2)
                raise Cancelled("Dibatalkan oleh pengguna")
            try:
                rc = proc.wait(timeout=0.5)
                t.join(timeout=5)
                return rc, "".join(chunks).strip()
            except subprocess.TimeoutExpired:
                if time.time() > deadline:
                    proc.kill()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        pass
                    t.join(timeout=2)
                    return -9, f"TIMEOUT setelah {timeout:.0f}s"
    except subprocess.TimeoutExpired:
        return -9, f"TIMEOUT setelah {timeout:.0f}s"
    except FileNotFoundError:
        return -2, f"colab CLI tidak ditemukan: {COLAB_BIN}"


def parse_balance(text: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9.,]+)", text)
    return float(m.group(1).replace(",", "")) if m else None


def parse_rate_zero(text: str) -> bool:
    return re.search(r"Usage rate:\s*0(?:\.0+)?\s*/hr", text) is not None


def colab_status() -> dict:
    rc_s, sess = run_colab(["sessions"], timeout=60)
    rc_u, use = run_colab(["usage"], timeout=60)
    return {
        "sessions_text": sess,
        "usage_text": use,
        "no_sessions": "No active sessions found on server" in sess,
        "rate_zero": parse_rate_zero(use),
        "balance": parse_balance(use),
        "checked_at": now_iso(),
        "ok": rc_s == 0 and rc_u == 0,
    }


def colab_stop_all_verified(log=None, attempts: int = 4) -> dict:
    """Wajib: colab stop --all; colab sessions; colab usage -> No active sessions & 0.00/hr."""
    say = log or (lambda m: None)
    res: dict[str, Any] = {}
    for att in range(1, attempts + 1):
        rc, out_stop = run_colab(["stop", "--all"], timeout=180)
        say(f"$ colab stop --all (rc={rc}) {out_stop[-300:]}")
        st = colab_status()
        say(f"$ colab sessions -> {st['sessions_text'][-200:]}")
        say(f"$ colab usage -> {st['usage_text'].replace(chr(10), ' | ')}")
        res = {"attempt": att, "stop_text": out_stop, **st}
        if st["no_sessions"] and st["rate_zero"]:
            res["verified"] = True
            return res
        time.sleep(15)
    res["verified"] = False
    return res


# ----------------------------------------------------------------------------- data UI


def list_refs() -> list[str]:
    return sorted(f"bank/{p.name}" for p in BANK_DIR.glob("ref-*.wav"))


def init_payload() -> dict:
    presets_cfg = load_json(PRESETS_PATH)
    presets = presets_cfg.get("presets", {})
    simple_list = sorted(
        [
            {
                "key": k,
                "label": v.get("label", k),
                "desc": v.get("_simple_desc", ""),
                "order": int(v.get("_simple_order", 99)),
                "source_preset": v.get("_source_preset"),
            }
            for k, v in presets.items()
            if v.get("_simple")
        ],
        key=lambda x: x["order"],
    )
    advanced_keys = [k for k, v in presets.items() if not v.get("_simple")]
    lex = load_json(LEXICON_PATH)
    return {
        "presets": presets,
        "simple_presets": simple_list,
        "advanced_presets": advanced_keys,
        "default_preset": DEFAULT_PRESET,
        "default_simple_preset": DEFAULT_SIMPLE_PRESET if DEFAULT_SIMPLE_PRESET in presets else DEFAULT_PRESET,
        "refs": list_refs(),
        "models": MODELS,
        "default_model": DEFAULT_MODEL,
        "mastering_profiles": {k: {"label": v["label"], "description": v["description"]} for k, v in master_audio.MASTERING_PROFILES.items()},
        "default_master": DEFAULT_MASTER,
        "punctuation_rules": lex.get("punctuation_rules", {}),
        "param_limits": PARAM_LIMITS,
        "boost_limits": BOOST_LIMITS,
        "max_text_chars": MAX_TEXT_CHARS,
        "idle_timeout_sec": IDLE_TIMEOUT_SEC,
        "hard_session_limit_sec": HARD_SESSION_LIMIT_SEC,
    }


def get_lexicons() -> dict:
    lex = load_json(LEXICON_PATH)
    et = load_json(ETALING_PATH)
    return {
        "word": lex.get("word_replacements", {}),
        "phrase": lex.get("phrase_replacements", {}),
        "etaling": et.get("exact_words", {}),
    }


def save_lexicon(kind: str, entries: dict) -> dict:
    if not isinstance(entries, dict):
        raise ValueError("entries harus objek {kata: pengganti}")
    clean: dict[str, str] = {}
    for k, v in entries.items():
        k2, v2 = str(k).strip(), str(v).strip()
        if not k2 or not v2:
            continue
        if len(k2) > 80 or len(v2) > 120:
            raise ValueError(f"Entri terlalu panjang: {k2[:30]}")
        clean[k2] = v2
    if kind in ("word", "phrase"):
        data = load_json(LEXICON_PATH)
        key = "word_replacements" if kind == "word" else "phrase_replacements"
        bk = backup_file(LEXICON_PATH)
        data[key] = clean
        write_json(LEXICON_PATH, data)
    elif kind == "etaling":
        data = load_json(ETALING_PATH)
        lowered = {k.lower(): v for k, v in clean.items()}
        bad = [k for k in lowered if not re.fullmatch(r"[a-z]+", k)]
        if bad:
            raise ValueError(f"Kunci e-taling harus huruf kecil tanpa spasi: {', '.join(bad[:5])}")
        bk = backup_file(ETALING_PATH)
        data["exact_words"] = lowered
        write_json(ETALING_PATH, data)
    else:
        raise ValueError("kind harus word/phrase/etaling")
    tn._ETALING_CACHE.clear()
    return {"saved": len(clean), "backup": str(bk.relative_to(BASE))}


def add_lexicon_entry(kind: str, key: str, value: str) -> dict:
    """Add or update a single lexicon entry cleanly with automatic backup."""
    k2, v2 = str(key or "").strip(), str(value or "").strip()
    if not k2 or not v2:
        raise ValueError("Kata dan ejaan pengganti wajib diisi")
    if len(k2) > 80 or len(v2) > 120:
        raise ValueError("Entri terlalu panjang")
    if kind in ("word", "phrase"):
        data = load_json(LEXICON_PATH)
        sec_key = "word_replacements" if kind == "word" else "phrase_replacements"
        bk = backup_file(LEXICON_PATH)
        data.setdefault(sec_key, {})[k2] = v2
        write_json(LEXICON_PATH, data)
    elif kind == "etaling":
        kl = k2.lower()
        if not re.fullmatch(r"[a-z]+", kl):
            raise ValueError("Kunci e-taling harus huruf kecil tanpa spasi")
        data = load_json(ETALING_PATH)
        bk = backup_file(ETALING_PATH)
        data.setdefault("exact_words", {})[kl] = v2
        write_json(ETALING_PATH, data)
    else:
        raise ValueError("kind harus word/phrase/etaling")
    tn._ETALING_CACHE.clear()
    bk_str = str(bk.relative_to(BASE)) if bk.is_relative_to(BASE) else str(bk)
    return {"ok": True, "kind": kind, "key": k2, "value": v2, "backup": bk_str}


def preview_table_conversion(text: str) -> dict:
    """Return approved template conversion for all detected Markdown/tab tables in text."""
    tables = tn.detect_tables(text or "")
    converted = text or ""
    for tb in tables:
        converted = converted.replace(tb["raw"], tb["suggested_narration"], 1)
    return {"tables_count": len(tables), "tables": tables, "converted_text": converted}


def effective_preset(params: dict) -> tuple[str, dict, dict]:
    presets_cfg = load_json(PRESETS_PATH)
    name = params.get("preset") or DEFAULT_PRESET
    if name not in presets_cfg["presets"]:
        raise ValueError(f"Preset tidak dikenal: {name}")
    eff = dict(presets_cfg["presets"][name])
    ovr = params.get("overrides") or {}
    for key, (lo, hi) in PARAM_LIMITS.items():
        if key in ovr and ovr[key] is not None and ovr[key] != "":
            eff[key] = round(clamp(ovr[key], lo, hi), 3)
    if ovr.get("ref"):
        if ovr["ref"] not in list_refs():
            raise ValueError(f"Referensi tidak ada: {ovr['ref']}")
        eff["ref"] = ovr["ref"]
    return name, eff, presets_cfg


def effective_boosts(params: dict) -> tuple[float, float]:
    rules = load_json(LEXICON_PATH).get("punctuation_rules", {})
    q = params.get("q_boost")
    if q is None or q == "":
        q = rules.get("exaggeration_boost_question", 0.14)
    e = params.get("e_boost")
    if e is None or e == "":
        e = rules.get("exaggeration_boost_exclamation", 0.16)
    return round(clamp(q, *BOOST_LIMITS), 3), round(clamp(e, *BOOST_LIMITS), 3)


def write_job_lexicons(dst_dir: Path, q_boost: float, e_boost: float) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    lex = load_json(LEXICON_PATH)
    lex.setdefault("punctuation_rules", {})
    lex["punctuation_rules"]["exaggeration_boost_question"] = q_boost
    lex["punctuation_rules"]["exaggeration_boost_exclamation"] = e_boost
    write_json(dst_dir / "pronunciation_lexicon.json", lex)
    shutil.copy2(ETALING_PATH, dst_dir / "etaling_lexicon.json")
    return dst_dir / "pronunciation_lexicon.json"


_preview_lock = threading.Lock()


def preview(params: dict, warm_session: WarmSessionManager | None = None) -> dict:
    """Pecah naskah persis seperti infer_v2.py (0 CCU) untuk dicek sebelum render."""
    text = params.get("text") or ""
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Naskah terlalu panjang ({len(text)} > {MAX_TEXT_CHARS} karakter)")
    name, eff, presets_cfg = effective_preset(params)
    q_boost, e_boost = effective_boosts(params)
    model_key = params.get("model") or DEFAULT_MODEL
    if warm_session is not None and warm_session.active and model_key in warm_session.model_identities:
        model_identity = warm_session.model_identities[model_key]
    else:
        model_identity = MODELS.get(model_key, model_key)
    sections = split_sections(text)
    rows: list[dict] = []
    total_pause = 0.0
    total_words = 0
    cache_store = cc.ChunkCacheStore(CHUNK_CACHE_DIR)
    cached_count = 0
    with _preview_lock:
        tmp_lex = write_job_lexicons(WEBUI / "_tmp_preview", q_boost, e_boost)
        tn._ETALING_CACHE.clear()
        for s_idx, sec in enumerate(sections):
            chunks = tn.split_script_chunks(sec, str(tmp_lex), preset=eff)
            for c_idx, ch in enumerate(chunks):
                last_sec = s_idx == len(sections) - 1
                last_chunk = c_idx == len(chunks) - 1
                style = ch.get("style_override")
                active = tn.resolve_style_preset(eff, style)
                punct = ch.get("punct_type", "period")
                exag = min(0.95, max(0.20, float(active["exaggeration"]) + float(ch["exag_delta"]) + (0.03 if punct == "clause" else 0.0)))
                pause = tn.resolve_chunk_pause(ch, active, is_last_chunk_of_sec=last_chunk, is_final_global_chunk=(last_sec and last_chunk))
                ref_rel = active.get("ref") or ""
                ref_file = BASE / ref_rel if ref_rel else None
                ref_sha = cc.file_sha256(ref_file) if (ref_file and ref_file.is_file()) else ref_rel
                slot_id = cc.chunk_slot_id(ch["tts_text"], punct, style)
                default_seed = infer_v2.stable_chunk_seed(1500, ch["tts_text"], punct, style, 0)
                chunk_seed = cache_store.get_or_init_seed(slot_id, default_seed, persist=False)
                cache_key = cc.compute_chunk_cache_key(
                    tts_text=ch["tts_text"],
                    punct_type=punct,
                    effective_preset=active,
                    ref_sha256=ref_sha,
                    model_identity=model_identity,
                    chunk_seed=chunk_seed,
                    style_override=style,
                    explicit_pause_sec=ch.get("explicit_pause_sec"),
                    is_last_chunk_of_sec=last_chunk,
                    is_final_global_chunk=(last_sec and last_chunk),
                    q_boost=q_boost,
                    e_boost=e_boost,
                    exag_used=exag,
                )
                is_cached = (warm_session.is_key_cached(cache_key) if warm_session is not None else False) or cache_store.has(cache_key)
                if is_cached:
                    cached_count += 1
                total_pause += pause
                total_words += len(ch["tts_text"].split())
                rows.append({
                    "section": s_idx + 1,
                    "chunk": c_idx + 1,
                    "orig_text": ch.get("orig_text", ch["tts_text"]),
                    "tts_text": ch["tts_text"],
                    "norm_tokens": ch.get("norm_tokens") or [],
                    "norm_changes": ch.get("norm_changes") or [],
                    "word_count": ch["word_count"],
                    "punct_type": punct,
                    "style_override": style,
                    "exaggeration": round(exag, 3),
                    "pause_after_sec": round(pause, 3),
                    "ref": active.get("ref"),
                    "slot_id": slot_id,
                    "chunk_seed": chunk_seed,
                    "cache_key": cache_key,
                    "cached": is_cached,
                    "changed_from_cache": not is_cached,
                })
    # Perkiraan kasar: render v3.1 'narator_hidup_v31' terukur ~97 WPM pada speed 0.98 (sudah termasuk jeda).
    est_wpm = 99.0 * float(eff.get("speed", 1.0))
    est_sec = (total_words / est_wpm) * 60.0 if est_wpm else 0.0
    audit = tn.audit_script(text, str(WEBUI / "_tmp_preview" / "pronunciation_lexicon.json"), preset=eff)
    return {
        "preset": name,
        "effective_preset": eff,
        "q_boost": q_boost,
        "e_boost": e_boost,
        "sections": len(sections),
        "chunks": rows,
        "cache_summary": {
            "total": len(rows),
            "cached": cached_count,
            "changed": len(rows) - cached_count,
        },
        "total_words": total_words,
        "total_pause_sec": round(total_pause, 2),
        "estimated_duration_sec": round(est_sec, 1),
        "audit": audit,
    }


def bump_chunk_seed_for_rerender(slot_id: str, default_seed: int = 1500) -> dict:
    """Bump manifest seed for a single chunk so only that chunk invalidates its cache key."""
    if not slot_id:
        raise ValueError("slot_id wajib diisi")
    store = cc.ChunkCacheStore(CHUNK_CACHE_DIR)
    new_seed = store.bump_seed(slot_id, default_seed)
    return {"ok": True, "slot_id": slot_id, "new_seed": new_seed}


def save_preset(name: str, label: str, params: dict) -> dict:
    name = slugify(name, "")
    if not name:
        raise ValueError("Nama preset kosong")
    presets_cfg = load_json(PRESETS_PATH)
    existing = presets_cfg["presets"].get(name)
    if existing and not existing.get("_webui"):
        raise ValueError(f"Preset '{name}' sudah ada dan bukan buatan Web UI; pakai nama lain.")
    _, eff, _ = effective_preset(params)
    eff = {k: v for k, v in eff.items() if not k.startswith("_")}
    eff["label"] = (label or name).strip()[:80]
    eff["_webui"] = True
    eff["_created"] = now_iso()
    bk = backup_file(PRESETS_PATH)
    presets_cfg["presets"][name] = eff
    write_json(PRESETS_PATH, presets_cfg)
    return {"saved": name, "backup": str(bk.relative_to(BASE))}


# ----------------------------------------------------------------------------- job


class Cancelled(Exception):
    pass


class Job:
    def __init__(self, params: dict, dry_run: bool, warm_session: WarmSessionManager | None = None):
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        self.basename = slugify(params.get("basename") or "narasi")
        self.id = f"{stamp}_{self.basename}"
        self.params = params
        self.dry_run = dry_run
        self.warm_session = warm_session
        self.keep_warm = bool(params.get("keep_warm", True))
        raw_idle_min = params.get("idle_timeout_min")
        if raw_idle_min is not None and str(raw_idle_min).strip() != "":
            self.idle_timeout_sec = max(300, min(HARD_SESSION_LIMIT_SEC, int(float(raw_idle_min)) * 60))
        else:
            self.idle_timeout_sec = warm_session.idle_timeout_sec if warm_session is not None else IDLE_TIMEOUT_SEC
        self.session_kept_alive = False
        self.reused_warm_session = False
        self._sections_for_job: list[str] = []
        self._presets_cfg_for_job: dict[str, Any] = {}
        self._model_key_for_job: str = DEFAULT_MODEL
        self.dir = JOBS_DIR / self.id
        self.out_dir = OUT_DIR / self.id
        self._fresh_session = f"bvui{stamp[-6:]}"
        self.session = self._fresh_session
        self.status = "queued"
        self.steps = {k: "pending" for k, _ in STEPS}
        self.step_notes: dict[str, str] = {}
        self.logs: list[str] = []
        self.oauth_url: str | None = None
        self.oauth_event = threading.Event()
        self.cancel_event = threading.Event()
        self.outputs: dict[str, str] = {}
        self.metrics: dict[str, Any] = {}
        self.render_info: dict[str, Any] = {}
        self.shutdown: dict[str, Any] = {}
        self.ccu_before: float | None = None
        self.ccu_after: float | None = None
        self.error: str | None = None
        self.started_at = now_iso()
        self.t0 = time.time()
        self.finished_at: str | None = None
        self.total_chunks = 0
        self.colab_touched = False
        self._lock = threading.Lock()
        self.dir.mkdir(parents=True, exist_ok=True)

    # -- state
    def log(self, msg: str) -> None:
        safe_msg = redact_oauth_url(msg) or ""
        line = f"[{_dt.datetime.now().strftime('%H:%M:%S')}] {safe_msg}"
        with self._lock:
            self.logs.append(line)
            if len(self.logs) > 600:
                self.logs = self.logs[-600:]
        try:
            with open(self.dir / "runner.log", "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def set_step(self, key: str, state: str, note: str | None = None) -> None:
        self.steps[key] = state
        if note is not None:
            self.step_notes[key] = note
        self.save()

    def check_cancel(self) -> None:
        if self.cancel_event.is_set():
            raise Cancelled("Dibatalkan oleh pengguna")

    def to_dict(self, full_logs: bool = False, for_disk: bool = False) -> dict:
        with self._lock:
            logs = list(self.logs if full_logs else self.logs[-120:])
        oauth_out = redact_oauth_url(self.oauth_url) if for_disk else (self.oauth_url if self.status == "need_oauth" else None)
        return {
            "id": self.id,
            "basename": self.basename,
            "dry_run": self.dry_run,
            "session": self.session,
            "status": self.status,
            "steps": [{"key": k, "label": lbl, "state": self.steps[k], "note": self.step_notes.get(k, "")} for k, lbl in STEPS],
            "oauth_url": oauth_out,
            "outputs": self.outputs,
            "metrics": self.metrics,
            "render_info": self.render_info,
            "shutdown": {k: v for k, v in self.shutdown.items() if k not in ("stop_text",)},
            "ccu_before": self.ccu_before,
            "ccu_after": self.ccu_after,
            "ccu_used": round(self.ccu_before - self.ccu_after, 2) if (self.ccu_before is not None and self.ccu_after is not None) else None,
            "error": self.error,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round(time.time() - self.t0, 1) if not self.finished_at else self.metrics.get("wall_sec"),
            "total_chunks": self.total_chunks,
            "keep_warm": self.keep_warm,
            "session_kept_alive": self.session_kept_alive,
            "reused_warm_session": self.reused_warm_session,
            "params": self.params,
            "logs": logs,
        }

    def save(self) -> None:
        try:
            write_json(self.dir / "state.json", self.to_dict(full_logs=True, for_disk=True))
        except OSError:
            pass

    # -- colab helpers
    def colab(self, args: list[str], timeout: float = 180, retries: int = 1, quiet: bool = False) -> str:
        last = ""
        for att in range(1, retries + 1):
            self.check_cancel()
            rc, out = run_colab(args, timeout=timeout, cancel_event=self.cancel_event)
            if not quiet or rc != 0:
                self.log(f"$ colab {' '.join(args)} -> rc={rc}" + (f"\n{out[-1200:]}" if out else ""))
            if rc == 0:
                return out
            last = out
            if att < retries:
                time.sleep(5)
        raise RuntimeError(f"colab {' '.join(args[:2])} gagal: {last[-400:]}")

    def exec_file(self, path: Path, timeout: float = 90, retries: int = 3, quiet: bool = False) -> str:
        return self.colab(["exec", "-s", self.session, "-f", str(path), "--timeout", str(int(timeout))], timeout=timeout + 60, retries=retries, quiet=quiet)

    # -- pipeline
    def run(self) -> None:
        self.status = "running"
        self.save()
        try:
            self._prepare()
            if self.dry_run:
                self._dry_run_body()
            else:
                self._real_body()
            self._mastering()
            self.status = "done"
        except Cancelled as exc:
            self.status = "cancelled"
            self.error = str(exc)
            self.log(f"DIBATALKAN: {exc}")
        except Exception as exc:  # noqa: BLE001
            self.status = "failed"
            self.error = str(exc)
            self.log(f"GAGAL: {exc}\n{traceback.format_exc()[-1500:]}")
        finally:
            if self.warm_session is not None and self.warm_session.job_busy:
                self.warm_session.mark_busy(False)
            for k, _ in STEPS:
                if self.steps[k] in ("running", "waiting"):
                    self.steps[k] = "failed" if self.status == "failed" else "skipped"
            if self.colab_touched and not self.shutdown and not self.session_kept_alive:
                # Jaring pengaman: bila tidak sengaja dijaga hangat / batal / gagal, Colab wajib mati.
                if self.warm_session is not None:
                    self.set_step("matikan_colab", "running")
                    self.shutdown = self.warm_session.stop(reason="job_cancelled_or_failed", force_colab_stop=True)
                    self.ccu_after = self.shutdown.get("balance")
                    ok = self.shutdown.get("verified")
                    self.set_step(
                        "matikan_colab",
                        "done" if ok else "failed",
                        f"No active sessions | 0.00/hr | saldo {self.ccu_after}" if ok else "BELUM terverifikasi!",
                    )
                else:
                    self._shutdown_colab()
            self.metrics["wall_sec"] = round(time.time() - self.t0, 1)
            self.finished_at = now_iso()
            self.log(f"JOB {self.status.upper()} dalam {self.metrics['wall_sec']}s")
            self.save()

    def _prepare(self) -> None:
        self.set_step("persiapan", "running")
        p = self.params
        text = p.get("text") or ""
        sections = split_sections(text)
        if not sections:
            raise ValueError("Naskah kosong")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"Naskah terlalu panjang ({len(text)} > {MAX_TEXT_CHARS})")
        model_key = p.get("model") or DEFAULT_MODEL
        if model_key not in MODELS:
            raise ValueError(f"Model tidak dikenal: {model_key}")
        master = p.get("mastering") or DEFAULT_MASTER
        if master != "none" and master not in master_audio.MASTERING_PROFILES:
            raise ValueError(f"Profil mastering tidak dikenal: {master}")

        name, eff, presets_cfg = effective_preset(p)
        q_boost, e_boost = effective_boosts(p)
        self._sections_for_job = sections
        self._presets_cfg_for_job = presets_cfg
        self._model_key_for_job = model_key
        pv = preview(p, warm_session=self.warm_session)
        self.total_chunks = len(pv["chunks"])

        bundle_dir = self.dir / "bundle"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True)
        presets_cfg["presets"][name] = eff  # override hanya di salinan job
        write_json(bundle_dir / "voice_presets_v2.json", presets_cfg)
        write_job_lexicons(bundle_dir, q_boost, e_boost)
        job = {
            "job_name": self.basename,
            "version": f"v3.1-webui ({model_key})",
            "model_path": MODELS[model_key],
            "preset": name,
            "output_basename": self.basename,
            "run_calibration": False,
            "sections": sections,
        }
        write_json(bundle_dir / "infer_job.json", job)
        for fn in ("infer_v2.py", "infer_pipeline_v2.py", "text_normalizer.py", "chunk_cache.py", "colab_worker.py"):
            if (FT / fn).exists():
                shutil.copy2(FT / fn, bundle_dir / fn)

        zip_path = self.dir / "bv_bundle.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in sorted(bundle_dir.iterdir()):
                zf.write(f, f.name)
            for ref in list_refs():
                zf.write(BASE / ref, f"refs/{Path(ref).name}")
        self.bundle_zip = zip_path
        self.render_info.update({
            "preset": name,
            "effective_preset": eff,
            "q_boost": q_boost,
            "e_boost": e_boost,
            "model": MODELS[model_key],
            "sections": len(sections),
            "chunks": self.total_chunks,
            "words": pv["total_words"],
            "estimated_duration_sec": pv["estimated_duration_sec"],
            "mastering": master,
        })
        self.log(f"Paket siap: {zip_path.name} ({zip_path.stat().st_size} B), {len(sections)} bagian / {self.total_chunks} chunk, preset={name}, model={model_key}")
        self.set_step("persiapan", "done", f"{self.total_chunks} chunk, ~{pv['estimated_duration_sec']}s")

    # -- uji kering
    def _dry_run_body(self) -> None:
        st = colab_status()
        self.ccu_before = st["balance"]
        self.log(f"[DRY] colab usage -> saldo {st['balance']} | sesi kosong={st['no_sessions']}")
        for key in ("nyalakan_colab", "unggah"):
            self.set_step(key, "running")
            time.sleep(1.0)
            self.check_cancel()
            self.set_step(key, "done", "simulasi (tanpa Colab)")
        self.set_step("mount_drive", "running")
        if self.params.get("simulate_oauth", True):
            self.oauth_url = "https://accounts.google.com/o/oauth2/auth?DRY_RUN_SIMULASI=1&client_id=contoh-tidak-dipakai"
            self.status = "need_oauth"
            self.set_step("mount_drive", "waiting", "menunggu tombol 'Sudah izin'")
            self.log("[DRY] Simulasi permintaan OAuth Drive. Tekan 'Sudah izin, lanjutkan'.")
            deadline = time.time() + 600
            while not self.oauth_event.wait(1.0):
                self.check_cancel()
                if time.time() > deadline:
                    raise RuntimeError("Simulasi OAuth habis waktu")
            self.status = "running"
            self.oauth_url = None
        self.set_step("mount_drive", "done", "simulasi")
        self.set_step("render", "running")
        src = BASE / "out_test" / "tes_v3_1_narator_hidup_128k.mp3"
        for i in range(1, 4):
            self.check_cancel()
            self.render_info["chunks_done"] = min(self.total_chunks, i * max(1, self.total_chunks // 3))
            self.save()
            time.sleep(1.0)
        self.set_step("render", "done", f"simulasi: pakai {src.name}")
        self.set_step("unduh", "running")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        preset_slug = slugify(self.render_info.get("preset") or "preset")
        raw_mp3 = self.out_dir / f"{self.basename}_{preset_slug}_128k.mp3"
        shutil.copy2(src, raw_mp3)
        self.outputs["raw_mp3"] = raw_mp3.name
        self.master_src = raw_mp3
        self.set_step("unduh", "done", "salin sampel lokal")
        self.set_step("matikan_colab", "running")
        st2 = colab_status()
        self.shutdown = {**st2, "verified": st2["no_sessions"] and st2["rate_zero"], "dry_run": True}
        self.ccu_after = st2["balance"]
        self.set_step("matikan_colab", "done" if self.shutdown["verified"] else "failed",
                      "No active sessions | 0.00/hr" if self.shutdown["verified"] else "cek manual!")

    # -- render sungguhan
    def _ingest_report_metrics(self, report_path: Path) -> list[str]:
        rendered_keys: list[str] = []
        try:
            rep = load_json(report_path)
            self.metrics["render"] = {
                k: rep.get(k)
                for k in (
                    "total_duration_sec", "total_words", "overall_wpm", "mean_chunk_word_similarity",
                    "mean_chunk_char_similarity", "mean_section_word_similarity", "mean_section_char_similarity",
                    "total_retries", "total_retries_paid", "total_attempts_paid",
                    "total_hallucination_flags", "needs_review_count", "elapsed_sec", "rubberband_used",
                    "cache_hits", "cache_misses", "full_audio_eval_skipped", "timing_breakdown_sec",
                )
            }
            if self.metrics["render"].get("elapsed_sec") is None:
                tb = rep.get("timing_breakdown_sec") or {}
                if tb.get("total_job_sec") is not None:
                    self.metrics["render"]["elapsed_sec"] = tb["total_job_sec"]
            self.metrics["render"]["range_semitone"] = (rep.get("overall_pitch") or {}).get("range_semitone")
            self.metrics["render"]["p50_hz"] = (rep.get("overall_pitch") or {}).get("p50_hz")
            low = []
            all_chunks = []
            for s in rep.get("sections", []):
                for c in s.get("chunks", []):
                    ck = c.get("cache_key")
                    if ck:
                        rendered_keys.append(str(ck))
                    row = {
                        "s": s["section"],
                        "c": c["chunk_index"],
                        "tts": c["tts_text"],
                        "asr": c.get("asr_text", ""),
                        "word": c.get("word_similarity"),
                        "char": c.get("char_similarity"),
                        "wpm": c.get("wpm"),
                        "needs_review": bool(c.get("needs_review")),
                        "slot_id": c.get("slot_id") or cc.chunk_slot_id(c["tts_text"], c.get("punct_type", "period"), c.get("style_override")),
                        "chunk_seed": c.get("chunk_seed_base"),
                        "cache_key": ck,
                        "from_cache": bool(c.get("from_cache", False)),
                        "flags": c.get("hallucination_flags") or [],
                        "tempo_warnings": c.get("tempo_warnings") or [],
                    }
                    all_chunks.append(row)
                    if row["needs_review"] or (row["word"] is not None and row["word"] < 0.95):
                        low.append(row)
            self.metrics["low_chunks"] = low
            self.metrics["all_chunks"] = all_chunks
        except Exception as exc:  # noqa: BLE001
            self.log(f"Laporan tidak terbaca: {exc}")
        return rendered_keys

    def _real_body(self) -> None:
        if self.warm_session is not None and (self.keep_warm or self.warm_session.active):
            self._real_body_warm()
        else:
            self._real_body_oneshot()

    def _real_body_warm(self) -> None:
        ws = self.warm_session
        assert ws is not None
        reused = False
        model_identity = ws.model_identity or ""

        # 1) Coba pakai ulang sesi hangat aktif tanpa startup / OAuth ulang
        if ws.active and ws.worker_ready and ws.session:
            self.session = ws.session
            self.colab_touched = True
            self.ccu_before = ws.ccu_before
            try:
                cout = self.exec_file(REMOTE_DIR / "check_worker.py", timeout=30, retries=2, quiet=True)
                m = re.search(r"BVWORKER=(\{.*\})", cout)
                if m:
                    info = json.loads(m.group(1))
                    st_name = str((info.get("state") or {}).get("status") or "")
                    if info.get("alive") and st_name not in ("STOPPED", "STOPPED_IDLE_TIMEOUT", "STOPPED_HARD_LIMIT", "FAILED"):
                        reused = True
                        self.reused_warm_session = True
                        model_identity = str((info.get("state") or {}).get("model_identity") or model_identity)
                        ws.set_idle_timeout(self.idle_timeout_sec)
                        self.set_step("nyalakan_colab", "done", f"Sesi hangat aktif ({self.session})")
                        self.set_step("unggah", "done", "Pakai paket di VM (0 dtk)")
                        self.set_step("mount_drive", "done", "Drive sudah ter-mount (0 OAuth)")
                        self.log(f"Memakai ulang sesi hangat {self.session} (0 OAuth, tanpa cold-start)")
            except Exception as exc:  # noqa: BLE001
                self.log(f"Cek sesi hangat gagal ({exc}); menyambung ulang sesi baru...")

            if not reused:
                self.log("Sesi hangat sudah tidak aktif; mematikan sisa VM lalu memulai sesi baru...")
                ws.stop(reason="stale_reconnect", force_colab_stop=True)
                self.session = self._fresh_session
                self.colab_touched = False

        # 2) Cold-boot worker persisten bila belum ada sesi hangat yang sehat
        if not reused:
            st = colab_status()
            self.ccu_before = st["balance"]
            self.log(f"Saldo awal: {st['balance']} CCU | sesi kosong={st['no_sessions']} | rate0={st['rate_zero']}")
            if not st["ok"]:
                raise RuntimeError("colab-cli tidak merespons (cek login colab).")
            if not st["no_sessions"]:
                raise RuntimeError("Masih ada sesi Colab aktif. Matikan dulu lewat tombol 'Darurat: Matikan Colab'.")

            self.set_step("nyalakan_colab", "running")
            self.colab_touched = True
            self.colab(["new", "-s", self.session, "--gpu", "T4"], timeout=420, retries=2)
            gpu_out = self.exec_file(REMOTE_DIR / "gpu_check.py", timeout=60)
            m = re.search(r"GPU=(.+)", gpu_out)
            gpu = m.group(1).strip() if m else "?"
            if "T4" not in gpu:
                raise RuntimeError(f"GPU bukan T4: {gpu}")
            self.set_step("nyalakan_colab", "done", gpu)

            self.set_step("mount_drive", "running", "memulai mount Drive (paralel unggah)...")
            mount_err: list[BaseException] = []

            def _mount_worker() -> None:
                try:
                    self._drivemount()
                except BaseException as exc:  # noqa: BLE001
                    mount_err.append(exc)

            mount_thread = threading.Thread(target=_mount_worker, name=f"mount-{self.id}", daemon=True)
            mount_thread.start()

            self.set_step("unggah", "running")
            self.colab(["upload", "-s", self.session, str(self.bundle_zip), REMOTE_BUNDLE], timeout=300, retries=3)
            out = self.exec_file(REMOTE_DIR / "extract_bundle.py", timeout=60)
            if "BUNDLE_OK" not in out:
                raise RuntimeError("Ekstrak paket di VM gagal")
            self.set_step("unggah", "done", f"{self.bundle_zip.stat().st_size // 1024} KB (paralel saat OAuth)")

            mount_thread.join()
            if mount_err:
                raise mount_err[0]
            verify_script = self.dir / "verify_model.py"
            verify_script.write_text(
                (REMOTE_DIR / "verify_model.py").read_text(encoding="utf-8").replace("__MODEL_PATH__", json.dumps(self.render_info["model"])),
                encoding="utf-8",
            )
            vout = self.exec_file(verify_script, timeout=60)
            m = re.search(r"MODEL_OK size=(\d+)", vout)
            if not m:
                raise RuntimeError(f"Model tidak terbaca di Drive: {vout[-300:]}")
            model_bytes = int(m.group(1))
            model_identity = f"{Path(self.render_info['model']).name}:{model_bytes}"
            self.set_step("mount_drive", "done", f"model {model_bytes / 1e9:.2f} GB terbaca (tidak diunduh)")

            # Luncurkan bootstrap venv312 (Jalur A) + colab_worker.py
            self.set_step("render", "running", "Menyalakan worker persisten (venv312 + model)...")
            launch_py = self.dir / "launch_worker.py"
            launch_tpl = (REMOTE_DIR / "launch_worker.py").read_text(encoding="utf-8")
            launch_py.write_text(
                launch_tpl
                .replace("__MODEL_PATH__", json.dumps(self.render_info["model"]))
                .replace("__IDLE_TIMEOUT__", str(self.idle_timeout_sec))
                .replace("__HARD_LIMIT__", str(max(600, HARD_SESSION_LIMIT_SEC - 60))),
                encoding="utf-8",
            )
            lout = self.exec_file(launch_py, timeout=60)
            if "LAUNCHED_WORKER_PID=" not in lout:
                raise RuntimeError(f"Gagal meluncurkan worker persisten: {lout[-300:]}")

            boot_t0 = time.time()
            boot_deadline = boot_t0 + 720
            boot_fails = 0
            while True:
                for _ in range(8):
                    self.check_cancel()
                    time.sleep(0.5)
                try:
                    cout = self.exec_file(REMOTE_DIR / "check_worker.py", timeout=30, retries=3, quiet=True)
                    boot_fails = 0
                except RuntimeError as exc:
                    boot_fails += 1
                    self.log(f"Cek startup worker gagal ({boot_fails}x): {exc}")
                    if boot_fails >= 4:
                        raise
                    continue
                m = re.search(r"BVWORKER=(\{.*\})", cout)
                if not m:
                    continue
                info = json.loads(m.group(1))
                wstate = info.get("state") or {}
                st_name = str(wstate.get("status") or "")
                tail = info.get("tail") or []
                self.render_info["remote_tail"] = tail[-25:]
                if st_name == "INSTALLING_VENV":
                    self.set_step("render", "running", "Instal venv312 & paket (Jalur A, ~80 dtk)...")
                elif st_name == "LOADING_MODELS":
                    self.set_step("render", "running", "Muat Chatterbox + model + Whisper ke GPU...")
                elif st_name == "READY":
                    model_identity = str(wstate.get("model_identity") or model_identity)
                    self.log(f"Worker siap ({model_identity}) dalam {time.time() - boot_t0:.1f}s")
                    break
                elif st_name == "FAILED":
                    raise RuntimeError("Worker gagal startup:\n" + str(wstate.get("error") or "\n".join(tail[-15:])))
                if not info.get("alive") and (time.time() - boot_t0) > 15:
                    raise RuntimeError("Worker berhenti saat startup:\n" + "\n".join(tail[-15:]))
                if time.time() > boot_deadline:
                    raise RuntimeError("Startup worker melebihi batas 12 menit; dihentikan demi hemat CCU.")

            ws.register_ready(
                session=self.session,
                model_key=self._model_key_for_job,
                model_identity=model_identity,
                ccu_before=self.ccu_before,
                idle_timeout_sec=self.idle_timeout_sec,
            )

        # 3) Kirim job render & tunggu dengan in-VM polling cepat (0.15s / slice 12s)
        ws.mark_busy(True)
        presets_cfg = dict(self._presets_cfg_for_job)
        presets_cfg["presets"] = dict(presets_cfg.get("presets") or {})
        preset_name = str(self.render_info["preset"])
        presets_cfg["presets"][preset_name] = self.render_info["effective_preset"]
        lex_cfg = load_json(LEXICON_PATH)
        lex_cfg.setdefault("punctuation_rules", {})
        lex_cfg["punctuation_rules"]["exaggeration_boost_question"] = self.render_info["q_boost"]
        lex_cfg["punctuation_rules"]["exaggeration_boost_exclamation"] = self.render_info["e_boost"]
        etaling_cfg = load_json(ETALING_PATH)
        manifest_seeds = cc.ChunkCacheStore(CHUNK_CACHE_DIR).load_manifest().get("seeds", {})
        force_full = bool(self.params.get("force_full", False))

        worker_job = {
            "job_id": self.id,
            "mode": "render",
            "job_name": self.basename,
            "output_basename": self.basename,
            "model_path": self.render_info["model"],
            "preset": preset_name,
            "presets_cfg": presets_cfg,
            "lexicon_cfg": lex_cfg,
            "etaling_cfg": etaling_cfg,
            "sections": self._sections_for_job,
            "q_boost": self.render_info["q_boost"],
            "e_boost": self.render_info["e_boost"],
            "partial": not force_full,
            "force_full": force_full,
            "manifest_seeds": manifest_seeds,
            "idle_timeout_sec": self.idle_timeout_sec,
            "copy_to_drive": False,
        }

        submit_py = self.dir / "submit_wait.py"
        wait_py = self.dir / "wait_slice.py"
        submit_py.write_text(
            build_worker_submit_wait_script(self.id, worker_job, wait_slice_sec=12.0, poll_sec=WORKER_POLL_INTERVAL_SEC),
            encoding="utf-8",
        )
        wait_py.write_text(
            build_worker_wait_script(self.id, wait_slice_sec=12.0, poll_sec=WORKER_POLL_INTERVAL_SEC),
            encoding="utf-8",
        )

        self.set_step("render", "running", "Mengirim job ke worker hangat..." if reused else "Mulai render di worker...")
        max_min = float(self.params.get("max_render_min") or 45)
        deadline = time.time() + max_min * 60
        first_slice = True
        poll_fails = 0
        done_meta: dict[str, Any] = {}
        while True:
            self.check_cancel()
            try:
                out = self.exec_file(submit_py if first_slice else wait_py, timeout=60, retries=2 if first_slice else 3, quiet=True)
                first_slice = False
                poll_fails = 0
            except RuntimeError as exc:
                poll_fails += 1
                self.log(f"Polling worker gagal ({poll_fails}x): {exc}")
                if poll_fails >= 4:
                    raise
                time.sleep(1.5)
                continue

            ws.touch_activity()
            wm = re.search(r"^WSTATE=(\{.+\})$", out, flags=re.MULTILINE)
            if wm:
                try:
                    wstate = json.loads(wm.group(1))
                    if wstate.get("status") == "SWAPPING_MODEL":
                        self.set_step("render", "running", f"Tukar model T3 → {wstate.get('target_model', '')}...")
                    elif wstate.get("current_job") == self.id and wstate.get("chunks_done") is not None:
                        cdone = int(wstate.get("chunks_done") or 0)
                        ctot = int(wstate.get("chunks_total") or self.total_chunks)
                        chits = int(wstate.get("cache_hits") or 0)
                        self.render_info["chunks_done"] = cdone
                        self.set_step("render", "running", f"chunk {cdone}/{ctot} (cache {chits})")
                except json.JSONDecodeError:
                    pass

            jm = re.search(r"^JOBSTAT=(.+)$", out, flags=re.MULTILINE)
            if jm:
                raw_stat = jm.group(1).strip()
                if raw_stat != "PENDING":
                    done_meta = json.loads(raw_stat)
                    break

            if time.time() > deadline:
                raise RuntimeError(f"Render melebihi batas {max_min:.0f} menit; dihentikan demi hemat CCU.")

        if done_meta.get("status") != "DONE":
            raise RuntimeError(f"Render worker gagal: {done_meta.get('error')}\n{str(done_meta.get('traceback') or '')[-1000:]}")
        self.set_step("render", "done", "Selesai di worker hangat" if reused else "Worker siap & render selesai")

        # 4) Unduh hasil & sinkronkan cache_key VM ke WarmSessionManager
        self.set_step("unduh", "running")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        outs = done_meta.get("outputs") or {}
        preset_slug = slugify(self.render_info.get("preset") or "preset")
        wanted = {
            "raw_wav": (str(outs.get("raw_wav") or ""), f"{self.basename}_{preset_slug}_raw.wav"),
            "raw_mp3": (str(outs.get("fast_mp3") or ""), f"{self.basename}_{preset_slug}_128k.mp3"),
            "report": (str(outs.get("report_json") or ""), f"{self.basename}_{preset_slug}_report.json"),
        }
        for key, (remote, local_name) in wanted.items():
            if not remote:
                raise RuntimeError(f"Worker tidak mengembalikan path output '{key}'")
            dst = self.out_dir / local_name
            self.colab(["download", "-s", self.session, remote, str(dst)], timeout=300, retries=3)
            if not dst.exists() or dst.stat().st_size == 0:
                raise RuntimeError(f"Unduhan kosong: {local_name}")
            self.outputs[key] = local_name

        report_path = self.out_dir / wanted["report"][1]
        rendered_keys = self._ingest_report_metrics(report_path)
        rep_model_id = None
        try:
            rep_model_id = load_json(report_path).get("model_identity")
        except Exception:  # noqa: BLE001
            pass
        ws.record_job_completion(self._model_key_for_job, rep_model_id or model_identity, rendered_keys)
        self.master_src = self.out_dir / wanted["raw_wav"][1]
        self.set_step("unduh", "done", ", ".join(self.outputs.values()))

        # 5) Jaga sesi tetap hangat atau matikan sesuai pilihan pengguna
        if self.keep_warm:
            self.session_kept_alive = True
            self.set_step("matikan_colab", "done", f"Sesi hangat aktif ({self.idle_timeout_sec // 60}m idle / 60m maks)")
            self.log(f"Sesi Colab hangat dijaga aktif (auto-mati {self.idle_timeout_sec // 60}m idle / maks {HARD_SESSION_LIMIT_SEC // 60}m).")
        else:
            self.set_step("matikan_colab", "running")
            self.shutdown = ws.stop(reason="job_done_oneshot", force_colab_stop=True)
            self.ccu_after = self.shutdown.get("balance")
            ok = self.shutdown.get("verified")
            self.set_step("matikan_colab", "done" if ok else "failed",
                          f"No active sessions | 0.00/hr | saldo {self.ccu_after}" if ok else "BELUM terverifikasi!")
            if not ok:
                raise RuntimeError("Colab BELUM terverifikasi mati! Tekan 'Darurat: Matikan Colab' lalu cek colab usage.")

    def _real_body_oneshot(self) -> None:
        # Pra-cek: jangan menabrak sesi lain (stop --all di akhir akan mematikannya).
        st = colab_status()
        self.ccu_before = st["balance"]
        self.log(f"Saldo awal: {st['balance']} CCU | sesi kosong={st['no_sessions']} | rate0={st['rate_zero']}")
        if not st["ok"]:
            raise RuntimeError("colab-cli tidak merespons (cek login colab).")
        if not st["no_sessions"]:
            raise RuntimeError("Masih ada sesi Colab aktif. Matikan dulu lewat tombol 'Darurat: Matikan Colab'.")

        # 1) Nyalakan T4
        self.set_step("nyalakan_colab", "running")
        self.colab_touched = True
        self.colab(["new", "-s", self.session, "--gpu", "T4"], timeout=420, retries=2)
        gpu_out = self.exec_file(REMOTE_DIR / "gpu_check.py", timeout=60)
        m = re.search(r"GPU=(.+)", gpu_out)
        gpu = m.group(1).strip() if m else "?"
        if "T4" not in gpu:
            raise RuntimeError(f"GPU bukan T4: {gpu}")
        self.set_step("nyalakan_colab", "done", gpu)

        # 2 & 3) Optimasi urutan: mulai Mount Drive SEGERA, unggah paket secara PARALEL selagi menunggu OAuth
        self.set_step("mount_drive", "running", "memulai mount Drive (paralel unggah)...")
        mount_err: list[BaseException] = []

        def _mount_worker() -> None:
            try:
                self._drivemount()
            except BaseException as exc:  # noqa: BLE001
                mount_err.append(exc)

        mount_thread = threading.Thread(target=_mount_worker, name=f"mount-{self.id}", daemon=True)
        mount_thread.start()

        self.set_step("unggah", "running")
        self.colab(["upload", "-s", self.session, str(self.bundle_zip), REMOTE_BUNDLE], timeout=300, retries=3)
        out = self.exec_file(REMOTE_DIR / "extract_bundle.py", timeout=60)
        if "BUNDLE_OK" not in out:
            raise RuntimeError("Ekstrak paket di VM gagal")
        self.set_step("unggah", "done", f"{self.bundle_zip.stat().st_size // 1024} KB (paralel saat OAuth)")

        mount_thread.join()
        if mount_err:
            raise mount_err[0]
        verify_script = self.dir / "verify_model.py"
        verify_script.write_text(
            (REMOTE_DIR / "verify_model.py").read_text(encoding="utf-8").replace("__MODEL_PATH__", json.dumps(self.render_info["model"])),
            encoding="utf-8",
        )
        vout = self.exec_file(verify_script, timeout=60)
        m = re.search(r"MODEL_OK size=(\d+)", vout)
        if not m:
            raise RuntimeError(f"Model tidak terbaca di Drive: {vout[-300:]}")
        self.set_step("mount_drive", "done", f"model {int(m.group(1)) / 1e9:.2f} GB terbaca (tidak diunduh)")

        # 4) Render
        self.set_step("render", "running", "menyiapkan venv + model...")
        lout = self.exec_file(FT / "launch_infer_v2.py", timeout=60)
        if "LAUNCHED_INFER_V2_PID" not in lout:
            raise RuntimeError("Gagal meluncurkan infer_pipeline_v2")
        max_min = float(self.params.get("max_render_min") or 45)
        deadline = time.time() + max_min * 60
        status = "RUNNING"
        fails = 0
        while True:
            for _ in range(20):
                self.check_cancel()
                time.sleep(1)
            try:
                cout = self.exec_file(REMOTE_DIR / "check_job.py", timeout=30, retries=3, quiet=True)
                fails = 0
            except RuntimeError as exc:
                fails += 1
                self.log(f"Cek status gagal ({fails}x): {exc}")
                if fails >= 4:
                    raise
                continue
            m = re.search(r"BVSTATUS=(\{.*\})", cout)
            if not m:
                continue
            info = json.loads(m.group(1))
            status = info["status"]
            self.render_info.update({"phase": info["phase"], "chunks_done": info["chunks_done"], "remote_tail": info["tail"][-25:]})
            note = "instal venv/paket..." if info["phase"] == "install" else f"chunk {info['chunks_done']}/{self.total_chunks}"
            self.set_step("render", "running", note)
            if status == "DONE":
                self.render_info["final_line"] = info.get("final", "")
                self.log(info.get("final", "SELESAI"))
                break
            if status == "FAILED":
                raise RuntimeError("Render gagal di VM:\n" + "\n".join(info["tail"][-15:]))
            if time.time() > deadline:
                raise RuntimeError(f"Render melebihi batas {max_min:.0f} menit; dihentikan demi hemat CCU.")
        self.set_step("render", "done", self.render_info.get("final_line", "")[:120])

        # 5) Unduh (hanya audio + laporan; model tetap di Drive; nama file menyebut preset)
        self.set_step("unduh", "running")
        self.out_dir.mkdir(parents=True, exist_ok=True)
        preset_slug = slugify(self.render_info.get("preset") or "preset")
        wanted = {
            "raw_wav": (f"{REMOTE_OUT}/{self.basename}.wav", f"{self.basename}_{preset_slug}_raw.wav"),
            "raw_mp3": (f"{REMOTE_OUT}/{self.basename}_128k.mp3", f"{self.basename}_{preset_slug}_128k.mp3"),
            "report": (f"{REMOTE_OUT}/{self.basename}_report.json", f"{self.basename}_{preset_slug}_report.json"),
        }
        for key, (remote, local_name) in wanted.items():
            dst = self.out_dir / local_name
            self.colab(["download", "-s", self.session, remote, str(dst)], timeout=300, retries=3)
            if not dst.exists() or dst.stat().st_size == 0:
                raise RuntimeError(f"Unduhan kosong: {local_name}")
            self.outputs[key] = local_name
        self._ingest_report_metrics(self.out_dir / wanted["report"][1])
        self.master_src = self.out_dir / wanted["raw_wav"][1]
        self.set_step("unduh", "done", ", ".join(self.outputs.values()))

        # 6) Matikan Colab segera setelah unduh
        self._shutdown_colab()
        if not self.shutdown.get("verified"):
            raise RuntimeError("Colab BELUM terverifikasi mati! Tekan 'Darurat: Matikan Colab' lalu cek colab usage.")

    def _drivemount(self) -> None:
        proc = subprocess.Popen(
            [COLAB_BIN, "drivemount", "-s", self.session],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=colab_env(),
            creationflags=CREATE_NO_WINDOW,
        )
        q: queue.Queue = queue.Queue()

        def reader() -> None:
            assert proc.stdout is not None
            for ln in proc.stdout:
                q.put(ln.rstrip("\r\n"))
            q.put(None)

        threading.Thread(target=reader, daemon=True).start()
        deadline = time.time() + DRIVEMOUNT_DEADLINE_SEC
        sent_enter = False
        transcript: list[str] = []
        try:
            while True:
                try:
                    ln = q.get(timeout=1.0)
                except queue.Empty:
                    ln = ""
                if ln is None:
                    break
                if ln:
                    transcript.append(ln)
                    self.log(f"[drivemount] {ln}")
                    url = re.search(r"(https://\S+)", ln)
                    if url and not self.oauth_url and any("Please visit" in t or "Authorization" in t for t in transcript[-4:]):
                        self.oauth_url = url.group(1)
                        self.status = "need_oauth"
                        self.set_step("mount_drive", "waiting", "menunggu izin Google Drive")
                if self.oauth_url and not sent_enter and self.oauth_event.is_set():
                    assert proc.stdin is not None
                    try:
                        proc.stdin.write("\n")
                        proc.stdin.flush()
                    except OSError:
                        pass
                    sent_enter = True
                    self.status = "running"
                    self.set_step("mount_drive", "running", "izin dikirim, mounting...")
                if self.cancel_event.is_set():
                    proc.kill()
                    raise Cancelled("Dibatalkan saat mount Drive")
                if time.time() > deadline:
                    proc.kill()
                    raise RuntimeError(f"Mount Drive habis waktu ({DRIVEMOUNT_DEADLINE_SEC // 60} menit)")
            proc.wait(timeout=30)
        finally:
            self.oauth_url = None
            if self.status == "need_oauth":
                self.status = "running"
        text = "\n".join(transcript)
        mounted = proc.returncode == 0 and ("Mounted at" in text or "already mounted" in text.lower())
        if (not mounted) and ("Credentials propagated" in text) and ("mount failed" in text.lower()):
            self.log("[drivemount] Kredensial sudah terpropagasi pasca-timeout 120s; menjalankan 1x remount tanpa OAuth ulang...")
            retry_py = self.dir / "retry_mount.py"
            retry_py.write_text(
                "from google.colab import drive\ndrive.mount('/content/drive', force_remount=False, timeout_ms=300000)\n",
                encoding="utf-8",
            )
            rc2, out2 = run_colab(
                ["exec", "-s", self.session, "-f", str(retry_py), "--timeout", "120"],
                timeout=150,
                cancel_event=self.cancel_event,
            )
            self.log(f"[drivemount-retry] rc={rc2} {out2[-300:]}")
            mounted = rc2 == 0 and ("Mounted at" in out2 or "already mounted" in out2.lower())
            text = text + "\n" + out2
        if not mounted:
            raise RuntimeError(f"drivemount gagal (rc={proc.returncode}): {text[-400:]}")

    def _shutdown_colab(self) -> None:
        self.set_step("matikan_colab", "running")
        self.shutdown = colab_stop_all_verified(self.log)
        self.ccu_after = self.shutdown.get("balance")
        ok = self.shutdown.get("verified")
        self.set_step("matikan_colab", "done" if ok else "failed",
                      f"No active sessions | 0.00/hr | saldo {self.ccu_after}" if ok else "BELUM terverifikasi!")

    def _mastering(self) -> None:
        master = self.params.get("mastering") or DEFAULT_MASTER
        if master == "none":
            self.set_step("mastering", "skipped", "tanpa mastering")
            return
        self.set_step("mastering", "running")
        t = time.time()
        preset_slug = slugify(self.render_info.get("preset") or "preset")
        dst = self.out_dir / f"{self.basename}_{preset_slug}_{master}_128k.mp3"
        ff = master_audio.find_ffmpeg()
        src_for_master = self.master_src
        mst_info = master_audio.apply_mastering(src_for_master, dst, master, ff, return_info=True)
        self.outputs["master_mp3"] = dst.name
        try:
            m_raw = master_audio.measure_audio_metrics(src_for_master, ff)
            m_mst = master_audio.measure_audio_metrics(dst, ff)
            loud = master_audio.measure_loudness(dst, ff)
            gates = master_audio.evaluate_master_gates(m_mst, loud)
            b_raw = m_raw["bands"]["body_80_220Hz"]["rms_db"]
            b_mst = m_mst["bands"]["body_80_220Hz"]["rms_db"]
            s_raw = m_raw["bands"]["sib_5k_9kHz"]["peak_db"]
            s_mst = m_mst["bands"]["sib_5k_9kHz"]["peak_db"]
            self.metrics["mastering"] = {
                "profile": master,
                "two_pass_used": bool(mst_info.get("two_pass_used")),
                "duration_sec": m_mst["duration_sec"],
                "bytes": m_mst["bytes"],
                "flat_factor": m_mst["overall"]["flat_factor"],
                "peak_db": m_mst["overall"]["peak_db"],
                "integrated_lufs": loud.get("integrated_lufs"),
                "true_peak_dbtp": loud.get("true_peak_dbtp"),
                "lra_lu": loud.get("lra_lu"),
                "gates_passed": gates["passed"],
                "gate_failures": gates["failures"],
                "body_delta_db": round(b_mst - b_raw, 2) if (b_raw is not None and b_mst is not None) else None,
                "sib_peak_delta_db": round(s_mst - s_raw, 2) if (s_raw is not None and s_mst is not None) else None,
            }
        except Exception as exc:  # noqa: BLE001
            self.log(f"Metrik mastering gagal dihitung: {exc}")
        self.set_step("mastering", "done", f"{dst.name} ({time.time() - t:.1f}s)")
        self.log(f"Mastering selesai: {dst.name}")


class JobManager:
    def __init__(self, warm_session: WarmSessionManager | None = None) -> None:
        self.current: Job | None = None
        self.warm_session = warm_session
        self._lock = threading.Lock()

    def start(self, params: dict, dry_run: bool) -> Job:
        with self._lock:
            if self.current and self.current.status in ("queued", "running", "need_oauth"):
                raise RuntimeError("Masih ada job berjalan. Tunggu selesai atau batalkan.")
            job = Job(params, dry_run, warm_session=self.warm_session)
            self.current = job
            threading.Thread(target=job.run, name=f"job-{job.id}", daemon=True).start()
            return job

    def history(self, limit: int = 30) -> list[dict]:
        items = []
        if JOBS_DIR.exists():
            for d in sorted(JOBS_DIR.iterdir(), reverse=True)[:limit]:
                sf = d / "state.json"
                if sf.exists():
                    try:
                        s = load_json(sf)
                        s.pop("logs", None)
                        items.append(s)
                    except Exception:  # noqa: BLE001
                        pass
        return items


class WarmSessionManager:
    """Manages a guarded 60-minute persistent Colab worker session (15m idle + 60m hard cap)."""

    def __init__(
        self,
        idle_timeout_sec: int = IDLE_TIMEOUT_SEC,
        hard_limit_sec: int = HARD_SESSION_LIMIT_SEC,
    ) -> None:
        self.idle_timeout_sec = int(idle_timeout_sec)
        self.hard_limit_sec = int(hard_limit_sec)
        self.active = False
        self.state = "idle"
        self.session: str | None = None
        self.model_key: str | None = None
        self.model_identity: str | None = None
        self.model_identities: dict[str, str] = {}
        self.vm_cached_keys: set[str] = set()
        self.worker_ready = False
        self.job_busy = False
        self.oauth_url: str | None = None
        self.oauth_event = threading.Event()
        self.started_ts: float | None = None
        self.last_activity_ts: float | None = None
        self.jobs_completed = 0
        self.ccu_before: float | None = None
        self.ccu_after: float | None = None
        self.shutdown_info: dict[str, Any] = {}
        self.last_stop_reason: str | None = None
        self.error: str | None = None
        self._lock = threading.Lock()
        self._stop_watchdog = threading.Event()
        self._watchdog_thread: threading.Thread | None = None

    def check_guards(self, now_ts: float | None = None) -> str | None:
        """Return guard reason ('hard_limit' or 'idle_timeout') if limits exceeded, else None."""
        if not self.active or self.started_ts is None:
            return None
        now = time.time() if now_ts is None else float(now_ts)
        if (now - self.started_ts) >= self.hard_limit_sec:
            return "hard_limit"
        if self.last_activity_ts is not None and (now - self.last_activity_ts) >= self.idle_timeout_sec:
            return "idle_timeout"
        return None

    def should_auto_stop(self, now_ts: float | None = None) -> str | None:
        """Enforce hard_limit always, but never kill an actively rendering job for idle_timeout."""
        reason = self.check_guards(now_ts=now_ts)
        if reason == "idle_timeout" and self.job_busy:
            return None
        return reason

    def set_idle_timeout(self, idle_timeout_sec: int) -> int:
        with self._lock:
            clamped = max(300, min(self.hard_limit_sec, int(idle_timeout_sec)))
            self.idle_timeout_sec = clamped
            return clamped

    def mark_busy(self, busy: bool) -> None:
        with self._lock:
            self.job_busy = bool(busy)
            if self.active:
                self.state = "busy" if self.job_busy else "ready"
            self.last_activity_ts = time.time()

    def is_key_cached(self, cache_key: str) -> bool:
        with self._lock:
            return bool(self.active and self.worker_ready and cache_key in self.vm_cached_keys)

    def register_ready(
        self,
        session: str,
        model_key: str,
        model_identity: str,
        ccu_before: float | None = None,
        idle_timeout_sec: int | None = None,
    ) -> None:
        now = time.time()
        with self._lock:
            self._stop_watchdog.set()
            stop_evt = threading.Event()
            self._stop_watchdog = stop_evt
            self.session = session
            self.model_key = model_key
            self.model_identity = model_identity
            self.model_identities = {model_key: model_identity}
            self.vm_cached_keys.clear()
            self.ccu_before = ccu_before
            self.ccu_after = None
            if idle_timeout_sec is not None:
                self.idle_timeout_sec = max(300, min(self.hard_limit_sec, int(idle_timeout_sec)))
            self.started_ts = now
            self.last_activity_ts = now
            self.jobs_completed = 0
            self.job_busy = False
            self.active = True
            self.worker_ready = True
            self.state = "ready"
            self.oauth_url = None
            self.shutdown_info = {}
            self.last_stop_reason = None
            self.error = None
        self._ensure_watchdog_started(stop_evt)

    def record_job_completion(
        self,
        model_key: str,
        model_identity: str | None,
        cache_keys: list[str],
    ) -> None:
        with self._lock:
            self.jobs_completed += 1
            self.model_key = model_key
            if model_identity:
                self.model_identity = model_identity
                self.model_identities[model_key] = model_identity
            self.vm_cached_keys.update(k for k in cache_keys if k)
            self.job_busy = False
            if self.active:
                self.state = "ready"
            self.last_activity_ts = time.time()

    def _ensure_watchdog_started(self, stop_evt: threading.Event) -> None:
        def _watch() -> None:
            while not stop_evt.wait(5.0):
                reason = self.should_auto_stop()
                if reason:
                    self.stop(reason=reason, force_colab_stop=True)
                    return

        t = threading.Thread(target=_watch, name="warm-session-watchdog", daemon=True)
        self._watchdog_thread = t
        t.start()

    def touch_activity(self, now_ts: float | None = None) -> None:
        with self._lock:
            self.last_activity_ts = time.time() if now_ts is None else float(now_ts)

    def status(self, now_ts: float | None = None) -> dict[str, Any]:
        with self._lock:
            now = time.time() if now_ts is None else float(now_ts)
            idle_rem = None
            sess_rem = None
            if self.active and self.started_ts is not None:
                sess_rem = max(0.0, round(self.hard_limit_sec - (now - self.started_ts), 1))
                base_idle = self.last_activity_ts or self.started_ts
                idle_rem = max(0.0, round(self.idle_timeout_sec - (now - base_idle), 1))
            return {
                "active": self.active,
                "state": self.state,
                "session": self.session,
                "model_key": self.model_key,
                "model_identity": self.model_identity,
                "worker_ready": self.worker_ready,
                "job_busy": self.job_busy,
                "cached_chunks_count": len(self.vm_cached_keys),
                "oauth_url": self.oauth_url if self.state == "need_oauth" else None,
                "idle_remaining_sec": idle_rem,
                "session_remaining_sec": sess_rem,
                "idle_timeout_sec": self.idle_timeout_sec,
                "hard_limit_sec": self.hard_limit_sec,
                "jobs_completed": self.jobs_completed,
                "ccu_before": self.ccu_before,
                "ccu_after": self.ccu_after,
                "error": self.error,
                "last_stop_reason": self.last_stop_reason,
                "shutdown_verified": bool(self.shutdown_info.get("verified")) if self.shutdown_info else None,
            }

    def stop(self, reason: str = "manual", force_colab_stop: bool = False) -> dict[str, Any]:
        with self._lock:
            self._stop_watchdog.set()
            was_active = self.active or force_colab_stop
            self.state = f"stopping:{reason}"
        res = colab_stop_all_verified() if was_active else colab_status()
        with self._lock:
            self.active = False
            self.worker_ready = False
            self.job_busy = False
            self.session = None
            self.model_key = None
            self.model_identity = None
            self.model_identities.clear()
            self.vm_cached_keys.clear()
            self.oauth_url = None
            self.state = "idle"
            self.ccu_after = res.get("balance")
            self.shutdown_info = res
            self.last_stop_reason = reason
        return res
