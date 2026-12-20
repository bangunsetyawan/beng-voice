"""Persistent chunk-level audio cache, manifest seed store & seam continuity evaluator (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = "v1"
_SHA256_MEMO: dict[tuple[str, int, int], str] = {}

PRESET_KEY_FIELDS = (
    "exaggeration",
    "cfg_weight",
    "temperature",
    "speed",
    "pitch_semitone",
    "pause_clause_sec",
    "pause_colon_sec",
    "pause_sentence_sec",
    "pause_exclamation_sec",
    "pause_question_sec",
    "pause_paragraph_sec",
)


def file_sha256(path: Path | str) -> str:
    """Compute SHA-256 hex digest of a file (cached by path, mtime_ns, size)."""
    p = Path(path)
    st = p.stat()
    memo_key = (str(p.resolve()), st.st_mtime_ns, st.st_size)
    cached = _SHA256_MEMO.get(memo_key)
    if cached:
        return cached
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            buf = f.read(1 << 20)
            if not buf:
                break
            h.update(buf)
    digest = h.hexdigest()
    _SHA256_MEMO[memo_key] = digest
    return digest


def chunk_slot_id(tts_text: str, punct_type: str, style_override: str | None = None) -> str:
    """Content-based identifier for a chunk (independent of position/index) used to store manifest seeds."""
    payload = json.dumps(
        {"tts_text": tts_text, "punct_type": punct_type, "style_override": style_override or ""},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def compute_chunk_cache_key(
    tts_text: str,
    punct_type: str,
    effective_preset: dict[str, Any],
    ref_sha256: str,
    model_identity: str,
    chunk_seed: int,
    style_override: str | None = None,
    explicit_pause_sec: float | None = None,
    is_last_chunk_of_sec: bool = False,
    is_final_global_chunk: bool = False,
    q_boost: float = 0.14,
    e_boost: float = 0.16,
    exag_used: float | None = None,
) -> str:
    """Compute deterministic SHA-256 cache key covering text, punct, full effective preset, ref hash, model, and manifest seed."""
    preset_norm = {
        k: round(float(effective_preset[k]), 4)
        for k in PRESET_KEY_FIELDS
        if k in effective_preset and effective_preset[k] is not None
    }
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "tts_text": tts_text,
        "punct_type": str(punct_type),
        "style_override": style_override or "",
        "explicit_pause_sec": round(float(explicit_pause_sec), 3) if explicit_pause_sec is not None else None,
        "is_last_chunk_of_sec": bool(is_last_chunk_of_sec),
        "is_final_global_chunk": bool(is_final_global_chunk),
        "preset": preset_norm,
        "exag_used": round(float(exag_used), 4) if exag_used is not None else None,
        "q_boost": round(float(q_boost), 4),
        "e_boost": round(float(e_boost), 4),
        "ref_sha256": str(ref_sha256),
        "model_identity": str(model_identity),
        "chunk_seed": int(chunk_seed),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def evaluate_seam_jump(
    chunk_meta: dict[str, Any],
    neighbor_meta: dict[str, Any],
    max_pitch_st: float = 2.5,
    max_rms_db: float = 3.5,
) -> dict[str, Any]:
    """Evaluate pitch (p50 semitone) and loudness (RMS dB) continuity between adjacent chunks."""
    p_a = chunk_meta.get("p50_hz")
    p_b = neighbor_meta.get("p50_hz")
    r_a = chunk_meta.get("rms_db")
    r_b = neighbor_meta.get("rms_db")

    pitch_delta_st: float | None = None
    rms_delta_db: float | None = None
    reasons: list[str] = []

    if p_a is not None and p_b is not None and float(p_a) > 0 and float(p_b) > 0:
        pitch_delta_st = round(abs(12.0 * math.log2(float(p_a) / float(p_b))), 2)
        if pitch_delta_st > max_pitch_st:
            reasons.append(f"pitch_jump:{pitch_delta_st}st>{max_pitch_st}st")

    if r_a is not None and r_b is not None:
        rms_delta_db = round(abs(float(r_a) - float(r_b)), 2)
        if rms_delta_db > max_rms_db:
            reasons.append(f"rms_jump:{rms_delta_db}dB>{max_rms_db}dB")

    return {
        "jump": len(reasons) > 0,
        "pitch_delta_st": pitch_delta_st,
        "rms_delta_db": rms_delta_db,
        "reasons": reasons,
    }


class ChunkCacheStore:
    """Disk-backed persistent chunk cache and manifest seed manager."""

    def __init__(self, cache_dir: Path | str) -> None:
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dir / "manifest.json"

    def wav_path(self, key: str) -> Path:
        return self.dir / f"{key}.wav"

    def meta_path(self, key: str) -> Path:
        return self.dir / f"{key}.json"

    def has(self, key: str) -> bool:
        wp = self.wav_path(key)
        mp = self.meta_path(key)
        return wp.is_file() and wp.stat().st_size > 44 and mp.is_file()

    def get_meta(self, key: str) -> dict[str, Any] | None:
        mp = self.meta_path(key)
        if not mp.is_file():
            return None
        try:
            return json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def put_bytes(self, key: str, wav_bytes: bytes, meta: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        wtmp = self.wav_path(key).with_suffix(".wav.tmp")
        wtmp.write_bytes(wav_bytes)
        wtmp.replace(self.wav_path(key))
        mtmp = self.meta_path(key).with_suffix(".json.tmp")
        mtmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        mtmp.replace(self.meta_path(key))

    def load_manifest(self) -> dict[str, Any]:
        if not self.manifest_path.is_file():
            return {"schema": CACHE_SCHEMA_VERSION, "seeds": {}, "last_keys": []}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            data.setdefault("seeds", {})
            data.setdefault("last_keys", [])
            return data
        except (OSError, json.JSONDecodeError):
            return {"schema": CACHE_SCHEMA_VERSION, "seeds": {}, "last_keys": []}

    def save_manifest(self, data: dict[str, Any]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.manifest_path)

    def get_or_init_seed(self, slot_id: str, default_seed: int, persist: bool = False) -> int:
        man = self.load_manifest()
        seeds = man["seeds"]
        if slot_id in seeds:
            return int(seeds[slot_id])
        if persist:
            seeds[slot_id] = int(default_seed)
            self.save_manifest(man)
        return int(default_seed)

    def bump_seed(self, slot_id: str, default_seed: int) -> int:
        man = self.load_manifest()
        cur = int(man["seeds"].get(slot_id, default_seed))
        nxt = (cur + 17) & 0x7FFFFFFF
        man["seeds"][slot_id] = nxt
        self.save_manifest(man)
        return nxt
