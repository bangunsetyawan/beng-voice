"""Persistent Colab GPU worker for beng-voice (load Chatterbox + Whisper ONCE, serve queued jobs).

Features:
- Loads ChatterboxTTS + explicit T3 safetensors checkpoint (no silent fallback) + Whisper large-v3-turbo ONCE.
- Polls /content/worker_queue/pending/*.json atomically, writes chunk WAVs immediately to /content/chunk_cache/.
- Supports partial render (chunk cache hit = 0s GPU) + seam pitch/RMS jump detection & nearest-neighbor re-render.
- Exports editing-ready raw WAV (no loudnorm) + fast 128k MP3 + detailed JSON report per job.
- Enforces hard guards: idle timeout (default 15m) and max session uptime (default 59m).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import difflib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any

for _cand_dir in (str(Path(__file__).resolve().parent), "/content"):
    if _cand_dir not in sys.path:
        sys.path.insert(0, _cand_dir)

import chunk_cache as cc  # noqa: E402
import infer_v2  # noqa: E402
import text_normalizer as tn  # noqa: E402
from text_normalizer import (  # noqa: E402
    build_eval_alias_map,
    resolve_chunk_pause,
    resolve_style_preset,
    split_script_chunks,
)

WIB = _dt.timezone(_dt.timedelta(hours=7))
POLL_INTERVAL_SEC = 0.15
IDLE_STATE_WRITE_INTERVAL_SEC = 2.0
QUEUE_ROOT = Path("/content/worker_queue")
PENDING_DIR = QUEUE_ROOT / "pending"
DONE_DIR = QUEUE_ROOT / "done"
FAILED_DIR = QUEUE_ROOT / "failed"
OUT_ROOT = Path("/content/out_worker")
CACHE_DIR = Path("/content/chunk_cache")
STATE_PATH = Path("/content/worker_state.json")
STARTUP_TIMING_PATH = Path("/content/worker_startup_timing.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
ETALING_PATH = Path("/content/etaling_lexicon.json")
DRIVE_TESTS_DIR = Path("/content/drive/MyDrive/beng-voice/tests")


def resolve_requested_model_path(job: dict[str, Any], current_model_path: Path) -> Path | None:
    """Return validated model Path if job requests a different T3 checkpoint than currently loaded."""
    raw = str(job.get("model_path") or "").strip()
    if not raw:
        return None
    req = infer_v2.validate_model_path({"model_path": raw})
    if str(req) == str(current_model_path):
        return None
    return req


def now_wib() -> str:
    return _dt.datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S WIB")


def write_json_atomic(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def collect_gpu_info() -> dict[str, Any]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
        return {"raw": out}
    except Exception as exc:  # noqa: BLE001
        return {"raw": f"error:{exc}"}


def collect_egress_info() -> dict[str, Any]:
    try:
        with urllib.request.urlopen("https://ipinfo.io/json", timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return {
            "city": data.get("city"),
            "region": data.get("region"),
            "country": data.get("country"),
            "org": data.get("org"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


def export_fast_mp3(wav_path: Path, mp3_path: Path) -> int:
    """Fast 128k MP3 export without loudnorm for quick listening (raw WAV stays untouched for editing)."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-ar", "48000", "-ac", "1", "-b:a", "128k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def aggregate_overall_pitch_from_chunks(chunk_metas: list[dict[str, Any]], total_dur_sec: float) -> dict[str, Any]:
    """Pure-stdlib pitch aggregation from cached/new chunk stats (avoids redundant full-audio librosa.pyin)."""
    p50_vals = [float(c["p50_hz"]) for c in chunk_metas if c.get("p50_hz") is not None and float(c["p50_hz"]) > 0]
    if not p50_vals:
        return {
            "duration_sec": round(float(total_dur_sec), 2),
            "p10_hz": None,
            "p50_hz": None,
            "p90_hz": None,
            "range_semitone": 0.0,
        }
    p10_vals = [float(c["p10_hz"]) for c in chunk_metas if c.get("p10_hz") is not None and float(c["p10_hz"]) > 0] or p50_vals
    p90_vals = [float(c["p90_hz"]) for c in chunk_metas if c.get("p90_hz") is not None and float(c["p90_hz"]) > 0] or p50_vals
    p10 = round(float(statistics.median(p10_vals)), 2)
    p50 = round(float(statistics.median(p50_vals)), 2)
    p90 = round(float(statistics.median(p90_vals)), 2)
    st = round(float(12.0 * math.log2(p90 / p10)), 2) if p10 > 0 and p90 >= p10 else 0.0
    return {
        "duration_sec": round(float(total_dur_sec), 2),
        "p10_hz": p10,
        "p50_hz": p50,
        "p90_hz": p90,
        "range_semitone": st,
    }


def aggregate_section_metrics_from_chunks(
    chunk_reports: list[dict[str, Any]],
    total_sec_dur_sec: float,
    alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pure-stdlib section metrics built strictly from cached + newly evaluated chunk metadata."""
    ref_text = " ".join((c.get("tts_text") or "").strip() for c in chunk_reports if (c.get("tts_text") or "").strip())
    asr_text = " ".join((c.get("asr_text") or "").strip() for c in chunk_reports if (c.get("asr_text") or "").strip())
    ref_n = infer_v2.eval_norm(ref_text, alias_map)
    hyp_n = infer_v2.eval_norm(asr_text, alias_map)
    w_sim = round(infer_v2.word_similarity(ref_n, hyp_n), 4)
    c_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
    dur = max(float(total_sec_dur_sec), 0.01)
    wpm = round((len(ref_n.split()) / dur) * 60.0, 1)
    pitch = aggregate_overall_pitch_from_chunks(chunk_reports, total_sec_dur_sec)
    return {
        "duration_sec": pitch["duration_sec"],
        "wpm": wpm,
        "word_similarity": w_sim,
        "char_similarity": c_sim,
        "pitch": pitch,
        "asr_text": asr_text,
        "metrics_source": "chunk_cache_aggregate",
    }


def synth_one_chunk(
    model: Any,
    whisper: Any,
    sr: int,
    ch: dict[str, Any],
    active_preset: dict[str, Any],
    chunk_ref: Path,
    use_rb: bool,
    closing_mult: float,
    is_final_global_chunk: bool,
    chunk_seed_base: int,
    alias_map: dict[str, str],
    tag: str,
    running_p50_history: list[float] | None = None,
    pitch_guard_enabled: bool = False,
    pitch_guard_max_st: float = infer_v2.DEFAULT_PITCH_GUARD_MAX_ST,
    pitch_guard_max_retries: int = infer_v2.DEFAULT_PITCH_GUARD_MAX_RETRIES,
) -> tuple[Any, dict[str, Any], dict[str, float]]:
    """Synthesize a single chunk with adaptive retry schedule and return (audio_arr, chunk_meta, timing)."""
    import numpy as np

    t_synth = 0.0
    t_asr = 0.0

    base_exag = float(active_preset["exaggeration"])
    base_cfg = float(active_preset["cfg_weight"])
    base_temp = float(active_preset["temperature"])
    base_speed = float(active_preset["speed"])
    base_pitch_st = float(active_preset.get("pitch_semitone", 0.0))

    punct_type = ch.get("punct_type", "period")
    exag_boost_clause = 0.03 if punct_type == "clause" else 0.0
    exag = min(0.95, max(0.20, base_exag + float(ch.get("exag_delta", 0.0)) + exag_boost_clause))
    target_wpm = round(115.0 * base_speed, 1)
    max_wpm = round(infer_v2.DEFAULT_MAX_WPM_AT_1X * base_speed, 1)
    ref_word_count = len(infer_v2.eval_norm(ch["tts_text"], alias_map).split())

    retry_schedule = infer_v2.build_retry_schedule(base_temp, base_cfg)

    best_arr = None
    best_ev = None
    best_attempt = 1
    best_seed = chunk_seed_base
    best_params_used = retry_schedule[0]
    dsp_method = "identity"
    attempts_paid = 0

    for att, (try_temp, try_cfg, raw_spd_mult) in enumerate(retry_schedule):
        attempts_paid = att + 1
        seed = (int(chunk_seed_base) + att * 101) & 0x7FFFFFFF
        speed = base_speed * raw_spd_mult * (closing_mult if is_final_global_chunk else 1.0)

        ts0 = time.monotonic()
        raw_arr = infer_v2.synth_raw(model, ch["tts_text"], str(chunk_ref), exag, try_cfg, try_temp, seed)
        proc_arr, cand_dsp = infer_v2.apply_prosody_arr(raw_arr, sr, speed, base_pitch_st, use_rb, f"{tag}_a{att}")
        proc_arr = infer_v2.trim_chunk_edges(proc_arr, sr)
        t_synth += time.monotonic() - ts0

        ta0 = time.monotonic()
        ev = infer_v2.evaluate_chunk_candidate(
            whisper,
            proc_arr,
            sr,
            ch["tts_text"],
            max_wpm=max_wpm,
            measure_pitch=False,
            alias_map=alias_map,
        )
        t_asr += time.monotonic() - ta0

        pacing_score = -abs(ev["wpm"] - target_wpm) if ref_word_count >= 6 else 0.0
        cand_key = (
            1 if ev["is_clean"] else 0,
            ev["word_similarity"],
            ev["char_similarity"],
            pacing_score,
            -ev["max_internal_gap_sec"],
        )
        best_key = (
            (-1, -1.0, -1.0, -999.0, -99.0)
            if best_ev is None
            else (
                1 if best_ev["is_clean"] else 0,
                best_ev["word_similarity"],
                best_ev["char_similarity"],
                -abs(best_ev["wpm"] - target_wpm) if ref_word_count >= 6 else 0.0,
                -best_ev["max_internal_gap_sec"],
            )
        )
        if cand_key > best_key:
            best_arr = proc_arr
            best_ev = ev
            best_attempt = att + 1
            best_seed = seed
            best_params_used = (try_temp, try_cfg, round(speed, 4))
            dsp_method = cand_dsp

        if infer_v2.should_accept_chunk_candidate(ev, ref_word_count):
            break

    assert best_arr is not None and best_ev is not None
    tp0 = time.monotonic()
    best_ev["pitch"] = infer_v2.measure_pitch_arr(best_arr, sr)
    init_p50 = best_ev["pitch"]["p50_hz"]
    hist = running_p50_history if running_p50_history is not None else []
    pg_init = infer_v2.evaluate_pitch_guard(init_p50, hist, pitch_guard_max_st)
    pg_best = pg_init
    pitch_retries_used = 0
    t_pitch = time.monotonic() - tp0

    if pitch_guard_enabled and pg_init["triggered"] and pitch_guard_max_retries > 0:
        def _pg_rank(ev_item: dict[str, Any], pg_item: dict[str, Any]) -> tuple:
            asr_ok = 1 if (ev_item.get("is_clean") and float(ev_item.get("word_similarity", 0.0)) >= infer_v2.NEEDS_REVIEW_WORD_THRESHOLD) else 0
            in_band = 1 if not pg_item["triggered"] else 0
            neg_dev = -abs(pg_item["delta_st"]) if pg_item["delta_st"] is not None else -99.0
            return (asr_ok, in_band, neg_dev, float(ev_item.get("word_similarity", 0.0)), float(ev_item.get("char_similarity", 0.0)))

        best_pg_rank = _pg_rank(best_ev, pg_best)
        for p_att in range(1, int(pitch_guard_max_retries) + 1):
            pitch_retries_used += 1
            attempts_paid += 1
            p_seed = (int(chunk_seed_base) + (10 + p_att) * 101) & 0x7FFFFFFF
            p_temp = max(0.42, round(base_temp - 0.02 * p_att, 3))
            p_cfg = min(0.78, round(base_cfg + 0.03 * p_att, 3))
            p_speed = base_speed * (closing_mult if is_final_global_chunk else 1.0)
            ts0 = time.monotonic()
            raw_arr = infer_v2.synth_raw(model, ch["tts_text"], str(chunk_ref), exag, p_cfg, p_temp, p_seed)
            proc_arr, cand_dsp = infer_v2.apply_prosody_arr(raw_arr, sr, p_speed, base_pitch_st, use_rb, f"{tag}_pg{p_att}")
            proc_arr = infer_v2.trim_chunk_edges(proc_arr, sr)
            t_synth += time.monotonic() - ts0
            ta0 = time.monotonic()
            cand_ev = infer_v2.evaluate_chunk_candidate(
                whisper,
                proc_arr,
                sr,
                ch["tts_text"],
                max_wpm=max_wpm,
                measure_pitch=True,
                alias_map=alias_map,
            )
            t_asr += time.monotonic() - ta0
            pg_cand = infer_v2.evaluate_pitch_guard(cand_ev["pitch"]["p50_hz"], hist, pitch_guard_max_st)
            cand_pg_rank = _pg_rank(cand_ev, pg_cand)
            if cand_pg_rank > best_pg_rank:
                best_arr = proc_arr
                best_ev = cand_ev
                best_attempt = attempts_paid
                best_seed = p_seed
                best_params_used = (p_temp, p_cfg, round(p_speed, 4))
                dsp_method = cand_dsp
                pg_best = pg_cand
                best_pg_rank = cand_pg_rank
            if infer_v2.should_accept_chunk_candidate(cand_ev, ref_word_count) and not pg_cand["triggered"]:
                break

    rms_val = float(np.sqrt(np.mean(best_arr * best_arr))) if len(best_arr) else 0.0
    rms_db = round(float(20.0 * np.log10(max(rms_val, 1e-8))), 2)
    if best_ev["word_similarity"] < infer_v2.NEEDS_REVIEW_WORD_THRESHOLD:
        best_ev["hallucination_flags"].append(f"low_word_sim:{best_ev['word_similarity']:.4f}")
        best_ev["is_clean"] = False
    needs_review = (not best_ev["is_clean"]) or (best_ev["word_similarity"] < infer_v2.NEEDS_REVIEW_WORD_THRESHOLD)

    pitch_guard_info = {
        "enabled": bool(pitch_guard_enabled),
        "initial_p50_hz": init_p50,
        "running_median_hz": pg_init["running_median_hz"],
        "initial_delta_st": pg_init["delta_st"],
        "triggered": bool(pitch_guard_enabled and pg_init["triggered"]),
        "retries_used": pitch_retries_used,
        "resolved": bool((not pg_best["triggered"]) if (pitch_guard_enabled and pg_init["triggered"]) else True),
        "final_p50_hz": best_ev["pitch"]["p50_hz"],
        "final_delta_st": pg_best["delta_st"],
        "max_dev_st": float(pitch_guard_max_st),
    }

    meta = {
        "punct_type": punct_type,
        "explicit_pause_sec": ch.get("explicit_pause_sec"),
        "style_override": ch.get("style_override"),
        "ref_used": str(active_preset.get("ref", "")),
        "seed_used": best_seed,
        "chunk_seed_base": int(chunk_seed_base),
        "tts_text": ch["tts_text"],
        "asr_text": best_ev["asr_text"],
        "attempt_used": best_attempt,
        "attempts_paid": attempts_paid,
        "pitch_retries_used": pitch_retries_used,
        "pitch_guard": pitch_guard_info,
        "needs_review": needs_review,
        "exag_used": round(exag, 3),
        "temp_used": round(best_params_used[0], 3),
        "cfg_used": round(best_params_used[1], 3),
        "speed_used": best_params_used[2],
        "pitch_st": base_pitch_st,
        "max_internal_gap_sec": best_ev["max_internal_gap_sec"],
        "dsp_method": dsp_method,
        "word_similarity": best_ev["word_similarity"],
        "char_similarity": best_ev["char_similarity"],
        "wpm": best_ev["wpm"],
        "target_wpm": target_wpm,
        "max_wpm": max_wpm,
        "duration_sec": best_ev["pitch"]["duration_sec"],
        "p10_hz": best_ev["pitch"]["p10_hz"],
        "p50_hz": best_ev["pitch"]["p50_hz"],
        "p90_hz": best_ev["pitch"]["p90_hz"],
        "range_semitone": best_ev["pitch"]["range_semitone"],
        "rms_db": rms_db,
        "hallucination_flags": list(best_ev["hallucination_flags"]),
        "tempo_warnings": list(best_ev.get("tempo_warnings") or []),
    }
    return best_arr, meta, {"synth_sec": t_synth, "asr_sec": t_asr, "pitch_sec": t_pitch}


def process_render_job(
    job: dict[str, Any],
    model: Any,
    whisper: Any,
    sr: int,
    use_rb: bool,
    model_identity: str,
    cache_store: cc.ChunkCacheStore,
    gpu_info: dict[str, Any],
    egress_info: dict[str, Any],
    update_state_cb: Any,
) -> dict[str, Any]:
    import librosa
    import numpy as np
    import soundfile as sf

    t_job0 = time.monotonic()
    wall_start_ts = time.time()
    worker_queue_wait_sec = (
        round(max(0.0, wall_start_ts - float(job["enqueued_ts"])), 3)
        if job.get("enqueued_ts") is not None
        else None
    )
    job_id = str(job["job_id"])
    basename = str(job.get("output_basename") or job.get("job_name") or job_id)
    presets_cfg = job.get("presets_cfg") or json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    preset_name = str(job["preset"])
    preset = presets_cfg["presets"][preset_name]
    sections: list[str] = list(job["sections"])
    closing_mult = float(presets_cfg.get("closing_sentence_speed_mult", 0.95))
    seed_base = int(job.get("seed_base", 1500))
    partial = bool(job.get("partial", True))
    force_full = bool(job.get("force_full", False))
    force_rerender_keys = set(job.get("force_rerender_keys") or [])
    manifest_seeds: dict[str, int] = {str(k): int(v) for k, v in (job.get("manifest_seeds") or {}).items()}
    copy_to_drive = bool(job.get("copy_to_drive", False))
    q_boost = float(job.get("q_boost", 0.14))
    e_boost = float(job.get("e_boost", 0.16))
    pitch_guard_enabled = bool(job.get("pitch_guard_enabled", False))
    pitch_guard_max_st = float(job.get("pitch_guard_max_st", infer_v2.DEFAULT_PITCH_GUARD_MAX_ST))
    pitch_guard_max_retries = int(job.get("pitch_guard_max_retries", infer_v2.DEFAULT_PITCH_GUARD_MAX_RETRIES))

    lex_path = LEXICON_PATH
    if isinstance(job.get("lexicon_cfg"), dict):
        write_json_atomic(LEXICON_PATH, job["lexicon_cfg"])
    if isinstance(job.get("etaling_cfg"), dict):
        write_json_atomic(ETALING_PATH, job["etaling_cfg"])
    tn._ETALING_CACHE.clear()
    alias_map = build_eval_alias_map(lex_path)

    job_out_dir = OUT_ROOT / job_id
    chunks_out_dir = job_out_dir / "chunks"
    chunks_out_dir.mkdir(parents=True, exist_ok=True)

    # Plan all chunks across sections first
    t_plan0 = time.monotonic()
    planned: list[dict[str, Any]] = []
    for s_idx, sec_text in enumerate(sections):
        chunks = split_script_chunks(sec_text, str(lex_path), preset=preset)
        is_last_section = s_idx == len(sections) - 1
        for c_idx, ch in enumerate(chunks):
            is_last_chunk_of_sec = c_idx == len(chunks) - 1
            is_final_global_chunk = is_last_section and is_last_chunk_of_sec
            style_ovr = ch.get("style_override")
            active_preset = resolve_style_preset(preset, style_ovr)
            chunk_ref = infer_v2.resolve_ref_path(active_preset)
            ref_sha = cc.file_sha256(chunk_ref)
            punct_type = ch.get("punct_type", "period")
            exag_boost_clause = 0.03 if punct_type == "clause" else 0.0
            exag_used = min(0.95, max(0.20, float(active_preset["exaggeration"]) + float(ch.get("exag_delta", 0.0)) + exag_boost_clause))
            slot_id = cc.chunk_slot_id(ch["tts_text"], punct_type, style_ovr)
            default_seed = infer_v2.stable_chunk_seed(seed_base, ch["tts_text"], punct_type, style_ovr, 0)
            chunk_seed = manifest_seeds.get(slot_id, cache_store.get_or_init_seed(slot_id, default_seed, persist=True))
            cache_key = cc.compute_chunk_cache_key(
                tts_text=ch["tts_text"],
                punct_type=punct_type,
                effective_preset=active_preset,
                ref_sha256=ref_sha,
                model_identity=model_identity,
                chunk_seed=chunk_seed,
                style_override=style_ovr,
                explicit_pause_sec=ch.get("explicit_pause_sec"),
                is_last_chunk_of_sec=is_last_chunk_of_sec,
                is_final_global_chunk=is_final_global_chunk,
                q_boost=q_boost,
                e_boost=e_boost,
                exag_used=exag_used,
            )
            pause_sec = resolve_chunk_pause(ch, active_preset, is_last_chunk_of_sec, is_final_global_chunk)
            planned.append({
                "global_idx": len(planned),
                "s_idx": s_idx,
                "c_idx": c_idx,
                "is_last_chunk_of_sec": is_last_chunk_of_sec,
                "is_final_global_chunk": is_final_global_chunk,
                "ch": ch,
                "active_preset": active_preset,
                "chunk_ref": chunk_ref,
                "slot_id": slot_id,
                "chunk_seed": chunk_seed,
                "cache_key": cache_key,
                "pause_sec": pause_sec,
            })

    total_plan_cache_sec = time.monotonic() - t_plan0
    total_synth_sec = 0.0
    total_asr_sec = 0.0
    total_pitch_io_sec = 0.0
    cache_hits = 0
    cache_misses = 0
    results: list[dict[str, Any]] = []
    running_p50_history: list[float] = []

    for item in planned:
        ck = item["cache_key"]
        use_cache = partial and (not force_full) and (ck not in force_rerender_keys) and cache_store.has(ck)
        if use_cache:
            tc0 = time.monotonic()
            wav_arr, file_sr = sf.read(str(cache_store.wav_path(ck)), dtype="float32")
            if wav_arr.ndim > 1:
                wav_arr = wav_arr.mean(axis=1).astype(np.float32)
            if int(file_sr) != sr:
                wav_arr = librosa.resample(wav_arr, orig_sr=int(file_sr), target_sr=sr).astype(np.float32)
            meta = dict(cache_store.get_meta(ck) or {})
            meta["from_cache"] = True
            meta["cache_key"] = ck
            meta["slot_id"] = item["slot_id"]
            meta["chunk_index"] = item["c_idx"] + 1
            meta["pause_after_sec"] = item["pause_sec"]
            cache_hits += 1
            total_plan_cache_sec += time.monotonic() - tc0
        else:
            wav_arr, meta, tm = synth_one_chunk(
                model=model,
                whisper=whisper,
                sr=sr,
                ch=item["ch"],
                active_preset=item["active_preset"],
                chunk_ref=item["chunk_ref"],
                use_rb=use_rb,
                closing_mult=closing_mult,
                is_final_global_chunk=item["is_final_global_chunk"],
                chunk_seed_base=item["chunk_seed"],
                alias_map=alias_map,
                tag=f"{job_id}_s{item['s_idx']}_c{item['c_idx']}",
                running_p50_history=running_p50_history,
                pitch_guard_enabled=pitch_guard_enabled,
                pitch_guard_max_st=pitch_guard_max_st,
                pitch_guard_max_retries=pitch_guard_max_retries,
            )
            total_synth_sec += tm["synth_sec"]
            total_asr_sec += tm["asr_sec"]
            total_pitch_io_sec += tm["pitch_sec"]
            meta["from_cache"] = False
            meta["cache_key"] = ck
            meta["slot_id"] = item["slot_id"]
            meta["chunk_index"] = item["c_idx"] + 1
            meta["pause_after_sec"] = item["pause_sec"]
            # Write chunk WAV immediately to persistent cache and job chunks dir
            tw0 = time.monotonic()
            tmp_wav = chunks_out_dir / f"s{item['s_idx']+1}_c{item['c_idx']+1}_{ck[:10]}.wav"
            sf.write(str(tmp_wav), wav_arr, sr)
            cache_store.put_bytes(ck, tmp_wav.read_bytes(), meta)
            total_pitch_io_sec += time.monotonic() - tw0
            cache_misses += 1

        if meta.get("p50_hz") is not None and float(meta["p50_hz"]) > 0:
            running_p50_history.append(float(meta["p50_hz"]))
        results.append({"item": item, "arr": wav_arr, "meta": meta})
        update_state_cb(
            current_job=job_id,
            chunks_done=len(results),
            chunks_total=len(planned),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
        )

    # Seam continuity check for partial render (when both new and cached chunks exist)
    t_seam0 = time.monotonic()
    t_seam_neighbor = 0.0
    seam_checks: list[dict[str, Any]] = []
    neighbor_rerendered: list[int] = []
    if partial and cache_hits > 0 and cache_misses > 0:
        rerender_indices: set[int] = set()
        for idx, res in enumerate(results):
            if res["meta"]["from_cache"]:
                continue
            for n_idx in (idx - 1, idx + 1):
                if 0 <= n_idx < len(results) and results[n_idx]["meta"]["from_cache"]:
                    chk = cc.evaluate_seam_jump(res["meta"], results[n_idx]["meta"])
                    seam_checks.append({
                        "new_global_idx": idx,
                        "neighbor_global_idx": n_idx,
                        **chk,
                    })
                    if chk["jump"]:
                        rerender_indices.add(n_idx)

        for n_idx in sorted(rerender_indices):
            n_item = results[n_idx]["item"]
            bumped_seed = (int(n_item["chunk_seed"]) + 31) & 0x7FFFFFFF
            wav_arr, meta, tm = synth_one_chunk(
                model=model,
                whisper=whisper,
                sr=sr,
                ch=n_item["ch"],
                active_preset=n_item["active_preset"],
                chunk_ref=n_item["chunk_ref"],
                use_rb=use_rb,
                closing_mult=closing_mult,
                is_final_global_chunk=n_item["is_final_global_chunk"],
                chunk_seed_base=bumped_seed,
                alias_map=alias_map,
                tag=f"{job_id}_seam_n{n_idx}",
            )
            total_synth_sec += tm["synth_sec"]
            total_asr_sec += tm["asr_sec"]
            total_pitch_io_sec += tm["pitch_sec"]
            t_seam_neighbor += tm["synth_sec"] + tm["asr_sec"] + tm["pitch_sec"]
            meta["from_cache"] = False
            meta["seam_neighbor_rerender"] = True
            meta["cache_key"] = n_item["cache_key"]
            meta["slot_id"] = n_item["slot_id"]
            meta["chunk_index"] = n_item["c_idx"] + 1
            meta["pause_after_sec"] = n_item["pause_sec"]
            results[n_idx]["arr"] = wav_arr
            results[n_idx]["meta"] = meta
            neighbor_rerendered.append(n_idx)
    seam_check_sec = round(max(0.0, (time.monotonic() - t_seam0) - t_seam_neighbor), 3)

    # Assemble sections and full audio
    t_concat0 = time.monotonic()
    is_partial_reuse = bool(partial and (not force_full) and cache_hits > 0)
    skip_full_eval = bool(job.get("skip_full_eval", is_partial_reuse))
    pause_rng = np.random.default_rng(seed_base)
    all_audio_parts: list[Any] = []
    sections_report: list[dict[str, Any]] = []
    total_attempts_paid = 0
    total_retries_paid = 0
    total_hallucination_flags = 0
    needs_review_chunks: list[dict[str, Any]] = []

    by_sec: dict[int, list[dict[str, Any]]] = {}
    for res in results:
        by_sec.setdefault(res["item"]["s_idx"], []).append(res)

    for s_idx, sec_text in enumerate(sections):
        sec_res_list = by_sec.get(s_idx, [])
        sec_parts: list[Any] = []
        chunk_reports: list[dict[str, Any]] = []
        for res in sec_res_list:
            item = res["item"]
            meta = res["meta"]
            arr = res["arr"]
            pause_sec = item["pause_sec"]
            sec_parts.append(arr)
            all_audio_parts.append(arr)
            if pause_sec > 0:
                gap = infer_v2.make_pause_buffer(pause_sec, sr, pause_rng)
                if not item["is_last_chunk_of_sec"]:
                    sec_parts.append(gap)
                all_audio_parts.append(gap)

            if not meta.get("from_cache"):
                total_attempts_paid += int(meta.get("attempts_paid", 1))
                total_retries_paid += max(0, int(meta.get("attempts_paid", 1)) - 1)
            total_hallucination_flags += len(meta.get("hallucination_flags") or [])
            if meta.get("needs_review"):
                needs_review_chunks.append({
                    "s": s_idx + 1,
                    "c": item["c_idx"] + 1,
                    "tts": meta["tts_text"],
                    "asr": meta.get("asr_text", ""),
                    "word": meta.get("word_similarity", 0.0),
                    "flags": list(meta.get("hallucination_flags") or []),
                })
            chunk_reports.append(meta)

        sec_arr = np.concatenate(sec_parts) if sec_parts else np.zeros(sr, dtype=np.float32)
        sec_dur_sec = float(len(sec_arr) / sr)
        if skip_full_eval:
            sec_ev = aggregate_section_metrics_from_chunks(chunk_reports, sec_dur_sec, alias_map=alias_map)
        else:
            sec_ev = infer_v2.evaluate_chunk_candidate(
                whisper,
                sec_arr,
                sr,
                " ".join(c["tts_text"] for c in chunk_reports),
                max_wpm=999.0,
                measure_pitch=True,
                alias_map=alias_map,
            )
            sec_ev["metrics_source"] = "full_section_asr_pyin"
        sections_report.append({
            "section": s_idx + 1,
            "raw_text": sec_text,
            "duration_sec": sec_ev["pitch"]["duration_sec"],
            "wpm": sec_ev["wpm"],
            "word_similarity": sec_ev["word_similarity"],
            "char_similarity": sec_ev["char_similarity"],
            "pitch": sec_ev["pitch"],
            "asr_text": sec_ev["asr_text"],
            "metrics_source": sec_ev["metrics_source"],
            "chunks": chunk_reports,
        })

    full_arr = np.concatenate(all_audio_parts) if all_audio_parts else np.zeros(sr, dtype=np.float32)
    full_dur_sec = float(len(full_arr) / sr)
    all_chunk_metas = [c for s in sections_report for c in s["chunks"]]
    if skip_full_eval:
        full_pitch = aggregate_overall_pitch_from_chunks(all_chunk_metas, full_dur_sec)
    elif len(sections_report) == 1:
        full_pitch = dict(sections_report[0]["pitch"], duration_sec=round(full_dur_sec, 2))
    else:
        full_pitch = infer_v2.measure_pitch_arr(full_arr, sr)
    total_dur = full_pitch["duration_sec"]
    clean_words_text = re.sub(
        r"\[jeda:\s*[0-9]+(?:\.[0-9]+)?\s*\]|\[/?(?:tenang|narator|tegas|pelan)\]",
        " ",
        " ".join(sections),
        flags=re.IGNORECASE,
    )
    total_words = len(infer_v2.eval_norm(clean_words_text, alias_map).split())
    overall_wpm = round((total_words / total_dur) * 60.0, 1) if total_dur else 0.0
    mean_chunk_w = round(float(np.mean([c["word_similarity"] for c in all_chunk_metas])), 4) if all_chunk_metas else 1.0
    mean_chunk_c = round(float(np.mean([c["char_similarity"] for c in all_chunk_metas])), 4) if all_chunk_metas else 1.0
    mean_sec_w = round(float(np.mean([s["word_similarity"] for s in sections_report])), 4) if sections_report else 1.0
    mean_sec_c = round(float(np.mean([s["char_similarity"] for s in sections_report])), 4) if sections_report else 1.0

    file_prefix = f"{basename}_{preset_name}"
    wav_path = job_out_dir / f"{file_prefix}_raw.wav"
    mp3_path = job_out_dir / f"{file_prefix}_128k.mp3"
    report_path = job_out_dir / f"{file_prefix}_report.json"

    sf.write(str(wav_path), full_arr, sr)
    mp3_bytes = export_fast_mp3(wav_path, mp3_path)
    concat_export_sec = round(time.monotonic() - t_concat0, 3)

    drive_copy_sec = 0.0
    if copy_to_drive and DRIVE_TESTS_DIR.parent.exists():
        td0 = time.monotonic()
        DRIVE_TESTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(mp3_path, DRIVE_TESTS_DIR / mp3_path.name)
        drive_copy_sec = round(time.monotonic() - td0, 3)

    total_job_sec = round(time.monotonic() - t_job0, 3)
    plan_cache_r = round(total_plan_cache_sec, 3)
    synth_r = round(total_synth_sec, 3)
    asr_r = round(total_asr_sec, 3)
    pitch_io_r = round(total_pitch_io_sec, 3)
    named_sum = plan_cache_r + synth_r + asr_r + pitch_io_r + seam_check_sec + concat_export_sec + drive_copy_sec
    unaccounted_sec = round(max(0.0, total_job_sec - named_sum), 3)
    report = {
        "job_id": job_id,
        "job_name": basename,
        "preset": preset_name,
        "preset_params": preset,
        "model_identity": model_identity,
        "rubberband_used": use_rb,
        "gpu_info": gpu_info,
        "egress_info": egress_info,
        "partial_mode": partial and (not force_full),
        "full_audio_eval_skipped": skip_full_eval,
        "worker_poll_interval_sec": POLL_INTERVAL_SEC,
        "cache_hits": cache_hits,
        "cache_misses": cache_misses,
        "seam_checks": seam_checks,
        "neighbor_rerendered": neighbor_rerendered,
        "total_duration_sec": total_dur,
        "elapsed_sec": total_job_sec,
        "total_words": total_words,
        "overall_wpm": overall_wpm,
        "overall_pitch": full_pitch,
        "mean_chunk_word_similarity": mean_chunk_w,
        "mean_chunk_char_similarity": mean_chunk_c,
        "mean_section_word_similarity": mean_sec_w,
        "mean_section_char_similarity": mean_sec_c,
        "total_retries": total_retries_paid,
        "total_retries_paid": total_retries_paid,
        "total_attempts_paid": total_attempts_paid,
        "total_hallucination_flags": total_hallucination_flags,
        "needs_review_count": len(needs_review_chunks),
        "needs_review_chunks": needs_review_chunks,
        "outputs": {
            "raw_wav": str(wav_path),
            "fast_mp3": str(mp3_path),
            "report_json": str(report_path),
            "fast_mp3_bytes": mp3_bytes,
        },
        "timing_breakdown_sec": {
            "worker_queue_wait_sec": worker_queue_wait_sec,
            "plan_and_cache_load_sec": plan_cache_r,
            "chunk_synth_sec": synth_r,
            "asr_eval_sec": asr_r,
            "chunk_pitch_cache_write_sec": pitch_io_r,
            "seam_check_sec": seam_check_sec,
            "concat_export_sec": concat_export_sec,
            "drive_copy_sec": drive_copy_sec,
            "unaccounted_sec": unaccounted_sec,
            "total_job_sec": total_job_sec,
        },
        "worker_started_ts": round(wall_start_ts, 3),
        "worker_finished_ts": round(time.time(), 3),
        "finished_at_wib": now_wib(),
        "sections": sections_report,
    }
    write_json_atomic(report_path, report)
    if copy_to_drive and DRIVE_TESTS_DIR.parent.exists():
        shutil.copy2(report_path, DRIVE_TESTS_DIR / report_path.name)
    return report


def process_audition_4preset(
    job: dict[str, Any],
    model: Any,
    whisper: Any,
    sr: int,
    use_rb: bool,
    model_identity: str,
    gpu_info: dict[str, Any],
    egress_info: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    t0 = time.monotonic()
    job_id = str(job["job_id"])
    sentence = str(job["text"])
    preset_names: list[str] = list(job["presets"])
    presets_cfg = job.get("presets_cfg") or json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    alias_map = build_eval_alias_map(LEXICON_PATH)
    job_out_dir = OUT_ROOT / job_id
    job_out_dir.mkdir(parents=True, exist_ok=True)

    gap = np.zeros(int(1.5 * sr), dtype=np.float32)
    combined: list[Any] = []
    entries: list[dict[str, Any]] = []

    for idx, pname in enumerate(preset_names):
        preset = presets_cfg["presets"][pname]
        chunks = split_script_chunks(sentence, str(LEXICON_PATH), preset=preset)
        ch = chunks[0]
        ref_path = infer_v2.resolve_ref_path(preset)
        arr, meta, tm = synth_one_chunk(
            model=model,
            whisper=whisper,
            sr=sr,
            ch=ch,
            active_preset=preset,
            chunk_ref=ref_path,
            use_rb=use_rb,
            closing_mult=1.0,
            is_final_global_chunk=False,
            chunk_seed_base=4200 + idx * 50,
            alias_map=alias_map,
            tag=f"aud4_{pname}",
        )
        p_wav = job_out_dir / f"aud4_{pname}_raw.wav"
        p_mp3 = job_out_dir / f"aud4_{pname}_128k.mp3"
        sf.write(str(p_wav), arr, sr)
        export_fast_mp3(p_wav, p_mp3)
        combined.append(arr)
        if idx + 1 < len(preset_names):
            combined.append(gap)
        entries.append({
            "preset": pname,
            "label": preset.get("label", pname),
            "ref": preset.get("ref"),
            "speed": preset.get("speed"),
            "pitch_semitone": preset.get("pitch_semitone"),
            "exaggeration": preset.get("exaggeration"),
            "cfg_weight": preset.get("cfg_weight"),
            "wav_file": str(p_wav),
            "mp3_file": str(p_mp3),
            "synth_sec": round(tm["synth_sec"], 3),
            "asr_sec": round(tm["asr_sec"], 3),
            **meta,
        })

    comb_wav = job_out_dir / "audisi_4preset_sederhana_raw.wav"
    comb_mp3 = job_out_dir / "audisi_4preset_sederhana_128k.mp3"
    rep_path = job_out_dir / "audisi_4preset_sederhana_report.json"
    sf.write(str(comb_wav), np.concatenate(combined), sr)
    export_fast_mp3(comb_wav, comb_mp3)

    report = {
        "job_id": job_id,
        "text": sentence,
        "model_identity": model_identity,
        "gpu_info": gpu_info,
        "egress_info": egress_info,
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "outputs": {
            "raw_wav": str(comb_wav),
            "fast_mp3": str(comb_mp3),
            "report_json": str(rep_path),
        },
        "presets": entries,
    }
    write_json_atomic(rep_path, report)
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Persistent Colab worker for beng-voice")
    ap.add_argument("--model-path", required=True, help="Explicit path to T3 .safetensors in Drive")
    ap.add_argument("--idle-timeout", type=int, default=900, help="Idle timeout in seconds (default 15m)")
    ap.add_argument("--hard-limit", type=int, default=3540, help="Max worker uptime in seconds (default 59m)")
    args = ap.parse_args()

    for d in (PENDING_DIR, DONE_DIR, FAILED_DIR, OUT_ROOT, CACHE_DIR, infer_v2.OUT_DIR):
        d.mkdir(parents=True, exist_ok=True)

    t_start = time.monotonic()
    startup: dict[str, Any] = {
        "worker_start_wib": now_wib(),
        "model_path": args.model_path,
        "idle_timeout_sec": args.idle_timeout,
        "hard_limit_sec": args.hard_limit,
    }

    model_path = infer_v2.validate_model_path({"model_path": args.model_path})
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint tidak ditemukan: {model_path}")
    model_identity = f"{model_path.name}:{model_path.stat().st_size}"

    gpu_info = collect_gpu_info()
    egress_info = collect_egress_info()
    startup["gpu_info"] = gpu_info
    startup["egress_info"] = egress_info

    idle_timeout_sec = int(args.idle_timeout)

    def _write_state(status: str, **extra: Any) -> None:
        now_m = time.monotonic()
        payload = {
            "status": status,
            "pid": os.getpid(),
            "model_identity": model_identity,
            "gpu_info": gpu_info,
            "egress_info": egress_info,
            "uptime_sec": round(now_m - t_start, 1),
            "hard_limit_sec": args.hard_limit,
            "idle_timeout_sec": idle_timeout_sec,
            "updated_at_wib": now_wib(),
            **extra,
        }
        write_json_atomic(STATE_PATH, payload)

    _write_state("LOADING_MODELS")

    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel
    from safetensors.torch import load_file

    t_cb0 = time.monotonic()
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = int(model.sr)
    startup["chatterbox_load_sec"] = round(time.monotonic() - t_cb0, 3)

    t_v40 = time.monotonic()
    st_dict = load_file(str(model_path), device="cuda")
    ckpt_info = infer_v2.load_t3_checkpoint_checked(model.t3, st_dict, model_path.name)
    model.t3.eval()
    startup["v4_load_sec"] = round(time.monotonic() - t_v40, 3)
    startup["ckpt_info"] = {"keys_loaded": ckpt_info["keys_loaded"], "missing": len(ckpt_info["missing_keys"])}

    t_wh0 = time.monotonic()
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    startup["whisper_load_sec"] = round(time.monotonic() - t_wh0, 3)

    use_rb = infer_v2.has_rubberband()
    startup["rubberband_used"] = use_rb
    startup["worker_ready_wib"] = now_wib()
    startup["total_worker_init_sec"] = round(time.monotonic() - t_start, 3)
    write_json_atomic(STARTUP_TIMING_PATH, startup)

    cache_store = cc.ChunkCacheStore(CACHE_DIR)
    jobs_completed = 0
    last_activity = time.monotonic()
    last_idle_state_write = time.monotonic()
    print(f"WORKER_READY model={model_identity} init_sec={startup['total_worker_init_sec']}", flush=True)
    _write_state("READY", jobs_completed=jobs_completed, idle_sec=0.0)

    while True:
        now_m = time.monotonic()
        uptime = now_m - t_start
        idle = now_m - last_activity
        if uptime >= args.hard_limit:
            print(f"WORKER_AUTO_STOP reason=HARD_LIMIT uptime={uptime:.1f}s", flush=True)
            _write_state("STOPPED_HARD_LIMIT", jobs_completed=jobs_completed, idle_sec=round(idle, 1))
            break
        if idle >= idle_timeout_sec:
            print(f"WORKER_AUTO_STOP reason=IDLE_TIMEOUT idle={idle:.1f}s", flush=True)
            _write_state("STOPPED_IDLE_TIMEOUT", jobs_completed=jobs_completed, idle_sec=round(idle, 1))
            break

        pending_files = sorted(PENDING_DIR.glob("*.json"))
        if not pending_files:
            if (now_m - last_idle_state_write) >= IDLE_STATE_WRITE_INTERVAL_SEC:
                _write_state("READY", jobs_completed=jobs_completed, idle_sec=round(idle, 1))
                last_idle_state_write = now_m
            time.sleep(POLL_INTERVAL_SEC)
            continue

        jf = pending_files[0]
        try:
            job = json.loads(jf.read_text(encoding="utf-8"))
        except Exception as exc:  # noqa: BLE001
            shutil.move(str(jf), str(FAILED_DIR / jf.name))
            print(f"JOB_READ_ERROR {jf.name}: {exc}", flush=True)
            continue

        mode = str(job.get("mode") or "render")
        job_id = str(job.get("job_id") or jf.stem)
        if mode == "stop":
            shutil.move(str(jf), str(DONE_DIR / jf.name))
            print(f"WORKER_STOP_REQUESTED jobs_completed={jobs_completed}", flush=True)
            _write_state("STOPPED", jobs_completed=jobs_completed, idle_sec=0.0)
            break

        if job.get("idle_timeout_sec") is not None:
            idle_timeout_sec = max(300, min(int(args.hard_limit), int(job["idle_timeout_sec"])))

        _write_state("BUSY", current_job=job_id, jobs_completed=jobs_completed, idle_sec=0.0)
        try:
            if mode == "render":
                swap_path = resolve_requested_model_path(job, model_path)
                if swap_path is not None:
                    if not swap_path.exists():
                        raise FileNotFoundError(f"Model checkpoint tidak ditemukan: {swap_path}")
                    _write_state(
                        "SWAPPING_MODEL",
                        current_job=job_id,
                        target_model=swap_path.name,
                        jobs_completed=jobs_completed,
                        idle_sec=0.0,
                    )
                    import torch

                    t_sw0 = time.monotonic()
                    st_dict = load_file(str(swap_path), device="cpu")
                    ckpt_info = infer_v2.load_t3_checkpoint_checked(model.t3, st_dict, swap_path.name)
                    model.t3.eval()
                    del st_dict
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    model_path = swap_path
                    model_identity = f"{model_path.name}:{model_path.stat().st_size}"
                    print(
                        f"MODEL_SWAPPED model={model_identity} keys={ckpt_info['keys_loaded']} "
                        f"sec={time.monotonic() - t_sw0:.2f}",
                        flush=True,
                    )
                    _write_state("BUSY", current_job=job_id, jobs_completed=jobs_completed, idle_sec=0.0)
                rep = process_render_job(
                    job=job,
                    model=model,
                    whisper=whisper,
                    sr=sr,
                    use_rb=use_rb,
                    model_identity=model_identity,
                    cache_store=cache_store,
                    gpu_info=gpu_info,
                    egress_info=egress_info,
                    update_state_cb=lambda **kw: _write_state("BUSY", jobs_completed=jobs_completed, **kw),
                )
            elif mode == "audition_4preset":
                rep = process_audition_4preset(
                    job=job,
                    model=model,
                    whisper=whisper,
                    sr=sr,
                    use_rb=use_rb,
                    model_identity=model_identity,
                    gpu_info=gpu_info,
                    egress_info=egress_info,
                )
            else:
                raise ValueError(f"Mode worker tidak dikenal: {mode}")

            done_meta = {
                "job_id": job_id,
                "mode": mode,
                "status": "DONE",
                "outputs": rep.get("outputs", {}),
                "finished_at_wib": now_wib(),
            }
            write_json_atomic(DONE_DIR / f"{job_id}.json", done_meta)
            jf.unlink(missing_ok=True)
            jobs_completed += 1
            last_activity = time.monotonic()
            print(f"JOB_DONE job_id={job_id} mode={mode}", flush=True)
        except Exception as exc:  # noqa: BLE001
            err_meta = {
                "job_id": job_id,
                "mode": mode,
                "status": "FAILED",
                "error": str(exc),
                "traceback": traceback.format_exc()[-2000:],
                "finished_at_wib": now_wib(),
            }
            write_json_atomic(FAILED_DIR / f"{job_id}.json", err_meta)
            jf.unlink(missing_ok=True)
            last_activity = time.monotonic()
            print(f"JOB_FAILED job_id={job_id}: {exc}", flush=True)

        _write_state("READY", jobs_completed=jobs_completed, idle_sec=0.0)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
