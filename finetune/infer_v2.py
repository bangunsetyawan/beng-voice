from __future__ import annotations

import difflib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import time
import zlib
from pathlib import Path
from typing import Any

try:
    import librosa
    import numpy as np
    import soundfile as sf
    import torch
    from safetensors.torch import load_file
except ImportError:  # Local Windows unit-test environment (stdlib only)
    librosa = None  # type: ignore[assignment]
    np = None  # type: ignore[assignment]
    sf = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    load_file = None  # type: ignore[assignment]

for _cand_dir in (str(Path(__file__).resolve().parent), "/content"):
    if _cand_dir not in sys.path:
        sys.path.insert(0, _cand_dir)
from text_normalizer import (  # noqa: E402
    build_eval_alias_map,
    resolve_chunk_pause,
    resolve_style_preset,
    split_script_chunks,
)

JOB_PATH = Path("/content/infer_job.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
REFS_DIR = Path("/content/refs")
OUT_DIR = Path("/content/out_infer_v2")
DRIVE_TESTS_DIR = Path("/content/drive/MyDrive/beng-voice/tests")

NEEDS_REVIEW_WORD_THRESHOLD = 0.95
DEFAULT_MAX_WPM_AT_1X = 160.0
DEFAULT_PITCH_GUARD_MAX_ST = 1.5
DEFAULT_PITCH_GUARD_MAX_RETRIES = 3

BANNED_HALLUCINATIONS = (
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "sampai jumpa",
    "jangan lupa subscribe",
    "subscribe",
)

SPOKEN_YEAR_MAP = {
    "dua ribu dua puluh enam": "2026",
    "duaribu duapuluh enam": "2026",
    "dua ribu dua puluh tujuh": "2027",
    "duaribu duapuluh tujuh": "2027",
    "dua ribu dua puluh delapan": "2028",
    "duaribu duapuluh delapan": "2028",
    "dua ribu dua puluh sembilan": "2029",
    "duaribu duapuluh sembilan": "2029",
    "dua ribu tiga puluh": "2030",
    "duaribu tigapuluh": "2030",
}


def validate_model_path(job: dict[str, Any]) -> Path:
    """Require explicit model_path in job config (no silent fallback to older checkpoints)."""
    raw = str(job.get("model_path") or "").strip()
    if not raw:
        raise ValueError("job['model_path'] wajib diisi secara eksplisit (tidak ada fallback diam-diam ke v2).")
    return Path(raw)


def load_t3_checkpoint_checked(t3_module: Any, state_dict: dict[str, Any], model_name: str) -> dict[str, Any]:
    """Load T3 weights strictly checking for missing keys so silent partial loads fail fast."""
    if not state_dict:
        raise RuntimeError(f"Checkpoint {model_name} kosong (0 kunci).")
    incompat = t3_module.load_state_dict(state_dict, strict=False)
    missing = list(getattr(incompat, "missing_keys", []) or [])
    unexpected = list(getattr(incompat, "unexpected_keys", []) or [])
    print(
        f"Loaded T3 checkpoint: file={model_name} keys={len(state_dict)} "
        f"missing={len(missing)} unexpected={len(unexpected)}",
        flush=True,
    )
    if missing:
        raise RuntimeError(
            f"Checkpoint {model_name} kehilangan {len(missing)} kunci T3: {missing[:10]}"
        )
    if unexpected:
        print(f"WARNING unexpected T3 keys ({len(unexpected)}): {unexpected[:10]}", flush=True)
    return {"file": model_name, "keys_loaded": len(state_dict), "missing_keys": missing, "unexpected_keys": unexpected}


def stable_chunk_seed(
    seed_base: int,
    tts_text: str,
    punct_type: str,
    style_ovr: str | None,
    attempt: int,
) -> int:
    """Deterministic content-based seed per chunk so inserting/reordering chunks does not shift seeds."""
    payload = f"{tts_text}|{punct_type}|{style_ovr or ''}".encode("utf-8")
    digest = zlib.crc32(payload) & 0x7FFFFFFF
    return (int(seed_base) + digest + int(attempt) * 101) & 0x7FFFFFFF


def detect_banned_hallucinations(ref_norm: str, hyp_norm: str) -> list[str]:
    """Flag banned hallucination phrases only when absent from the target script text."""
    flags: list[str] = []
    for bad in BANNED_HALLUCINATIONS:
        if bad in hyp_norm and bad not in ref_norm:
            flags.append(f"banned_phrase:{bad}")
    return flags


_ID_WORD_TO_DIGIT = {
    "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5,
    "enam": 6, "tujuh": 7, "delapan": 8, "sembilan": 9,
}
_SPOKEN_YEAR_RE = re.compile(
    r"\b(?:dua\s*ribu)\s+"
    r"(sepuluh|sebelas|"
    r"(?:satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)\s*belas|"
    r"(?:dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)\s*puluh(?:\s+(?:satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan))?|"
    r"satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)\b"
)


def _spoken_year_match_to_digit(m: re.Match) -> str:
    tail = re.sub(r"\s+", " ", m.group(1)).strip()
    if tail == "sepuluh":
        return "2010"
    if tail == "sebelas":
        return "2011"
    mb = re.match(r"^(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)\s*belas$", tail)
    if mb:
        return str(2010 + _ID_WORD_TO_DIGIT[mb.group(1)])
    mp = re.match(
        r"^(dua|tiga|empat|lima|enam|tujuh|delapan|sembilan)\s*puluh(?:\s+(satu|dua|tiga|empat|lima|enam|tujuh|delapan|sembilan))?$",
        tail,
    )
    if mp:
        val = 2000 + _ID_WORD_TO_DIGIT[mp.group(1)] * 10
        if mp.group(2):
            val += _ID_WORD_TO_DIGIT[mp.group(2)]
        return str(val)
    if tail in _ID_WORD_TO_DIGIT:
        return str(2000 + _ID_WORD_TO_DIGIT[tail])
    return m.group(0)


def eval_norm(text: str, alias_map: dict[str, str] | None = None) -> str:
    """Fair spelling-unified Indonesian normalizer for ASR scoring with lexicon alias awareness."""
    t = text.lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    t = t.replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 persen", t)
    for spoken, digit in SPOKEN_YEAR_MAP.items():
        t = re.sub(rf"\b{re.escape(spoken)}\b", digit, t)
    t = _SPOKEN_YEAR_RE.sub(_spoken_year_match_to_digit, t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if alias_map:
        for src in sorted(alias_map.keys(), key=len, reverse=True):
            dst = alias_map[src]
            t = re.sub(rf"\b{re.escape(src)}\b", dst, t)
    else:
        t = re.sub(r"\b(ey ai|ei ai|e i|e ai)\b", "ai", t)
    t = re.sub(r"\b(enggak|nggak|ngga|engga)\b", "enggak", t)
    t = re.sub(r"\b(gak|ga)\b", "gak", t)
    t = re.sub(r"\b(kayak|kaya)\b", "kayak", t)
    return re.sub(r"\s+", " ", t).strip()


def word_similarity(ref: str, hyp: str) -> float:
    r, h = ref.split(), hyp.split()
    if not r:
        return 1.0 if not h else 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if rw == hw else 1))
            prev = cur
    return max(0.0, 1.0 - (dp[-1] / len(r)))


def measure_pitch_arr(y: np.ndarray, sr: int) -> dict:
    dur = float(len(y) / sr)
    f0, _, _ = librosa.pyin(y, fmin=60.0, fmax=350.0, sr=sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) < 5:
        return {"duration_sec": round(dur, 2), "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
    p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
    st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {
        "duration_sec": round(dur, 2),
        "p10_hz": round(p10, 2),
        "p50_hz": round(p50, 2),
        "p90_hz": round(p90, 2),
        "range_semitone": round(st, 2),
    }


def has_rubberband() -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return "rubberband" in (p.stdout + p.stderr)


def apply_prosody_arr(arr: np.ndarray, sr: int, speed: float, pitch_st: float, use_rb: bool, tmp_tag: str) -> tuple[np.ndarray, str]:
    if abs(speed - 1.0) < 1e-3 and abs(pitch_st) < 1e-3:
        return arr, "identity"

    in_wp = OUT_DIR / f"_tmp_in_{tmp_tag}.wav"
    out_wp = OUT_DIR / f"_tmp_out_{tmp_tag}.wav"
    sf.write(str(in_wp), arr, sr)
    try:
        if use_rb:
            pitch_ratio = 2.0 ** (pitch_st / 12.0)
            flt = f"rubberband=pitch={pitch_ratio:.5f}:tempo={speed:.4f}:formant=preserved"
            subprocess.run(["ffmpeg", "-y", "-i", str(in_wp), "-af", flt, str(out_wp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            method = f"rubberband({flt})"
        elif abs(pitch_st) < 1e-3:
            flt = f"atempo={speed:.4f}"
            subprocess.run(["ffmpeg", "-y", "-i", str(in_wp), "-af", flt, str(out_wp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            method = f"ffmpeg({flt})"
        else:
            pitch_ratio = 2.0 ** (pitch_st / 12.0)
            atempo_val = speed / pitch_ratio
            flt = f"asetrate={sr * pitch_ratio:.2f},aresample={sr},atempo={atempo_val:.4f}"
            subprocess.run(["ffmpeg", "-y", "-i", str(in_wp), "-af", flt, str(out_wp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            method = f"asetrate({flt})"
        y_out, _ = librosa.load(str(out_wp), sr=sr, mono=True)
        return y_out.astype(np.float32), method
    finally:
        in_wp.unlink(missing_ok=True)
        out_wp.unlink(missing_ok=True)


def trim_chunk_edges(
    arr: np.ndarray,
    sr: int,
    rms_thresh: float = 1.2e-3,
    lead_sec: float = 0.05,
    tail_sec: float = 0.12,
    fade_in_ms: float = 12.0,
    fade_out_ms: float = 30.0,
) -> np.ndarray:
    """Trim dead leading and trailing silence, preserving clean natural fades."""
    if len(arr) < int(0.05 * sr):
        return arr
    win = max(1, int(0.01 * sr))
    hop = max(1, int(0.005 * sr))
    rms = librosa.feature.rms(y=arr, frame_length=win, hop_length=hop, center=False)[0]
    active = np.where(rms >= rms_thresh)[0]
    if len(active) == 0:
        return arr
    first_frame = int(active[0])
    last_frame = int(active[-1])
    start_sample = max(0, first_frame * hop - int(lead_sec * sr))
    end_sample = min(len(arr), last_frame * hop + win + int(tail_sec * sr))
    trimmed = arr[start_sample:end_sample].copy()

    fi_len = min(len(trimmed) // 4, int((fade_in_ms / 1000.0) * sr))
    if fi_len > 1:
        fi_curve = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fi_len, dtype=np.float32)))
        trimmed[:fi_len] *= fi_curve

    fo_len = min(len(trimmed) // 3, int((fade_out_ms / 1000.0) * sr))
    if fo_len > 1:
        fo_curve = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fo_len, dtype=np.float32)))
        trimmed[-fo_len:] *= fo_curve
    return trimmed


def measure_max_internal_gap(arr: np.ndarray, sr: int, rms_thresh: float = 2e-3) -> float:
    """Measure the longest internal silent gap (seconds) strictly within active speech bounds."""
    if len(arr) < int(0.06 * sr):
        return 0.0
    win = max(1, int(0.01 * sr))
    hop = max(1, int(0.005 * sr))
    rms = librosa.feature.rms(y=arr, frame_length=win, hop_length=hop, center=False)[0]
    active = np.where(rms >= rms_thresh)[0]
    if len(active) < 2:
        return 0.0
    inner_rms = rms[int(active[0]) : int(active[-1]) + 1]
    max_run = 0
    cur_run = 0
    for val in inner_rms:
        if val < rms_thresh:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    return round(float((max_run * hop) / sr), 3)


def make_pause_buffer(pause_sec: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Create a natural studio-air pause (~-72 dBFS smoothed room tone) instead of dead digital zero."""
    n = int(pause_sec * sr)
    if n <= 0:
        return np.zeros(0, dtype=np.float32)
    noise = rng.standard_normal(n).astype(np.float32)
    kernel = np.ones(5, dtype=np.float32) / 5.0
    if n >= 5:
        noise = np.convolve(noise, kernel, mode="same").astype(np.float32)
    rms = float(np.sqrt(np.mean(noise * noise))) if n else 1.0
    target_rms = 2.5e-4
    buf = noise * (target_rms / max(rms, 1e-8))
    fade = min(n // 2, int(0.010 * sr))
    if fade > 1:
        buf[:fade] *= np.linspace(0.0, 1.0, fade, dtype=np.float32)
        buf[-fade:] *= np.linspace(1.0, 0.0, fade, dtype=np.float32)
    return buf


def synth_raw(model, text: str, ref: str, exag: float, cfg: float, temp: float, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(text=text, audio_prompt_path=ref, exaggeration=exag, cfg_weight=cfg, temperature=temp)
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def classify_chunk_metrics(
    target_text: str,
    hyp_text: str,
    dur_sec: float,
    max_gap_sec: float,
    max_wpm: float = DEFAULT_MAX_WPM_AT_1X,
    alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Pure-stdlib candidate classifier: tempo above ceiling is a warning (not retry trigger) once word_sim passes."""
    ref_n, hyp_n = eval_norm(target_text, alias_map), eval_norm(hyp_text, alias_map)
    ref_words, hyp_words = ref_n.split(), hyp_n.split()

    char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
    w_sim = round(word_similarity(ref_n, hyp_n), 4)
    dur = max(float(dur_sec), 0.01)
    wpm = round((len(ref_words) / dur) * 60.0, 1) if dur > 0 else 0.0
    sec_per_word = dur / max(1, len(ref_words))

    has_comma_pause = any(p in target_text for p in (",", ":", ";"))
    gap_limit = 0.55 if has_comma_pause else 0.42

    hard_flags: list[str] = detect_banned_hallucinations(ref_n, hyp_n)
    if len(hyp_words) > len(ref_words) + 1:
        hard_flags.append(f"extra_words:{len(hyp_words)}>{len(ref_words)}+1")
    if len(hyp_words) < max(1, len(ref_words) - 2):
        hard_flags.append(f"clipped_words:{len(hyp_words)}<{max(1, len(ref_words)-2)}")
    if sec_per_word > 1.15:
        hard_flags.append(f"slow_or_babble:{sec_per_word:.2f}s_per_word")
    if max_gap_sec > gap_limit:
        hard_flags.append(f"internal_gap:{max_gap_sec:.2f}s")

    tempo_warnings: list[str] = []
    if len(ref_words) >= 6 and wpm > max_wpm:
        tempo_warnings.append(f"rushed_speech:{wpm}wpm>{max_wpm}")

    word_passed = w_sim >= NEEDS_REVIEW_WORD_THRESHOLD
    flags = list(hard_flags)
    if tempo_warnings and not word_passed:
        flags.extend(tempo_warnings)

    return {
        "asr_text": hyp_text,
        "char_similarity": char_sim,
        "word_similarity": w_sim,
        "wpm": wpm,
        "sec_per_word": round(sec_per_word, 3),
        "max_internal_gap_sec": max_gap_sec,
        "hallucination_flags": flags,
        "tempo_warnings": tempo_warnings,
        "is_clean": len(flags) == 0,
        "ref_word_count": len(ref_words),
    }


def should_accept_chunk_candidate(ev: dict[str, Any], ref_word_count: int | None = None) -> bool:
    """Accept chunk immediately when free of blocking flags and word/char accuracy meets threshold."""
    rwc = int(ev.get("ref_word_count", 0)) if ref_word_count is None else int(ref_word_count)
    return bool(
        ev.get("is_clean")
        and float(ev.get("word_similarity", 0.0)) >= NEEDS_REVIEW_WORD_THRESHOLD
        and (float(ev.get("char_similarity", 0.0)) >= 0.95 or rwc <= 3)
    )


def build_retry_schedule(base_temp: float, base_cfg: float) -> list[tuple[float, float, float]]:
    """Build 5-step Adaptive Consonant-Lock retry schedule without raising temp above low-temp presets."""
    if base_temp >= 0.56:
        return [
            (base_temp, base_cfg, 1.00),
            (max(0.55, base_temp - 0.06), min(0.75, base_cfg + 0.05), 1.00),
            (max(0.52, base_temp - 0.10), min(0.78, base_cfg + 0.08), 1.00),
            (max(0.56, base_temp - 0.04), min(0.74, base_cfg + 0.04), 0.98),
            (0.55, 0.72, 0.96),
        ]
    return [
        (base_temp, base_cfg, 1.00),
        (max(0.42, round(base_temp - 0.04, 3)), min(0.75, round(base_cfg + 0.05, 3)), 1.00),
        (max(0.40, round(base_temp - 0.08, 3)), min(0.78, round(base_cfg + 0.08, 3)), 1.00),
        (max(0.44, round(base_temp - 0.02, 3)), min(0.74, round(base_cfg + 0.04, 3)), 0.98),
        (max(0.42, round(base_temp - 0.05, 3)), 0.72, 0.96),
    ]


def evaluate_pitch_guard(
    p50_hz: float | None,
    running_p50_history: list[float],
    max_dev_st: float = DEFAULT_PITCH_GUARD_MAX_ST,
) -> dict[str, Any]:
    """Check whether a chunk's p50 deviates beyond +/- max_dev_st from running median of prior chunks."""
    valid_hist = [float(x) for x in running_p50_history if x is not None and float(x) > 0]
    if not valid_hist or p50_hz is None or float(p50_hz) <= 0:
        return {
            "checked": False,
            "triggered": False,
            "running_median_hz": round(float(statistics.median(valid_hist)), 2) if valid_hist else None,
            "delta_st": None,
            "max_dev_st": float(max_dev_st),
        }
    med_hz = float(statistics.median(valid_hist))
    delta_st = round(float(12.0 * math.log2(float(p50_hz) / med_hz)), 3)
    return {
        "checked": True,
        "triggered": abs(delta_st) > float(max_dev_st),
        "running_median_hz": round(med_hz, 2),
        "delta_st": delta_st,
        "max_dev_st": float(max_dev_st),
    }


def evaluate_chunk_candidate(
    whisper,
    arr: np.ndarray,
    src_sr: int,
    target_text: str,
    max_wpm: float = DEFAULT_MAX_WPM_AT_1X,
    measure_pitch: bool = False,
    alias_map: dict[str, str] | None = None,
) -> dict:
    audio_16k = librosa.resample(arr, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else arr
    audio_16k = audio_16k.astype(np.float32)
    segs, _ = whisper.transcribe(audio_16k, language="id", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs).strip()
    if measure_pitch:
        pitch = measure_pitch_arr(arr, src_sr)
    else:
        pitch = {"duration_sec": round(float(len(arr) / src_sr), 2), "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
    dur = pitch["duration_sec"] or 0.01
    max_gap = measure_max_internal_gap(arr, src_sr)
    res = classify_chunk_metrics(
        target_text=target_text,
        hyp_text=hyp,
        dur_sec=dur,
        max_gap_sec=max_gap,
        max_wpm=max_wpm,
        alias_map=alias_map,
    )
    res["pitch"] = pitch
    return res


def export_lufs14_mp3(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ac", "1", "-b:a", "128k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def resolve_ref_path(preset_cfg: dict) -> Path:
    cand = REFS_DIR / Path(preset_cfg["ref"]).name
    if not cand.exists():
        cand = Path("/content") / preset_cfg["ref"]
    if not cand.exists():
        raise FileNotFoundError(f"Reference audio not found: {cand}")
    return cand


def run_micro_calibration(model, whisper, sr: int, preset: dict, ref_path: Path, use_rb: bool) -> dict:
    """Empirically test AI spellings and 2027/2030 year smoothness before full script synthesis."""
    print("=== MICRO-CALIBRATION: AI & YEAR 2027/2030 ===", flush=True)
    exag = float(preset["exaggeration"])
    cfg = min(0.75, float(preset["cfg_weight"]) + 0.03)
    temp = max(0.55, float(preset["temperature"]) - 0.04)
    speed = float(preset["speed"])
    pitch_st = float(preset.get("pitch_semitone", 0.0))

    calib_audio_parts: list[np.ndarray] = []
    gap_calib = np.zeros(int(0.8 * sr), dtype=np.float32)

    # Test A: AI pronunciation ("É ai", "Éy Ai", "E ai")
    ai_candidates = ["É ai", "Éy Ai", "E ai"]
    ai_pref_rank = {"É ai": 3, "Éy Ai": 2, "E ai": 1}
    ai_results = []
    for idx, cand in enumerate(ai_candidates):
        txt = f"Gelombang otomatisasi dan {cand} mulai merombak dunia kerja."
        raw = synth_raw(model, txt, str(ref_path), exag, cfg, temp, seed=2100 + idx)
        proc, _ = apply_prosody_arr(raw, sr, speed, pitch_st, use_rb, f"cal_ai_{idx}")
        proc = trim_chunk_edges(proc, sr)
        ev = evaluate_chunk_candidate(whisper, proc, sr, txt)
        hyp_words = eval_norm(ev["asr_text"]).split()
        has_ai = "ai" in hyp_words
        ai_results.append({
            "candidate": cand,
            "tts_text": txt,
            "asr_text": ev["asr_text"],
            "has_ai_token": has_ai,
            "word_similarity": ev["word_similarity"],
            "char_similarity": ev["char_similarity"],
            "max_internal_gap_sec": ev["max_internal_gap_sec"],
            "is_clean": ev["is_clean"],
            "hallucination_flags": ev["hallucination_flags"],
        })
        calib_audio_parts.extend([proc, gap_calib])
        print(
            f"  CAL_AI[{cand}] has_ai={has_ai} word={ev['word_similarity']:.4f} "
            f"gap={ev['max_internal_gap_sec']}s asr='{ev['asr_text']}'",
            flush=True,
        )

    ai_winner = max(
        ai_results,
        key=lambda r: (
            1 if r["is_clean"] else 0,
            1 if r["has_ai_token"] else 0,
            r["word_similarity"],
            r["char_similarity"],
            -r["max_internal_gap_sec"],
            ai_pref_rank[r["candidate"]],
        ),
    )

    # Test B: Year 2027/2030 smoothness (spaced vs joined vs digits)
    year_variants = [
        ("spaced", "dua ribu dua puluh tujuh", "dua ribu tiga puluh"),
        ("joined", "duaribu duapuluh tujuh", "duaribu tigapuluh"),
        ("digits", "2027", "2030"),
    ]
    year_results = []
    for idx, (mode, y27, y30) in enumerate(year_variants):
        txt = f"Memasuki tahun {y27} hingga {y30}, aturan main berubah cepat."
        raw = synth_raw(model, txt, str(ref_path), exag, cfg, temp, seed=2200 + idx)
        proc, _ = apply_prosody_arr(raw, sr, speed, pitch_st, use_rb, f"cal_yr_{mode}")
        proc = trim_chunk_edges(proc, sr)
        ev = evaluate_chunk_candidate(whisper, proc, sr, txt)
        year_results.append({
            "mode": mode,
            "y27": y27,
            "y30": y30,
            "tts_text": txt,
            "asr_text": ev["asr_text"],
            "word_similarity": ev["word_similarity"],
            "char_similarity": ev["char_similarity"],
            "max_internal_gap_sec": ev["max_internal_gap_sec"],
            "duration_sec": ev["pitch"]["duration_sec"],
            "is_clean": ev["is_clean"],
            "hallucination_flags": ev["hallucination_flags"],
        })
        calib_audio_parts.append(proc)
        if idx + 1 < len(year_variants):
            calib_audio_parts.append(gap_calib)
        print(
            f"  CAL_YEAR[{mode}] word={ev['word_similarity']:.4f} gap={ev['max_internal_gap_sec']}s "
            f"dur={ev['pitch']['duration_sec']}s asr='{ev['asr_text']}'",
            flush=True,
        )

    year_winner = max(
        year_results,
        key=lambda r: (
            1 if r["is_clean"] else 0,
            1 if r["word_similarity"] >= 0.999 else 0,
            r["word_similarity"],
            -r["max_internal_gap_sec"],
            r["char_similarity"],
        ),
    )

    calib_wav = OUT_DIR / "kalibrasi_ai_tahun.wav"
    calib_mp3 = OUT_DIR / "kalibrasi_ai_tahun_128k.mp3"
    sf.write(str(calib_wav), np.concatenate(calib_audio_parts), sr)
    export_lufs14_mp3(calib_wav, calib_mp3)

    override_word_map: dict[str, str] = {"AI": ai_winner["candidate"]}
    if year_winner["mode"] == "joined":
        override_word_map.update({
            "2026": "duaribu duapuluh enam",
            "2027": "duaribu duapuluh tujuh",
            "2028": "duaribu duapuluh delapan",
            "2029": "duaribu duapuluh sembilan",
            "2030": "duaribu tigapuluh",
        })
    elif year_winner["mode"] == "digits":
        override_word_map.update({
            "2026": "2026",
            "2027": "2027",
            "2028": "2028",
            "2029": "2029",
            "2030": "2030",
        })
    else:
        override_word_map.update({
            "2026": "dua ribu dua puluh enam",
            "2027": "dua ribu dua puluh tujuh",
            "2028": "dua ribu dua puluh delapan",
            "2029": "dua ribu dua puluh sembilan",
            "2030": "dua ribu tiga puluh",
        })

    print(
        f"  >> CALIBRATION WINNERS: AI='{ai_winner['candidate']}' | YEAR_MODE='{year_winner['mode']}' "
        f"(gap={year_winner['max_internal_gap_sec']}s)",
        flush=True,
    )
    return {
        "calibration_mp3": calib_mp3.name,
        "ai_tests": ai_results,
        "ai_winner": ai_winner["candidate"],
        "year_tests": year_results,
        "year_winner_mode": year_winner["mode"],
        "override_word_map": override_word_map,
    }


def synthesize_script(
    model,
    whisper,
    sr: int,
    sections: list[str],
    preset_name: str,
    presets_cfg: dict,
    use_rb: bool,
    override_word_map: dict[str, str] | None = None,
    seed_base: int = 1500,
    tag_prefix: str = "main",
    alias_map: dict[str, str] | None = None,
    lexicon_path: Path | str | None = None,
    etaling_path: Path | str | None = None,
    pitch_guard_enabled: bool = False,
    pitch_guard_max_st: float = DEFAULT_PITCH_GUARD_MAX_ST,
    pitch_guard_max_retries: int = DEFAULT_PITCH_GUARD_MAX_RETRIES,
) -> tuple[np.ndarray, dict]:
    """Synthesize multi-section script with per-preset WPM guard, optional running-median pitch guard, and precision pauses."""
    preset = presets_cfg["presets"][preset_name]
    closing_mult = float(presets_cfg.get("closing_sentence_speed_mult", 0.95))
    lex_p = Path(lexicon_path) if lexicon_path is not None else LEXICON_PATH
    if alias_map is None:
        alias_map = build_eval_alias_map(lex_p)

    all_audio_parts: list[np.ndarray] = []
    sections_report: list[dict] = []
    total_attempts_paid = 0
    total_retries_paid = 0
    total_pitch_retries = 0
    total_hallucination_flags = 0
    needs_review_chunks: list[dict] = []
    pitch_guard_triggered_chunks: list[dict] = []
    running_p50_history: list[float] = []
    pause_rng = np.random.default_rng(seed_base)

    for s_idx, sec_text in enumerate(sections):
        chunks = split_script_chunks(
            sec_text,
            str(lex_p),
            override_word_map=override_word_map,
            preset=preset,
            etaling_path=etaling_path,
        )
        sec_parts: list[np.ndarray] = []
        chunk_reports: list[dict] = []
        is_last_section = s_idx == len(sections) - 1

        for c_idx, ch in enumerate(chunks):
            is_last_chunk_of_sec = c_idx == len(chunks) - 1
            is_final_global_chunk = is_last_section and is_last_chunk_of_sec

            style_ovr = ch.get("style_override")
            active_preset = resolve_style_preset(preset, style_ovr)

            chunk_ref = resolve_ref_path(active_preset)
            base_exag = float(active_preset["exaggeration"])
            base_cfg = float(active_preset["cfg_weight"])
            base_temp = float(active_preset["temperature"])
            base_speed = float(active_preset["speed"])
            base_pitch_st = float(active_preset.get("pitch_semitone", 0.0))

            punct_type = ch.get("punct_type", "period")
            exag_boost_clause = 0.03 if punct_type == "clause" else 0.0
            exag = min(0.95, max(0.20, base_exag + float(ch["exag_delta"]) + exag_boost_clause))
            target_wpm = round(115.0 * base_speed, 1)
            max_wpm = round(DEFAULT_MAX_WPM_AT_1X * base_speed, 1)
            ref_word_count = len(eval_norm(ch["tts_text"], alias_map).split())

            retry_schedule = build_retry_schedule(base_temp, base_cfg)

            best_arr = None
            best_ev = None
            best_attempt = 1
            best_seed = 0
            best_params_used = retry_schedule[0]
            dsp_method = "identity"
            attempts_paid = 0

            for att, (try_temp, try_cfg, raw_spd_mult) in enumerate(retry_schedule):
                attempts_paid = att + 1
                seed = stable_chunk_seed(seed_base, ch["tts_text"], punct_type, style_ovr, att)
                speed = base_speed * raw_spd_mult * (closing_mult if is_final_global_chunk else 1.0)
                raw_arr = synth_raw(model, ch["tts_text"], str(chunk_ref), exag, try_cfg, try_temp, seed)
                proc_arr, cand_dsp = apply_prosody_arr(
                    raw_arr, sr, speed, base_pitch_st, use_rb, f"{tag_prefix}_s{s_idx}_c{c_idx}_a{att}"
                )
                proc_arr = trim_chunk_edges(proc_arr, sr)
                ev = evaluate_chunk_candidate(
                    whisper,
                    proc_arr,
                    sr,
                    ch["tts_text"],
                    max_wpm=max_wpm,
                    measure_pitch=False,
                    alias_map=alias_map,
                )

                pacing_score = -abs(ev["wpm"] - target_wpm) if ref_word_count >= 6 else 0.0
                cand_key = (
                    1 if ev["is_clean"] else 0,
                    ev["word_similarity"],
                    ev["char_similarity"],
                    pacing_score,
                    -ev["max_internal_gap_sec"],
                )
                best_key = (-1, -1.0, -1.0, -999.0, -99.0) if best_ev is None else (
                    1 if best_ev["is_clean"] else 0,
                    best_ev["word_similarity"],
                    best_ev["char_similarity"],
                    -abs(best_ev["wpm"] - target_wpm) if ref_word_count >= 6 else 0.0,
                    -best_ev["max_internal_gap_sec"],
                )
                if cand_key > best_key:
                    best_arr = proc_arr
                    best_ev = ev
                    best_attempt = att + 1
                    best_seed = seed
                    best_params_used = (try_temp, try_cfg, round(speed, 4))
                    dsp_method = cand_dsp

                if should_accept_chunk_candidate(ev, ref_word_count):
                    break

            # Measure pitch on winning ASR candidate, then enforce optional running-median pitch guard
            best_ev["pitch"] = measure_pitch_arr(best_arr, sr)
            init_p50 = best_ev["pitch"]["p50_hz"]
            pg_init = evaluate_pitch_guard(init_p50, running_p50_history, pitch_guard_max_st)
            pg_best = pg_init
            pitch_retries_used = 0

            if pitch_guard_enabled and pg_init["triggered"] and pitch_guard_max_retries > 0:
                def _pg_rank(ev_item: dict[str, Any], pg_item: dict[str, Any]) -> tuple:
                    asr_ok = 1 if (ev_item.get("is_clean") and float(ev_item.get("word_similarity", 0.0)) >= NEEDS_REVIEW_WORD_THRESHOLD) else 0
                    in_band = 1 if not pg_item["triggered"] else 0
                    neg_dev = -abs(pg_item["delta_st"]) if pg_item["delta_st"] is not None else -99.0
                    return (asr_ok, in_band, neg_dev, float(ev_item.get("word_similarity", 0.0)), float(ev_item.get("char_similarity", 0.0)))

                best_pg_rank = _pg_rank(best_ev, pg_best)
                for p_att in range(1, int(pitch_guard_max_retries) + 1):
                    pitch_retries_used += 1
                    attempts_paid += 1
                    p_seed = stable_chunk_seed(seed_base, ch["tts_text"], punct_type, style_ovr, 10 + p_att)
                    p_temp = max(0.42, round(base_temp - 0.02 * p_att, 3))
                    p_cfg = min(0.78, round(base_cfg + 0.03 * p_att, 3))
                    p_speed = base_speed * (closing_mult if is_final_global_chunk else 1.0)
                    raw_arr = synth_raw(model, ch["tts_text"], str(chunk_ref), exag, p_cfg, p_temp, p_seed)
                    proc_arr, cand_dsp = apply_prosody_arr(
                        raw_arr, sr, p_speed, base_pitch_st, use_rb, f"{tag_prefix}_s{s_idx}_c{c_idx}_pg{p_att}"
                    )
                    proc_arr = trim_chunk_edges(proc_arr, sr)
                    cand_ev = evaluate_chunk_candidate(
                        whisper,
                        proc_arr,
                        sr,
                        ch["tts_text"],
                        max_wpm=max_wpm,
                        measure_pitch=True,
                        alias_map=alias_map,
                    )
                    pg_cand = evaluate_pitch_guard(cand_ev["pitch"]["p50_hz"], running_p50_history, pitch_guard_max_st)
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
                    if should_accept_chunk_candidate(cand_ev, ref_word_count) and not pg_cand["triggered"]:
                        break

            final_p50 = best_ev["pitch"]["p50_hz"]
            if final_p50 is not None and float(final_p50) > 0:
                running_p50_history.append(float(final_p50))

            pitch_guard_info = {
                "enabled": bool(pitch_guard_enabled),
                "initial_p50_hz": init_p50,
                "running_median_hz": pg_init["running_median_hz"],
                "initial_delta_st": pg_init["delta_st"],
                "triggered": bool(pitch_guard_enabled and pg_init["triggered"]),
                "retries_used": pitch_retries_used,
                "resolved": bool((not pg_best["triggered"]) if (pitch_guard_enabled and pg_init["triggered"]) else True),
                "final_p50_hz": final_p50,
                "final_delta_st": pg_best["delta_st"],
                "max_dev_st": float(pitch_guard_max_st),
            }
            if pitch_guard_info["triggered"]:
                pitch_guard_triggered_chunks.append({
                    "s": s_idx + 1,
                    "c": c_idx + 1,
                    "tts": ch["tts_text"],
                    "initial_p50_hz": init_p50,
                    "running_median_hz": pg_init["running_median_hz"],
                    "initial_delta_st": pg_init["delta_st"],
                    "retries_used": pitch_retries_used,
                    "final_p50_hz": final_p50,
                    "final_delta_st": pg_best["delta_st"],
                    "resolved": pitch_guard_info["resolved"],
                })

            rms_val = float(np.sqrt(np.mean(best_arr * best_arr))) if len(best_arr) else 0.0
            rms_db = round(float(20.0 * np.log10(max(rms_val, 1e-8))), 2)
            if best_ev["word_similarity"] < NEEDS_REVIEW_WORD_THRESHOLD:
                best_ev["hallucination_flags"].append(f"low_word_sim:{best_ev['word_similarity']:.4f}")
                best_ev["is_clean"] = False
            needs_review = (not best_ev["is_clean"]) or (best_ev["word_similarity"] < NEEDS_REVIEW_WORD_THRESHOLD)

            total_attempts_paid += attempts_paid
            total_retries_paid += max(0, attempts_paid - 1)
            total_pitch_retries += pitch_retries_used
            total_hallucination_flags += len(best_ev["hallucination_flags"])

            # Single source of truth pause selection
            explicit_pause = ch.get("explicit_pause_sec")
            pause_sec = resolve_chunk_pause(ch, active_preset, is_last_chunk_of_sec, is_final_global_chunk)

            sec_parts.append(best_arr)
            all_audio_parts.append(best_arr)
            if pause_sec > 0:
                gap = make_pause_buffer(pause_sec, sr, pause_rng)
                if not is_last_chunk_of_sec:
                    sec_parts.append(gap)
                all_audio_parts.append(gap)

            if needs_review:
                needs_review_chunks.append({
                    "s": s_idx + 1,
                    "c": c_idx + 1,
                    "tts": ch["tts_text"],
                    "asr": best_ev["asr_text"],
                    "word": best_ev["word_similarity"],
                    "flags": list(best_ev["hallucination_flags"]),
                })

            chunk_reports.append({
                "chunk_index": c_idx + 1,
                "punct_type": punct_type,
                "explicit_pause_sec": explicit_pause,
                "style_override": style_ovr,
                "ref_used": str(active_preset.get("ref", "")),
                "seed_used": best_seed,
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
                "pause_after_sec": pause_sec,
                "max_internal_gap_sec": best_ev["max_internal_gap_sec"],
                "dsp_method": dsp_method,
                "word_similarity": best_ev["word_similarity"],
                "char_similarity": best_ev["char_similarity"],
                "wpm": best_ev["wpm"],
                "target_wpm": target_wpm,
                "max_wpm": max_wpm,
                "duration_sec": best_ev["pitch"]["duration_sec"],
                "p50_hz": best_ev["pitch"]["p50_hz"],
                "rms_db": rms_db,
                "hallucination_flags": best_ev["hallucination_flags"],
                "tempo_warnings": list(best_ev.get("tempo_warnings") or []),
            })
            print(
                f"  [{tag_prefix}:S{s_idx+1}.C{c_idx+1}:{punct_type}] att={best_attempt}/{attempts_paid} "
                f"pg_ret={pitch_retries_used} p50={final_p50}Hz pause={pause_sec}s "
                f"wpm={best_ev['wpm']} word={best_ev['word_similarity']:.4f} gap={best_ev['max_internal_gap_sec']}s "
                f"review={needs_review} flags={best_ev['hallucination_flags']} | {ch['tts_text'][:44]}",
                flush=True,
            )

        sec_arr = np.concatenate(sec_parts) if sec_parts else np.zeros(sr, dtype=np.float32)
        sec_ev = evaluate_chunk_candidate(
            whisper,
            sec_arr,
            sr,
            " ".join(c["tts_text"] for c in chunks),
            max_wpm=999.0,
            measure_pitch=True,
            alias_map=alias_map,
        )
        sections_report.append({
            "section": s_idx + 1,
            "raw_text": sec_text,
            "duration_sec": sec_ev["pitch"]["duration_sec"],
            "wpm": sec_ev["wpm"],
            "word_similarity": sec_ev["word_similarity"],
            "char_similarity": sec_ev["char_similarity"],
            "pitch": sec_ev["pitch"],
            "asr_text": sec_ev["asr_text"],
            "chunks": chunk_reports,
        })
        print(
            f"  >> [{tag_prefix}] SECTION {s_idx+1} DONE: dur={sec_ev['pitch']['duration_sec']}s "
            f"wpm={sec_ev['wpm']} word={sec_ev['word_similarity']:.4f} p50={sec_ev['pitch']['p50_hz']}Hz",
            flush=True,
        )

    full_arr = np.concatenate(all_audio_parts)
    full_pitch = measure_pitch_arr(full_arr, sr)
    total_dur = full_pitch["duration_sec"]
    clean_words_text = re.sub(
        r"\[jeda:\s*[0-9]+(?:\.[0-9]+)?\s*\]|\[/?(?:tenang|narator|tegas|pelan)\]",
        " ",
        " ".join(sections),
        flags=re.IGNORECASE,
    )
    total_words = len(eval_norm(clean_words_text, alias_map).split())
    overall_wpm = round((total_words / total_dur) * 60.0, 1) if total_dur else 0.0
    mean_chunk_w = round(float(np.mean([c["word_similarity"] for s in sections_report for c in s["chunks"]])), 4)
    mean_chunk_c = round(float(np.mean([c["char_similarity"] for s in sections_report for c in s["chunks"]])), 4)
    mean_sec_w = round(float(np.mean([s["word_similarity"] for s in sections_report])), 4)
    mean_sec_c = round(float(np.mean([s["char_similarity"] for s in sections_report])), 4)

    summary = {
        "preset": preset_name,
        "preset_params": preset,
        "total_duration_sec": total_dur,
        "total_words": total_words,
        "overall_wpm": overall_wpm,
        "overall_pitch": full_pitch,
        "mean_chunk_word_similarity": mean_chunk_w,
        "mean_chunk_char_similarity": mean_chunk_c,
        "mean_section_word_similarity": mean_sec_w,
        "mean_section_char_similarity": mean_sec_c,
        "total_retries": total_retries_paid,
        "total_retries_paid": total_retries_paid,
        "total_pitch_retries": total_pitch_retries,
        "total_attempts_paid": total_attempts_paid,
        "pitch_guard_enabled": bool(pitch_guard_enabled),
        "pitch_guard_max_st": float(pitch_guard_max_st),
        "pitch_guard_max_retries": int(pitch_guard_max_retries),
        "pitch_guard_triggered_chunks": pitch_guard_triggered_chunks,
        "total_hallucination_flags": total_hallucination_flags,
        "needs_review_count": len(needs_review_chunks),
        "needs_review_chunks": needs_review_chunks,
        "sections": sections_report,
    }
    return full_arr, summary


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DRIVE_TESTS_DIR.mkdir(parents=True, exist_ok=True)
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel

    job = json.loads(JOB_PATH.read_text(encoding="utf-8"))
    presets_cfg = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    preset_name = job["preset"]
    preset = presets_cfg["presets"][preset_name]
    ref_path = resolve_ref_path(preset)
    model_path = validate_model_path(job)
    if not model_path.exists():
        raise FileNotFoundError(f"Model checkpoint tidak ditemukan: {model_path}")
    version_tag = str(job.get("version", "v3.1"))
    alias_map = build_eval_alias_map(LEXICON_PATH)

    use_rb = has_rubberband()
    print(f"=== INFER {version_tag.upper()}: job={job['job_name']} preset={preset_name} model={model_path.name} rubberband={use_rb} ===", flush=True)
    print(f"Loading ChatterboxTTS + {model_path}...", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = int(model.sr)
    st_dict = load_file(str(model_path), device="cuda")
    ckpt_info = load_t3_checkpoint_checked(model.t3, st_dict, model_path.name)
    model.t3.eval()

    print("Loading Whisper large-v3-turbo...", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    calib_info = None
    override_word_map: dict[str, str] | None = None
    if job.get("run_calibration", False):
        calib_info = run_micro_calibration(model, whisper, sr, preset, ref_path, use_rb)
        override_word_map = calib_info["override_word_map"]

    full_arr, main_summary = synthesize_script(
        model,
        whisper,
        sr,
        job["sections"],
        preset_name,
        presets_cfg,
        use_rb,
        override_word_map=override_word_map,
        seed_base=1500,
        tag_prefix="MAIN",
        alias_map=alias_map,
    )

    basename = job["output_basename"]
    wav_path = OUT_DIR / f"{basename}.wav"
    mp3_path = OUT_DIR / f"{basename}_128k.mp3"
    report_path = OUT_DIR / f"{basename}_report.json"

    sf.write(str(wav_path), full_arr, sr)
    mp3_bytes = export_lufs14_mp3(wav_path, mp3_path)

    report = {
        "job_name": job["job_name"],
        "version": version_tag,
        "model_path": str(model_path),
        "model_checkpoint": ckpt_info,
        "rubberband_used": use_rb,
        "elapsed_sec": round(time.time() - t0, 2),
        "calibration": calib_info,
        "output_mp3": mp3_path.name,
        "output_mp3_bytes": mp3_bytes,
        **main_summary,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for fn in [mp3_path, report_path]:
        shutil.copy2(fn, DRIVE_TESTS_DIR / fn.name)
    if calib_info:
        cal_mp3 = OUT_DIR / calib_info["calibration_mp3"]
        if cal_mp3.exists():
            shutil.copy2(cal_mp3, DRIVE_TESTS_DIR / cal_mp3.name)

    # Optional multi-preset head-to-head audition in the same GPU session
    aud_cfg = job.get("audition")
    if aud_cfg:
        print("=== AUDITION PHASE: HEAD-TO-HEAD PRESETS ===", flush=True)
        aud_base = aud_cfg["output_basename"]
        aud_sections = aud_cfg["sections"]
        aud_presets = aud_cfg["presets"]
        gap_aud = np.zeros(int(1.8 * sr), dtype=np.float32)
        combined_parts: list[np.ndarray] = []
        aud_results: list[dict] = []

        for p_idx, pname in enumerate(aud_presets):
            print(f"--- AUDITION P{p_idx+1}: {pname} ---", flush=True)
            p_arr, p_sum = synthesize_script(
                model,
                whisper,
                sr,
                aud_sections,
                pname,
                presets_cfg,
                use_rb,
                override_word_map=override_word_map,
                seed_base=3500 + p_idx * 500,
                tag_prefix=f"P{p_idx+1}",
            )
            p_wav = OUT_DIR / f"{aud_base}_P{p_idx+1}_{pname}.wav"
            p_mp3 = OUT_DIR / f"{aud_base}_P{p_idx+1}_{pname}_128k.mp3"
            sf.write(str(p_wav), p_arr, sr)
            p_bytes = export_lufs14_mp3(p_wav, p_mp3)
            shutil.copy2(p_mp3, DRIVE_TESTS_DIR / p_mp3.name)

            combined_parts.append(p_arr)
            if p_idx + 1 < len(aud_presets):
                combined_parts.append(gap_aud)

            aud_results.append({
                "slot": f"P{p_idx+1}",
                "mp3_file": p_mp3.name,
                "mp3_bytes": p_bytes,
                **p_sum,
            })

        aud_wav = OUT_DIR / f"{aud_base}.wav"
        aud_mp3 = OUT_DIR / f"{aud_base}_128k.mp3"
        aud_rep = OUT_DIR / f"{aud_base}_report.json"
        sf.write(str(aud_wav), np.concatenate(combined_parts), sr)
        aud_bytes = export_lufs14_mp3(aud_wav, aud_mp3)
        aud_report_data = {
            "audition_basename": aud_base,
            "version": "v2.2",
            "combined_mp3": aud_mp3.name,
            "combined_mp3_bytes": aud_bytes,
            "gap_between_presets_sec": 1.8,
            "elapsed_sec": round(time.time() - t0, 2),
            "presets": aud_results,
        }
        aud_rep.write_text(json.dumps(aud_report_data, indent=2, ensure_ascii=False), encoding="utf-8")
        for fn in [aud_mp3, aud_rep]:
            shutil.copy2(fn, DRIVE_TESTS_DIR / fn.name)
        print(f"AUDITION_DONE: {aud_mp3.name} ({aud_bytes} bytes)", flush=True)

    full_pitch = main_summary["overall_pitch"]
    print(
        f"SELESAI_INFER_V2 dur={main_summary['total_duration_sec']}s wpm={main_summary['overall_wpm']} "
        f"p50={full_pitch['p50_hz']}Hz st={full_pitch['range_semitone']} "
        f"mean_chunk_word={main_summary['mean_chunk_word_similarity']:.4f} "
        f"retries={main_summary['total_retries']} flags={main_summary['total_hallucination_flags']} "
        f"elapsed={round(time.time() - t0, 2)}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
