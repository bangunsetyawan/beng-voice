import difflib
import json
import re
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

sys.path.insert(0, "/content")
from text_normalizer import normalize_for_tts  # noqa: E402

RAW_DIR = Path("/content/raw_flac")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
DS_DIR = Path("/content/dataset_v4")
WAVS_DIR = DS_DIR / "wavs"
OUT_DIR = Path("/content/out_ft_v4")
DRIVE_DS_DIR = Path("/content/drive/MyDrive/beng-voice/dataset_v4")

WAVS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DS_DIR.mkdir(parents=True, exist_ok=True)

STYLE_MAP_V4 = {
    # 12 existing v1-v3 files
    "bagian1.flac": "natural",
    "bagian2.flac": "tenang",
    "bagian3.flac": "tegas",
    "bagian4.flac": "natural",
    "bagian5.flac": "natural",
    "bagian6-8.flac": "auto_v2",
    "suarabeng-bonus.flac": "natural",
    "suarabeng-natual.flac": "natural",
    "suarabeng-tenang.flac": "tenang",
    "suarabeng-tegas.flac": "tegas",
    "suarabeng2.flac": "natural",
    "suarabeng.flac": "natural",
    # 8 new v4 files
    "bagian9.flac": "natural",
    "bagian10.flac": "auto_tanya",
    "bagian11.flac": "tegas",
    "bagian12.flac": "datar",
    "bagian13a.flac": "natural",
    "bagian13b.flac": "natural",
    "bagian13c.flac": "natural",
    "bagian14.flac": "auto_v4",
}

V4_NEW_FILES = {
    "bagian9.flac",
    "bagian10.flac",
    "bagian11.flac",
    "bagian12.flac",
    "bagian13a.flac",
    "bagian13b.flac",
    "bagian13c.flac",
    "bagian14.flac",
}

STYLE_ANCHOR = {
    "datar": 0.34,
    "tenang": 0.36,
    "natural": 0.50,
    "tanya": 0.66,
    "tegas": 0.76,
}

PHONETIC_INITIAL_PROMPT = (
    "Sesekali, terus-menerus, sepele, berbeda-beda, berulang-ulang, berubah-ubah, "
    "pelan-pelan, diam-diam, berbelit-belit, bertele-tele, metode, energi, efektif, "
    "estimasi, kode, memang, tergeser, pernah enggak kepikiran, keahlian, perhatian, "
    "memahami, berhasil, kebutuhan, perlahan, TKJ, PKL, MikroTik, VLAN, DHCP, DNS, "
    "gateway, subnet, firewall, proxy, SSH, VPN, ping, traceroute, hop, latency, "
    "round-trip time, bandwidth, TCP, UDP, Python, CLI, JSON, HTML, CSS, Docker, "
    "GitHub, Gitea, WordPress, Elementor, HTTP, HTTPS, API, URL, SEO, YouTube, "
    "Shorts, Reels, TikTok, CapCut, CTR, RPM, CPM, AdSense, UI, UX, LUFS, LLM, TTS, AI."
)

RE_E_FOCUS = re.compile(
    r"\b(sepele|sesekali|terus[- ]menerus|metode|energi|sederhana|pendek|beda|berbeda[- ]beda|"
    r"elemen|segar|peka|berbelit[- ]belit|bertele[- ]tele|relevan|sejenak|melelahkan|"
    r"memang|tergeser|bergeser|ekonomi|efektif|efisiensi|teknologi|konkret|mereka|"
    r"estimasi|kode|paket|teknis|referensi|efek|era|sore|ide)\b",
    flags=re.IGNORECASE,
)
RE_O_FOCUS = re.compile(
    r"\b(contoh|tokoh|pokok|kokoh|kosong|pola|konteks|proses|kontrol|fokus|konkret|"
    r"momentum|otomatis|logis|opini|ekonomi|psikologi|persoalan|mendorong|dorongan)\b",
    flags=re.IGNORECASE,
)
RE_REDUPLICATION = re.compile(
    r"\b[a-zA-Z]{2,}-[a-zA-Z]{2,}\b|\b([a-zA-Z]{2,})\s+\1\b",
    flags=re.IGNORECASE,
)

SR = 16000


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return text


def repair_asr_v4(text: str, fname: str) -> str:
    if fname not in V4_NEW_FILES:
        return text
    t = text
    repairs = [
        (r"\bmikro\s*tik\b", "MikroTik"),
        (r"\b(gitea|gitia|giteya|git\s+ea)\b", "Gitea"),
        (r"\b(cap\s*cut|kep\s*kat)\b", "CapCut"),
        (r"\b(ad\s*sense|edsens)\b", "AdSense"),
        (r"\btrace\s*route\b", "traceroute"),
        (r"\bround\s+trip\s+time\b", "round-trip time"),
        (r"\b(luffs|lufs|luf)\b", "LUFS"),
        (r"\b(e\s+ai|ei\s+ai|ey\s+ai)\b", "AI"),
        (r"\bword\s*press\b", "WordPress"),
        (r"\bgit\s*hub\b", "GitHub"),
    ]
    for pat, repl in repairs:
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    if fname in ("bagian10.flac", "bagian13c.flac"):
        t = re.sub(r"\bkealian\b", "keahlian", t, flags=re.IGNORECASE)
    return clean_text(t)


def split_long_segment(seg, max_sec: float = 12.5) -> list[dict]:
    dur = float(seg.end - seg.start)
    words = getattr(seg, "words", None) or []
    if dur <= max_sec or len(words) < 6:
        return [{
            "start": float(seg.start),
            "end": float(seg.end),
            "text": seg.text.strip(),
            "avg_logprob": float(seg.avg_logprob),
            "no_speech_prob": float(seg.no_speech_prob),
        }]

    parts = []
    cur_words = []
    cur_start = float(words[0].start)
    for idx, w in enumerate(words):
        cur_words.append(w)
        cur_dur = float(w.end) - cur_start
        next_gap = float(words[idx + 1].start - w.end) if idx + 1 < len(words) else 0.0
        ends_punct = w.word.strip().endswith((".", "!", "?", ",", ";", ":"))
        should_cut = (
            (cur_dur >= 6.0 and (ends_punct or next_gap >= 0.35))
            or cur_dur >= max_sec
        )
        if should_cut and idx + 1 < len(words):
            parts.append({
                "start": cur_start,
                "end": float(w.end),
                "text": clean_text("".join(x.word for x in cur_words)),
                "avg_logprob": float(seg.avg_logprob),
                "no_speech_prob": float(seg.no_speech_prob),
            })
            cur_words = []
            cur_start = float(words[idx + 1].start)
    if cur_words:
        parts.append({
            "start": cur_start,
            "end": float(cur_words[-1].end),
            "text": clean_text("".join(x.word for x in cur_words)),
            "avg_logprob": float(seg.avg_logprob),
            "no_speech_prob": float(seg.no_speech_prob),
        })
    return parts


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def drop_retakes(raw_segs: list[dict], fname: str) -> tuple[list[dict], list[dict]]:
    if len(raw_segs) < 2:
        return raw_segs, []
    kept = []
    dropped = []
    i = 0
    while i < len(raw_segs):
        if i + 1 < len(raw_segs):
            prev_s = raw_segs[i]
            next_s = raw_segs[i + 1]
            gap = float(next_s["start"] - prev_s["end"])
            pw = _norm_words(prev_s["text"])
            nw = _norm_words(next_s["text"])
            if gap >= 1.4 and pw and nw:
                k = min(len(pw), len(nw), 4)
                pref_ratio = difflib.SequenceMatcher(None, " ".join(pw[:k]), " ".join(nw[:k])).ratio() if k >= 2 else 0.0
                set_overlap = len(set(pw) & set(nw)) / max(1, len(set(pw)))
                is_false_start = (len(pw) <= 8 and pref_ratio >= 0.65) or (set_overlap >= 0.70)
                if is_false_start:
                    dropped.append({
                        "source": fname,
                        "start": round(prev_s["start"], 2),
                        "end": round(prev_s["end"], 2),
                        "gap_after": round(gap, 2),
                        "dropped_text": prev_s["text"],
                        "kept_next": next_s["text"][:80],
                    })
                    i += 1
                    continue
        kept.append(raw_segs[i])
        i += 1
    return kept, dropped


def merge_segments(raw_segs: list[dict]) -> list[dict]:
    merged = []
    cur = None
    for seg in raw_segs:
        text = clean_text(seg["text"])
        if not text:
            continue
        if cur is None:
            cur = {
                "start": seg["start"],
                "end": seg["end"],
                "texts": [text],
                "logprobs": [seg["avg_logprob"]],
                "nospeech": [seg["no_speech_prob"]],
            }
            continue

        gap = seg["start"] - cur["end"]
        new_dur = seg["end"] - cur["start"]
        cur_dur = cur["end"] - cur["start"]
        combined_text = " ".join(cur["texts"] + [text])

        if (
            cur_dur < 5.0
            and new_dur <= 13.0
            and len(combined_text) <= 230
            and gap <= 1.3
        ) or (
            new_dur <= 11.5
            and len(combined_text) <= 210
            and gap <= 0.8
            and not cur["texts"][-1].endswith((".", "!", "?"))
        ):
            cur["end"] = seg["end"]
            cur["texts"].append(text)
            cur["logprobs"].append(seg["avg_logprob"])
            cur["nospeech"].append(seg["no_speech_prob"])
        else:
            merged.append({
                "start": cur["start"],
                "end": cur["end"],
                "text": clean_text(" ".join(cur["texts"])),
                "avg_logprob": float(np.mean(cur["logprobs"])),
                "no_speech_prob": float(np.max(cur["nospeech"])),
            })
            cur = {
                "start": seg["start"],
                "end": seg["end"],
                "texts": [text],
                "logprobs": [seg["avg_logprob"]],
                "nospeech": [seg["no_speech_prob"]],
            }

    if cur is not None:
        merged.append({
            "start": cur["start"],
            "end": cur["end"],
            "text": clean_text(" ".join(cur["texts"])),
            "avg_logprob": float(np.mean(cur["logprobs"])),
            "no_speech_prob": float(np.max(cur["nospeech"])),
        })
    return merged


def infer_style(base_style: str, raw_text: str, pos_ratio: float, wpm: float) -> str:
    if base_style == "auto_v2":
        if "!" in raw_text:
            return "tegas"
        if "?" in raw_text:
            return "tanya"
        if pos_ratio >= 0.85 and wpm < 125.0:
            return "tenang"
        return "natural"
    if base_style == "auto_tanya":
        return "tanya" if "?" in raw_text else "natural"
    if base_style == "auto_v4":
        if "!" in raw_text:
            return "tegas"
        if "?" in raw_text:
            return "tanya"
        return "natural"
    return base_style


def measure_f0_yin(clip: np.ndarray, sr: int = SR) -> tuple[float, float, float]:
    """Fast F0-only prosody measurement (NO RMS) via librosa.yin."""
    try:
        hop = 256
        f0 = librosa.yin(clip, fmin=65.0, fmax=320.0, sr=sr, frame_length=1024, hop_length=hop)
        # Filter to voiced frames using mild energy threshold on short frames just to exclude silence
        rms = librosa.feature.rms(y=clip, frame_length=1024, hop_length=hop)[0]
        n = min(len(f0), len(rms))
        f0 = f0[:n]
        rms = rms[:n]
        rms_thr = float(np.percentile(rms, 25)) if n > 4 else 0.005
        valid_mask = np.isfinite(f0) & (f0 > 68.0) & (f0 < 310.0) & (rms > max(rms_thr, 0.003))
        valid = f0[valid_mask]
        if len(valid) < 6:
            return 120.0, 5.0, 0.0
        p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
        rng_st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 5.0
        # End-of-utterance F0 slope (last 0.45s of voiced frames vs p50)
        tail_frames = max(3, int(round(0.45 * sr / hop)))
        tail_valid = f0[-tail_frames:][valid_mask[-tail_frames:]]
        if len(tail_valid) >= 3 and p50 > 0:
            tail_p50 = float(np.median(tail_valid))
            end_slope_st = float(12.0 * np.log2(tail_p50 / p50))
        else:
            end_slope_st = 0.0
        return round(p50, 2), round(rng_st, 3), round(end_slope_st, 3)
    except Exception:
        return 120.0, 5.0, 0.0


def main() -> int:
    print("=== PREPARE DATASET V4 (20 FILES + F0 PROSODY + RETAKE FILTER): LOADING WHISPER LARGE-V3-TURBO ===", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    kept = []
    rejected = []
    retakes_all = []
    per_source = {}
    total_raw_sec = 0.0
    utt_idx = 0

    for fname, base_style in STYLE_MAP_V4.items():
        fpath = RAW_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected audio: {fpath}")

        audio_16k, _ = librosa.load(str(fpath), sr=SR, mono=True)
        audio_16k = audio_16k.astype(np.float32)
        raw_dur = float(len(audio_16k) / SR)
        total_raw_sec += raw_dur

        segs_iter, _ = whisper.transcribe(
            audio_16k,
            language="id",
            beam_size=5,
            word_timestamps=True,
            initial_prompt=PHONETIC_INITIAL_PROMPT,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 150},
        )
        raw_segs = []
        for s in segs_iter:
            raw_segs.extend(split_long_segment(s, max_sec=12.5))

        raw_segs, retakes = drop_retakes(raw_segs, fname)
        retakes_all.extend(retakes)

        chunks = merge_segments(raw_segs)
        src_kept = 0
        src_rej = 0

        for ch in chunks:
            s_idx = max(0, int((ch["start"] - 0.08) * SR))
            e_idx = min(len(audio_16k), int((ch["end"] + 0.12) * SR))
            clip = audio_16k[s_idx:e_idx]
            if len(clip) == 0:
                src_rej += 1
                rejected.append({"source": fname, "reason": "empty_slice", "text": ch["text"]})
                continue

            _, trim_idx = librosa.effects.trim(clip, top_db=32)
            t0 = max(0, int(trim_idx[0]) - int(0.06 * SR))
            t1 = min(len(clip), int(trim_idx[1]) + int(0.06 * SR))
            clip = clip[t0:t1].copy()

            dur = float(len(clip) / SR)
            raw_txt = repair_asr_v4(ch["text"], fname)
            try:
                from patch_v4_exclamations import restore_exclamations_in_text
                raw_txt, _ = restore_exclamations_in_text(raw_txt, fname)
            except Exception:
                pass
            # Train-inference parity: use full number/unit/acronym/etaling normalizer, undo only the artificial comma rule
            norm_txt = normalize_for_tts(raw_txt, LEXICON_PATH, for_training=False, apply_etaling=True)
            norm_txt = norm_txt.replace("pernah engga, ya", "pernah engga ya").replace("Pernah engga, ya", "Pernah engga ya")

            words_only = re.findall(r"[A-Za-zÀ-ÿ0-9]+", norm_txt)
            wpm = (len(words_only) / dur) * 60.0 if dur > 0 else 0.0
            pos_ratio = float(ch["start"] / raw_dur) if raw_dur > 0 else 0.0
            style = infer_style(base_style, raw_txt, pos_ratio, wpm)

            reason = None
            if dur < 3.0 or dur > 15.0:
                reason = f"duration_{dur:.2f}s"
            elif ch["avg_logprob"] < -0.78:
                reason = f"low_logprob_{ch['avg_logprob']:.2f}"
            elif ch["no_speech_prob"] > 0.50:
                reason = f"no_speech_{ch['no_speech_prob']:.2f}"
            elif len(norm_txt) < 12 or len(words_only) < 3:
                reason = f"short_text_{len(words_only)}w"
            elif wpm < 60.0 or wpm > 230.0:
                reason = f"wpm_{wpm:.1f}"

            if reason is not None:
                src_rej += 1
                rejected.append({"source": fname, "style": style, "reason": reason, "dur": round(dur, 2), "text": raw_txt})
                continue

            peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
            if peak > 0.95:
                clip = clip * (0.95 / peak)

            f0_p50, f0_rng_st, f0_end_slope = measure_f0_yin(clip, SR)

            utt_idx += 1
            utt_id = f"utt_{utt_idx:04d}"
            wav_path = WAVS_DIR / f"{utt_id}.wav"
            sf.write(str(wav_path), clip, SR, subtype="PCM_16")

            etaling_count = norm_txt.lower().count("é")
            row = {
                "id": utt_id,
                "wav_path": str(wav_path),
                "raw_text": raw_txt,
                "text": norm_txt,
                "style": style,
                "duration_sec": round(dur, 3),
                "wpm": round(wpm, 1),
                "avg_logprob": round(ch["avg_logprob"], 4),
                "source": fname,
                "is_v4_new": fname in V4_NEW_FILES,
                "is_v2_phonetic": fname == "bagian6-8.flac",
                "has_etaling": etaling_count > 0,
                "etaling_count": etaling_count,
                "has_e_focus": bool(RE_E_FOCUS.search(raw_txt)),
                "has_o_focus": bool(RE_O_FOCUS.search(raw_txt)),
                "has_reduplication": bool(RE_REDUPLICATION.search(raw_txt)),
                "has_question": "?" in raw_txt,
                "has_exclamation": "!" in raw_txt,
                "f0_p50_hz": f0_p50,
                "f0_range_st": f0_rng_st,
                "f0_end_slope_st": f0_end_slope,
            }
            kept.append(row)
            src_kept += 1

        per_source[fname] = {
            "style_rule": base_style,
            "is_v4_new": fname in V4_NEW_FILES,
            "raw_sec": round(raw_dur, 2),
            "kept": src_kept,
            "rejected": src_rej,
            "retakes_dropped": len(retakes),
        }
        print(
            f"  {fname:22s} [{base_style:10s}] raw={raw_dur:6.1f}s -> kept={src_kept:3d} rej={src_rej:2d} retakes={len(retakes)}",
            flush=True,
        )

    # Continuous F0-only prosody conditioning scalar (0% RMS)
    rng_vals = np.array([r["f0_range_st"] for r in kept], dtype=np.float32)
    f0_p10 = float(np.percentile(rng_vals, 10)) if len(rng_vals) else 3.0
    f0_p90 = float(np.percentile(rng_vals, 90)) if len(rng_vals) else 9.0
    denom = max(1e-3, f0_p90 - f0_p10)
    for r in kept:
        norm_f0 = float(np.clip((r["f0_range_st"] - f0_p10) / denom, 0.0, 1.0))
        f0_scalar = 0.28 + norm_f0 * (0.82 - 0.28)
        anchor = STYLE_ANCHOR.get(r["style"], 0.50)
        r["emotion_val"] = round(float(np.clip(0.65 * f0_scalar + 0.35 * anchor, 0.25, 0.85)), 4)

    meta_path = DS_DIR / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    style_breakdown = {}
    for st in ("datar", "tenang", "natural", "tanya", "tegas"):
        rows_st = [r for r in kept if r["style"] == st]
        style_breakdown[st] = {
            "clips": len(rows_st),
            "duration_sec": round(sum(r["duration_sec"] for r in rows_st), 2),
            "mean_emotion_val": round(float(np.mean([r["emotion_val"] for r in rows_st])), 4) if rows_st else None,
            "mean_f0_range_st": round(float(np.mean([r["f0_range_st"] for r in rows_st])), 2) if rows_st else None,
        }

    v4_new_kept = sum(1 for r in kept if r["is_v4_new"])
    v4_new_sec = round(sum(r["duration_sec"] for r in kept if r["is_v4_new"]), 2)
    etaling_clips = sum(1 for r in kept if r["has_etaling"])
    total_etaling_chars = sum(int(r["etaling_count"]) for r in kept)
    has_q = sum(1 for r in kept if r["has_question"])
    has_excl = sum(1 for r in kept if r["has_exclamation"])

    kept_dur = round(sum(r["duration_sec"] for r in kept), 2)
    wpms = [r["wpm"] for r in kept] if kept else [0.0]
    summary = {
        "version": "v4",
        "total_raw_files": len(STYLE_MAP_V4),
        "total_raw_duration_sec": round(total_raw_sec, 2),
        "total_raw_duration_min": round(total_raw_sec / 60.0, 2),
        "kept_clips": len(kept),
        "v4_new_kept_clips": v4_new_kept,
        "v4_new_kept_min": round(v4_new_sec / 60.0, 2),
        "rejected_clips": len(rejected),
        "retakes_dropped": len(retakes_all),
        "kept_duration_sec": kept_dur,
        "kept_duration_min": round(kept_dur / 60.0, 2),
        "f0_calibration": {"p10_st": round(f0_p10, 3), "p90_st": round(f0_p90, 3)},
        "style_breakdown": style_breakdown,
        "phonetic_coverage": {
            "etaling_clips": etaling_clips,
            "total_etaling_chars": total_etaling_chars,
            "has_e_focus": sum(1 for r in kept if r["has_e_focus"]),
            "has_o_focus": sum(1 for r in kept if r["has_o_focus"]),
            "has_reduplication": sum(1 for r in kept if r["has_reduplication"]),
            "has_question": has_q,
            "has_exclamation": has_excl,
        },
        "wpm_stats": {
            "min": round(float(min(wpms)), 1),
            "median": round(float(np.median(wpms)), 1),
            "max": round(float(max(wpms)), 1),
        },
        "per_source": per_source,
        "retake_samples": retakes_all[:15],
        "rejected_samples": rejected[:15],
    }

    sum_path = OUT_DIR / "dataset_summary_v4.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(meta_path, DRIVE_DS_DIR / "metadata.jsonl")
    shutil.copy2(sum_path, DRIVE_DS_DIR / "dataset_summary_v4.json")

    print(
        f"DATASET_V4_READY: kept={len(kept)} clips ({kept_dur/60:.2f} min), "
        f"v4_new={v4_new_kept} ({v4_new_sec/60:.2f} min), retakes_dropped={len(retakes_all)}, "
        f"has_q={has_q}, has_excl={has_excl}, etaling_chars={total_etaling_chars}, rejected={len(rejected)}",
        flush=True,
    )
    if len(kept) < 280 or v4_new_kept < 100 or has_excl < 10 or total_etaling_chars < 250:
        print(
            f"GAGAL_REPLAN: Dataset v4 gate failed (kept={len(kept)}, v4_new={v4_new_kept}, "
            f"has_excl={has_excl}, etaling={total_etaling_chars})",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
