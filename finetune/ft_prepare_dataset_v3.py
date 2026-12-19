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
DS_DIR = Path("/content/dataset_v3")
WAVS_DIR = DS_DIR / "wavs"
OUT_DIR = Path("/content/out_ft_v3")
DRIVE_DS_DIR = Path("/content/drive/MyDrive/beng-voice/dataset_v3")

WAVS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DS_DIR.mkdir(parents=True, exist_ok=True)

STYLE_MAP = {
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
}

PHONETIC_INITIAL_PROMPT = (
    "Sesekali, terus-menerus, sepele, berbeda-beda, berulang-ulang, berubah-ubah, "
    "pelan-pelan, diam-diam, berbelit-belit, bertele-tele, memotong-motong, ikut-ikutan, "
    "metode, energi, contoh, tokoh, pokok, kokoh, konteks, kontrol, fokus, "
    "pernah enggak ya, gimana, efek momentum, memang, tergeser."
)

RE_E_FOCUS = re.compile(
    r"\b(sepele|sesekali|terus[- ]menerus|metode|energi|sederhana|pendek|beda|berbeda[- ]beda|"
    r"elemen|segar|peka|berbelit[- ]belit|bertele[- ]tele|relevan|sejenak|melelahkan|"
    r"memang|tergeser|bergeser|ekonomi|efektif|efisiensi|teknologi|konkret|mereka)\b",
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


def infer_v2_style(raw_text: str, pos_ratio: float, wpm: float) -> str:
    if "!" in raw_text:
        return "tegas"
    if "?" in raw_text:
        return "tanya"
    if pos_ratio >= 0.85 and wpm < 125.0:
        return "tenang"
    return "natural"


def main() -> int:
    print("=== PREPARE DATASET V3 (WITH E-TALING é ANNOTATION): LOADING WHISPER LARGE-V3-TURBO ===", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    kept = []
    rejected = []
    per_source = {}
    total_raw_sec = 0.0
    utt_idx = 0

    for fname, base_style in STYLE_MAP.items():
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
            raw_txt = ch["text"]
            norm_txt = normalize_for_tts(raw_txt, LEXICON_PATH, for_training=True, apply_etaling=True)
            words_only = re.findall(r"[A-Za-zÀ-ÿ0-9]+", norm_txt)
            wpm = (len(words_only) / dur) * 60.0 if dur > 0 else 0.0
            pos_ratio = float(ch["start"] / raw_dur) if raw_dur > 0 else 0.0

            style = infer_v2_style(raw_txt, pos_ratio, wpm) if base_style == "auto_v2" else base_style

            reason = None
            if dur < 3.5 or dur > 14.5:
                reason = f"duration_{dur:.2f}s"
            elif ch["avg_logprob"] < -0.75:
                reason = f"low_logprob_{ch['avg_logprob']:.2f}"
            elif ch["no_speech_prob"] > 0.50:
                reason = f"no_speech_{ch['no_speech_prob']:.2f}"
            elif len(norm_txt) < 15 or len(words_only) < 4:
                reason = f"short_text_{len(words_only)}w"
            elif wpm < 65.0 or wpm > 225.0:
                reason = f"wpm_{wpm:.1f}"

            if reason is not None:
                src_rej += 1
                rejected.append({"source": fname, "style": style, "reason": reason, "dur": round(dur, 2), "text": raw_txt})
                continue

            peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
            if peak > 0.95:
                clip = clip * (0.95 / peak)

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
                "is_v2_phonetic": fname == "bagian6-8.flac",
                "has_etaling": etaling_count > 0,
                "etaling_count": etaling_count,
                "has_e_focus": bool(RE_E_FOCUS.search(raw_txt)),
                "has_o_focus": bool(RE_O_FOCUS.search(raw_txt)),
                "has_reduplication": bool(RE_REDUPLICATION.search(raw_txt)),
                "has_question": "?" in raw_txt,
                "has_exclamation": "!" in raw_txt,
            }
            kept.append(row)
            src_kept += 1

        per_source[fname] = {
            "style_rule": base_style,
            "raw_sec": round(raw_dur, 2),
            "kept": src_kept,
            "rejected": src_rej,
        }
        print(f"  {fname:22s} [{base_style:7s}] raw={raw_dur:6.1f}s -> kept={src_kept:3d} rej={src_rej:2d}", flush=True)

    meta_path = DS_DIR / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    style_breakdown = {}
    for st in ("tenang", "natural", "tanya", "tegas"):
        rows = [r for r in kept if r["style"] == st]
        style_breakdown[st] = {
            "clips": len(rows),
            "duration_sec": round(sum(r["duration_sec"] for r in rows), 2),
        }

    etaling_clips = sum(1 for r in kept if r["has_etaling"])
    total_etaling_chars = sum(int(r["etaling_count"]) for r in kept)
    phonetic_coverage = {
        "v2_phonetic_clips": sum(1 for r in kept if r["is_v2_phonetic"]),
        "v2_phonetic_sec": round(sum(r["duration_sec"] for r in kept if r["is_v2_phonetic"]), 2),
        "etaling_clips": etaling_clips,
        "total_etaling_chars": total_etaling_chars,
        "has_e_focus": sum(1 for r in kept if r["has_e_focus"]),
        "has_o_focus": sum(1 for r in kept if r["has_o_focus"]),
        "has_reduplication": sum(1 for r in kept if r["has_reduplication"]),
        "has_question": sum(1 for r in kept if r["has_question"]),
        "has_exclamation": sum(1 for r in kept if r["has_exclamation"]),
    }

    kept_dur = round(sum(r["duration_sec"] for r in kept), 2)
    wpms = [r["wpm"] for r in kept] if kept else [0.0]
    summary = {
        "version": "v3",
        "total_raw_files": len(STYLE_MAP),
        "total_raw_duration_sec": round(total_raw_sec, 2),
        "total_raw_duration_min": round(total_raw_sec / 60.0, 2),
        "kept_clips": len(kept),
        "rejected_clips": len(rejected),
        "kept_duration_sec": kept_dur,
        "kept_duration_min": round(kept_dur / 60.0, 2),
        "style_breakdown": style_breakdown,
        "phonetic_coverage": phonetic_coverage,
        "wpm_stats": {
            "min": round(float(min(wpms)), 1),
            "median": round(float(np.median(wpms)), 1),
            "max": round(float(max(wpms)), 1),
        },
        "per_source": per_source,
        "sample_etaling_transcripts": [
            {"id": r["id"], "style": r["style"], "etaling_count": r["etaling_count"], "raw_text": r["raw_text"], "text": r["text"]}
            for r in [x for x in kept if x["has_etaling"]][:12]
        ],
        "rejected_samples": rejected[:15],
    }

    sum_path = OUT_DIR / "dataset_summary_v3.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(meta_path, DRIVE_DS_DIR / "metadata.jsonl")
    shutil.copy2(sum_path, DRIVE_DS_DIR / "dataset_summary_v3.json")

    v2_kept = per_source.get("bagian6-8.flac", {}).get("kept", 0)
    print(
        f"DATASET_V3_READY: kept={len(kept)} clips ({kept_dur/60:.2f} min), "
        f"bagian6-8_kept={v2_kept}, etaling_clips={etaling_clips}, total_etaling_chars={total_etaling_chars}, "
        f"rejected={len(rejected)}",
        flush=True,
    )
    if len(kept) < 100 or v2_kept < 25 or total_etaling_chars < 50:
        print(
            f"GAGAL_REPLAN: Insufficient dataset (kept={len(kept)}, v2_kept={v2_kept}, etaling={total_etaling_chars})",
            flush=True,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
