import json
import re
import shutil
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

RAW_DIR = Path("/content/raw_flac")
DS_DIR = Path("/content/dataset")
WAVS_DIR = DS_DIR / "wavs"
OUT_DIR = Path("/content/out_ft_eval")
DRIVE_DS_DIR = Path("/content/drive/MyDrive/beng-voice/dataset_v1")

WAVS_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_DS_DIR.mkdir(parents=True, exist_ok=True)

STYLE_MAP = {
    "bagian1.flac": "natural",
    "bagian2.flac": "tenang",
    "bagian3.flac": "tegas",
    "bagian4.flac": "natural",
    "bagian5.flac": "natural",
    "suarabeng-bonus.flac": "natural",
    "suarabeng-natual.flac": "natural",
    "suarabeng-tenang.flac": "tenang",
    "suarabeng-tegas.flac": "tegas",
    "suarabeng2.flac": "natural",
    "suarabeng.flac": "natural",
}

SR = 16000


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+([,.;:?!])", r"\1", text)
    return text


def split_long_segment(seg, max_sec: float = 12.5) -> list[dict]:
    """Split a rare single segment > max_sec using Whisper word timestamps."""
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
    """Merge Whisper segments into 5.0-12.5s natural utterance chunks."""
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


def main() -> int:
    print("=== PREPARE DATASET: LOADING WHISPER LARGE-V3-TURBO ===", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    kept = []
    rejected = []
    per_source = {}
    total_raw_sec = 0.0
    utt_idx = 0

    for fname, style in STYLE_MAP.items():
        fpath = RAW_DIR / fname
        if not fpath.exists():
            raise FileNotFoundError(f"Missing expected audio: {fpath}")

        # Load via librosa to avoid faster-whisper PyAV decode issues
        audio_16k, _ = librosa.load(str(fpath), sr=SR, mono=True)
        audio_16k = audio_16k.astype(np.float32)
        raw_dur = float(len(audio_16k) / SR)
        total_raw_sec += raw_dur

        segs_iter, _ = whisper.transcribe(
            audio_16k,
            language="id",
            beam_size=5,
            word_timestamps=True,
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

            # Trim excessive edge silence keeping 0.06s margin
            _, trim_idx = librosa.effects.trim(clip, top_db=32)
            t0 = max(0, int(trim_idx[0]) - int(0.06 * SR))
            t1 = min(len(clip), int(trim_idx[1]) + int(0.06 * SR))
            clip = clip[t0:t1].copy()

            dur = float(len(clip) / SR)
            txt = ch["text"]
            words_only = re.findall(r"[a-zA-Z0-9]+", txt)
            wpm = (len(words_only) / dur) * 60.0 if dur > 0 else 0.0

            reason = None
            if dur < 3.5 or dur > 14.5:
                reason = f"duration_{dur:.2f}s"
            elif ch["avg_logprob"] < -0.75:
                reason = f"low_logprob_{ch['avg_logprob']:.2f}"
            elif ch["no_speech_prob"] > 0.50:
                reason = f"no_speech_{ch['no_speech_prob']:.2f}"
            elif len(txt) < 15 or len(words_only) < 4:
                reason = f"short_text_{len(words_only)}w"
            elif wpm < 65.0 or wpm > 225.0:
                reason = f"wpm_{wpm:.1f}"

            if reason is not None:
                src_rej += 1
                rejected.append({"source": fname, "style": style, "reason": reason, "dur": round(dur, 2), "text": txt})
                continue

            peak = float(np.max(np.abs(clip))) if len(clip) else 0.0
            if peak > 0.95:
                clip = clip * (0.95 / peak)

            utt_idx += 1
            utt_id = f"utt_{utt_idx:04d}"
            wav_path = WAVS_DIR / f"{utt_id}.wav"
            sf.write(str(wav_path), clip, SR, subtype="PCM_16")

            row = {
                "id": utt_id,
                "wav_path": str(wav_path),
                "text": txt,
                "style": style,
                "duration_sec": round(dur, 3),
                "wpm": round(wpm, 1),
                "avg_logprob": round(ch["avg_logprob"], 4),
                "source": fname,
            }
            kept.append(row)
            src_kept += 1

        per_source[fname] = {
            "style": style,
            "raw_sec": round(raw_dur, 2),
            "kept": src_kept,
            "rejected": src_rej,
        }
        print(f"  {fname:22s} [{style:7s}] raw={raw_dur:6.1f}s -> kept={src_kept:2d} rej={src_rej:2d}", flush=True)

    meta_path = DS_DIR / "metadata.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    style_breakdown = {}
    for st in ("tenang", "natural", "tegas"):
        rows = [r for r in kept if r["style"] == st]
        style_breakdown[st] = {
            "clips": len(rows),
            "duration_sec": round(sum(r["duration_sec"] for r in rows), 2),
        }

    kept_dur = round(sum(r["duration_sec"] for r in kept), 2)
    wpms = [r["wpm"] for r in kept] if kept else [0.0]
    summary = {
        "total_raw_files": len(STYLE_MAP),
        "total_raw_duration_sec": round(total_raw_sec, 2),
        "total_raw_duration_min": round(total_raw_sec / 60.0, 2),
        "kept_clips": len(kept),
        "rejected_clips": len(rejected),
        "kept_duration_sec": kept_dur,
        "kept_duration_min": round(kept_dur / 60.0, 2),
        "style_breakdown": style_breakdown,
        "wpm_stats": {
            "min": round(float(min(wpms)), 1),
            "median": round(float(np.median(wpms)), 1),
            "max": round(float(max(wpms)), 1),
        },
        "per_source": per_source,
        "sample_transcripts": [
            {"id": r["id"], "style": r["style"], "dur": r["duration_sec"], "wpm": r["wpm"], "text": r["text"]}
            for r in kept[:10]
        ],
        "rejected_samples": rejected[:15],
    }

    sum_path = OUT_DIR / "dataset_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(meta_path, DRIVE_DS_DIR / "metadata.jsonl")
    shutil.copy2(sum_path, DRIVE_DS_DIR / "dataset_summary.json")

    print(
        f"DATASET_READY: kept={len(kept)} clips ({kept_dur/60:.2f} min), "
        f"rejected={len(rejected)}, styles={style_breakdown}",
        flush=True,
    )
    if len(kept) < 40 or kept_dur < 300.0:
        print(f"GAGAL: Insufficient clean dataset (kept={len(kept)}, dur={kept_dur}s)", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
