import difflib
import json
import re
import time
from pathlib import Path

import librosa
import numpy as np
from faster_whisper import WhisperModel

REF_WAV = "/content/ref-universal.wav"
OUT_DIR = Path("/content/out")

SENTENCES = [
    "Halo teman-teman! Pernah nggak merasa hari berjalan begitu cepat, padahal banyak hal kecil yang belum sempat kita syukuri?",
    "Sebenarnya, perubahan besar dalam hidup jarang datang secara tiba-tiba; ia tumbuh dari kebiasaan sederhana yang kita jaga setiap hari.",
    "Ketika pikiran mulai terasa penuh, cobalah berhenti sejenak, tarik napas pelan, lalu fokus pada satu langkah paling penting di depan mata.",
    "Kalau teman-teman punya cara sendiri untuk menjaga semangat tetap stabil, silakan tulis di kolom komentar, ya — sampai jumpa di pembahasan berikutnya!",
]


def normalize_text(text: str) -> str:
    text = text.lower()
    text = text.replace("—", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def word_similarity(ref: str, hyp: str) -> float:
    r = ref.split()
    h = hyp.split()
    if not r:
        return 1.0 if not h else 0.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return max(0.0, 1.0 - (dp[-1] / len(r)))


def measure_pitch(wav_path: str) -> dict:
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration = float(len(y) / sr)
    f0, _, _ = librosa.pyin(y, fmin=60.0, fmax=350.0, sr=sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) < 5:
        return {
            "duration_sec": round(duration, 2),
            "voiced_frames": int(len(valid)),
            "p10_hz": None,
            "p50_hz": None,
            "p90_hz": None,
            "range_semitone": 0.0,
        }
    p10 = float(np.percentile(valid, 10))
    p50 = float(np.percentile(valid, 50))
    p90 = float(np.percentile(valid, 90))
    semitones = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {
        "duration_sec": round(duration, 2),
        "voiced_frames": int(len(valid)),
        "p10_hz": round(p10, 2),
        "p50_hz": round(p50, 2),
        "p90_hz": round(p90, 2),
        "range_semitone": round(semitones, 2),
    }


def main() -> int:
    t0 = time.time()
    print("=== STAGE 3 (FIXED): ASR GATE + PITCH GATE ===", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    def transcribe(path: str) -> str:
        # Load audio via librosa as 16kHz float32 numpy array to bypass PyAV open() kwarg mismatch
        audio_16k, _ = librosa.load(path, sr=16000, mono=True)
        audio_16k = audio_16k.astype(np.float32)
        segments, _ = whisper.transcribe(audio_16k, language="id", beam_size=5, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments).strip()

    ref_transcript = transcribe(REF_WAV)
    ref_pitch = measure_pitch(REF_WAV)
    print(f"REF transcript: {ref_transcript}", flush=True)
    print(f"REF pitch: {ref_pitch}", flush=True)

    results = []
    all_pass = True
    for idx, text in enumerate(SENTENCES, 1):
        wav_file = f"kalimat_{idx:02d}.wav"
        wav_path = str(OUT_DIR / wav_file)
        hyp = transcribe(wav_path)
        ref_n = normalize_text(text)
        hyp_n = normalize_text(hyp)
        char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
        w_sim = round(word_similarity(ref_n, hyp_n), 4)
        pitch = measure_pitch(wav_path)
        asr_pass = char_sim >= 0.85
        pitch_pass = (pitch["range_semitone"] or 0.0) >= 5.0
        row_pass = asr_pass and pitch_pass
        if not row_pass:
            all_pass = False

        item = {
            "index": idx,
            "target_text": text,
            "wav_file": wav_file,
            "asr_text": hyp,
            "char_similarity": char_sim,
            "word_similarity": w_sim,
            "pitch": pitch,
            "pass_asr_085": asr_pass,
            "pass_pitch_5st": pitch_pass,
            "pass_all": row_pass,
        }
        results.append(item)
        print(
            f"  [#{idx}] char_sim={char_sim:.4f} word_sim={w_sim:.4f} "
            f"pitch={pitch['range_semitone']:.2f}st (p10={pitch['p10_hz']}, p90={pitch['p90_hz']}) "
            f"PASS={row_pass}",
            flush=True,
        )
        print(f"       ASR: {hyp}", flush=True)

    combined_mp3 = OUT_DIR / "gabungan_universal_64k.mp3"
    summary = {
        "model": "ChatterboxTTS + grandhigh/Chatterbox-TTS-Indonesian (t3_cfg.safetensors)",
        "params": {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "pause_sec": 0.35},
        "ref_wav": "ref-universal.wav",
        "ref_transcript": ref_transcript,
        "ref_pitch": ref_pitch,
        "combined_wav": "gabungan_universal.wav",
        "combined_mp3": combined_mp3.name,
        "combined_mp3_bytes": combined_mp3.stat().st_size if combined_mp3.exists() else 0,
        "gate_elapsed_sec": round(time.time() - t0, 2),
        "all_gates_passed": all_pass,
        "sentences": results,
    }
    eval_json = OUT_DIR / "eval_results.json"
    eval_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL_GATES_PASSED={all_pass} gate_elapsed={summary['gate_elapsed_sec']}s", flush=True)
    print("SELESAI_SEMUA", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
