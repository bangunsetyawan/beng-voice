import difflib
import gc
import json
import os
import re
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REF_WAV = "/content/ref-universal.wav"
OUT_DIR = Path("/content/out")
OUT_DIR.mkdir(parents=True, exist_ok=True)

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
    # Levenshtein distance on word list
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            cost = 0 if rw == hw else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    wer = dp[-1] / len(r)
    return max(0.0, 1.0 - wer)


def measure_pitch(wav_path: str) -> dict:
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration = float(len(y) / sr)
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=60.0, fmax=350.0, sr=sr
    )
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
    print("=== STAGE 1: LOAD CHATTERBOX + INDONESIAN T3 ===", flush=True)
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device="cuda")
    ckpt_path = hf_hub_download(
        repo_id="grandhigh/Chatterbox-TTS-Indonesian",
        filename="t3_cfg.safetensors",
    )
    print(f"Downloaded checkpoint: {ckpt_path}", flush=True)
    state = load_file(ckpt_path, device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    load_res = model.t3.load_state_dict(state, strict=False)
    print(
        f"Loaded t3_cfg.safetensors: missing={len(load_res.missing_keys)}, "
        f"unexpected={len(load_res.unexpected_keys)}",
        flush=True,
    )
    model.t3.eval()

    sr = int(model.sr)
    print(f"Model sample rate: {sr}", flush=True)

    print("=== STAGE 2: SYNTHESIZE 4 UNIVERSAL SENTENCES ===", flush=True)
    wav_chunks = []
    pause = np.zeros(int(0.35 * sr), dtype=np.float32)
    gen_records = []

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    for idx, text in enumerate(SENTENCES, 1):
        ts = time.time()
        wav_tensor = model.generate(
            text=text,
            audio_prompt_path=REF_WAV,
            exaggeration=0.5,
            cfg_weight=0.5,
            temperature=0.8,
        )
        audio_np = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
        out_wav = OUT_DIR / f"kalimat_{idx:02d}.wav"
        sf.write(str(out_wav), audio_np, sr)
        dt = time.time() - ts
        dur = len(audio_np) / sr
        print(f"  [#{idx}] dur={dur:.2f}s gen={dt:.2f}s -> {out_wav.name}", flush=True)
        gen_records.append({
            "index": idx,
            "target_text": text,
            "wav_file": out_wav.name,
            "gen_time_sec": round(dt, 2),
        })
        wav_chunks.append(audio_np)
        if idx < len(SENTENCES):
            wav_chunks.append(pause)

    combined = np.concatenate(wav_chunks)
    combined_wav = OUT_DIR / "gabungan_universal.wav"
    sf.write(str(combined_wav), combined, sr)

    combined_mp3 = OUT_DIR / "gabungan_universal_64k.mp3"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(combined_wav),
            "-ac", "1", "-b:a", "64k", str(combined_mp3),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print(
        f"Saved combined: {combined_wav.name} ({len(combined)/sr:.2f}s) "
        f"& {combined_mp3.name} ({combined_mp3.stat().st_size} bytes)",
        flush=True,
    )

    # Free Chatterbox VRAM before loading Whisper
    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== STAGE 3: ASR GATE (FASTER-WHISPER) + PITCH GATE ===", flush=True)
    from faster_whisper import WhisperModel

    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    def transcribe(path: str) -> str:
        segments, _ = whisper.transcribe(path, language="id", beam_size=5, vad_filter=False)
        return " ".join(seg.text.strip() for seg in segments).strip()

    ref_transcript = transcribe(REF_WAV)
    ref_pitch = measure_pitch(REF_WAV)
    print(f"REF transcript: {ref_transcript}", flush=True)
    print(f"REF pitch: {ref_pitch}", flush=True)

    results = []
    all_pass = True
    for rec in gen_records:
        wav_path = str(OUT_DIR / rec["wav_file"])
        hyp = transcribe(wav_path)
        ref_n = normalize_text(rec["target_text"])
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
            **rec,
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
            f"  [#{rec['index']}] char_sim={char_sim:.4f} word_sim={w_sim:.4f} "
            f"pitch={pitch['range_semitone']:.2f}st (p10={pitch['p10_hz']}, p90={pitch['p90_hz']}) "
            f"PASS={row_pass}",
            flush=True,
        )
        print(f"       ASR: {hyp}", flush=True)

    summary = {
        "model": "ChatterboxTTS + grandhigh/Chatterbox-TTS-Indonesian (t3_cfg.safetensors)",
        "params": {"exaggeration": 0.5, "cfg_weight": 0.5, "temperature": 0.8, "pause_sec": 0.35},
        "t3_load_missing_keys": len(load_res.missing_keys),
        "t3_load_unexpected_keys": len(load_res.unexpected_keys),
        "sample_rate": sr,
        "ref_wav": "ref-universal.wav",
        "ref_transcript": ref_transcript,
        "ref_pitch": ref_pitch,
        "combined_wav": combined_wav.name,
        "combined_mp3": combined_mp3.name,
        "combined_mp3_bytes": combined_mp3.stat().st_size,
        "elapsed_sec": round(time.time() - t0, 2),
        "all_gates_passed": all_pass,
        "sentences": results,
    }
    eval_json = OUT_DIR / "eval_results.json"
    eval_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL_GATES_PASSED={all_pass} elapsed={summary['elapsed_sec']}s", flush=True)
    print("SELESAI_SEMUA", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
