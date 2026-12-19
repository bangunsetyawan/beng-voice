import difflib
import gc
import json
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
OUT_DIR = Path("/content/out_abc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNKS = [
    "Teman-teman, coba perhatikan satu hal yang sering luput dari keseharian kita: hampir semua keputusan penting justru diambil saat kita sedang lelah dan terburu-buru.",
    "Padahal, kalau kita mau memberi jeda sebentar saja, cara pandang kita berubah total — dan hasilnya jauh lebih jernih dari yang kita kira.",
]
FULL_TEXT = " ".join(CHUNKS)

STYLES = [
    {
        "id": "A_tenang",
        "label": "A - Tenang (Reflektif / Santai)",
        "exaggeration": 0.35,
        "cfg_weight": 0.32,
        "temperature": 0.72,
        "pause_sec": 0.55,
    },
    {
        "id": "B_natural",
        "label": "B - Natural (Ngobrol Hangat)",
        "exaggeration": 0.52,
        "cfg_weight": 0.50,
        "temperature": 0.80,
        "pause_sec": 0.38,
    },
    {
        "id": "C_tegas",
        "label": "C - Tegas (Hook / Penekanan Kuat)",
        "exaggeration": 0.75,
        "cfg_weight": 0.62,
        "temperature": 0.85,
        "pause_sec": 0.25,
    },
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
        return {"duration_sec": round(duration, 2), "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
    p10 = float(np.percentile(valid, 10))
    p50 = float(np.percentile(valid, 50))
    p90 = float(np.percentile(valid, 90))
    semitones = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {
        "duration_sec": round(duration, 2),
        "p10_hz": round(p10, 2),
        "p50_hz": round(p50, 2),
        "p90_hz": round(p90, 2),
        "range_semitone": round(semitones, 2),
    }


def to_mp3_64k(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-ac", "1", "-b:a", "64k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def main() -> int:
    t0 = time.time()
    print("=== STAGE 1: LOAD CHATTERBOX + INDONESIAN T3 ===", flush=True)
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device="cuda")
    ckpt_path = hf_hub_download("grandhigh/Chatterbox-TTS-Indonesian", "t3_cfg.safetensors")
    state = load_file(ckpt_path, device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    model.t3.load_state_dict(state, strict=False)
    model.t3.eval()
    sr = int(model.sr)

    print("=== STAGE 2: SYNTHESIZE A / B / C STYLES ===", flush=True)
    all_tracks = []
    gap_between_styles = np.zeros(int(1.2 * sr), dtype=np.float32)
    records = []

    for idx, st in enumerate(STYLES):
        torch.manual_seed(101)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(101)

        ts = time.time()
        parts = []
        pause = np.zeros(int(st["pause_sec"] * sr), dtype=np.float32)
        for ci, chunk in enumerate(CHUNKS):
            wav_tensor = model.generate(
                text=chunk,
                audio_prompt_path=REF_WAV,
                exaggeration=st["exaggeration"],
                cfg_weight=st["cfg_weight"],
                temperature=st["temperature"],
            )
            arr = wav_tensor.squeeze().detach().cpu().numpy().astype(np.float32)
            # Soft peak guard to avoid clipping on high exaggeration
            peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
            if peak > 0.98:
                arr = arr * (0.98 / peak)
            parts.append(arr)
            if ci < len(CHUNKS) - 1:
                parts.append(pause)

        full_audio = np.concatenate(parts)
        wav_path = OUT_DIR / f"{st['id']}.wav"
        mp3_path = OUT_DIR / f"{st['id']}_64k.mp3"
        sf.write(str(wav_path), full_audio, sr)
        mp3_bytes = to_mp3_64k(wav_path, mp3_path)

        dur = len(full_audio) / sr
        words = len(normalize_text(FULL_TEXT).split())
        wpm = round((words / dur) * 60.0, 1) if dur > 0 else 0.0
        dt = round(time.time() - ts, 2)
        print(f"  [{st['id']}] dur={dur:.2f}s wpm={wpm} gen={dt}s mp3={mp3_bytes}B", flush=True)

        records.append({
            **st,
            "wav_file": wav_path.name,
            "mp3_file": mp3_path.name,
            "mp3_bytes": mp3_bytes,
            "duration_sec": round(dur, 2),
            "wpm": wpm,
            "gen_time_sec": dt,
        })
        all_tracks.append(full_audio)
        if idx < len(STYLES) - 1:
            all_tracks.append(gap_between_styles)

    comp_audio = np.concatenate(all_tracks)
    comp_wav = OUT_DIR / "ABC_perbandingan.wav"
    comp_mp3 = OUT_DIR / "ABC_perbandingan_64k.mp3"
    sf.write(str(comp_wav), comp_audio, sr)
    comp_mp3_bytes = to_mp3_64k(comp_wav, comp_mp3)
    print(f"Saved comparison: {comp_mp3.name} ({len(comp_audio)/sr:.2f}s, {comp_mp3_bytes}B)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== STAGE 3: ASR + PITCH GATES ===", flush=True)
    from faster_whisper import WhisperModel

    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")
    ref_n = normalize_text(FULL_TEXT)

    for rec in records:
        wav_path = str(OUT_DIR / rec["wav_file"])
        audio_16k, _ = librosa.load(wav_path, sr=16000, mono=True)
        segments, _ = whisper.transcribe(audio_16k.astype(np.float32), language="id", beam_size=5, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segments).strip()
        hyp_n = normalize_text(hyp)
        char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
        w_sim = round(word_similarity(ref_n, hyp_n), 4)
        pitch = measure_pitch(wav_path)
        rec["asr_text"] = hyp
        rec["char_similarity"] = char_sim
        rec["word_similarity"] = w_sim
        rec["pitch"] = pitch
        rec["pass_asr_085"] = char_sim >= 0.85
        rec["pass_pitch_5st"] = (pitch["range_semitone"] or 0.0) >= 5.0
        print(
            f"  [{rec['id']}] dur={rec['duration_sec']}s wpm={rec['wpm']} "
            f"char_sim={char_sim:.4f} word_sim={w_sim:.4f} "
            f"pitch={pitch['range_semitone']:.2f}st (p10={pitch['p10_hz']}, p50={pitch['p50_hz']}, p90={pitch['p90_hz']})",
            flush=True,
        )

    summary = {
        "text_chunks": CHUNKS,
        "full_text": FULL_TEXT,
        "comparison_mp3": comp_mp3.name,
        "comparison_mp3_bytes": comp_mp3_bytes,
        "elapsed_sec": round(time.time() - t0, 2),
        "styles": records,
    }
    (OUT_DIR / "abc_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SELESAI_SEMUA elapsed={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
