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

BANK_DIR = Path("/content")
OUT_DIR = Path("/content/out_bank_test")
OUT_DIR.mkdir(parents=True, exist_ok=True)

STYLE_CFG = {
    "tenang": {
        "ref": str(BANK_DIR / "ref-tenang.wav"),
        "exaggeration": 0.38,
        "cfg_weight": 0.36,
        "temperature": 0.72,
    },
    "natural": {
        "ref": str(BANK_DIR / "ref-natural.wav"),
        "exaggeration": 0.52,
        "cfg_weight": 0.50,
        "temperature": 0.78,
    },
    "tegas": {
        "ref": str(BANK_DIR / "ref-tegas.wav"),
        "exaggeration": 0.72,
        "cfg_weight": 0.58,
        "temperature": 0.80,
    },
}

MINI_SCRIPT = [
    ("tegas", "Halo teman-teman! Pernah nggak merasa kita sudah sibuk dari pagi sampai malam, tapi hasilnya tetap terasa jalan di tempat?", 0.45),
    ("natural", "Biasanya, penyebabnya bukan karena kita kurang berusaha. Sering kali kita cuma terlalu banyak menumpuk rencana, tanpa benar-benar menuntaskan satu hal paling penting lebih dulu.", 0.55),
    ("tenang", "Coba pelankan ritmenya sebentar saja. Tarik napas, rapikan prioritas, dan beri ruang bagi diri sendiri untuk bekerja dengan kepala yang lebih jernih.", 0.55),
    ("natural", "Kalau teman-teman punya kebiasaan kecil yang paling membantu menjaga fokus setiap hari, silakan tulis di kolom komentar ya — sampai jumpa di pembahasan berikutnya!", 0.0),
]

COMPARE_TEXT = "Kalau kita mau berhenti sejenak dan melihat polanya dengan jernih, keputusan yang kita ambil hari ini bakal jauh lebih matang."


def normalize_text(text: str) -> str:
    text = text.lower().replace("—", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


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


def measure_pitch(wav_path: str) -> dict:
    y, sr = librosa.load(wav_path, sr=None, mono=True)
    duration = float(len(y) / sr)
    f0, _, _ = librosa.pyin(y, fmin=60.0, fmax=350.0, sr=sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) < 5:
        return {"duration_sec": round(duration, 2), "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
    p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
    st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {
        "duration_sec": round(duration, 2),
        "p10_hz": round(p10, 2),
        "p50_hz": round(p50, 2),
        "p90_hz": round(p90, 2),
        "range_semitone": round(st, 2),
    }


def export_youtube_audio(wav_path: Path, norm_wav: Path, mp3_path: Path) -> int:
    # Normalize to YouTube -14 LUFS mono + export 64k MP3
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(wav_path),
            "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
            "-ac", "1", "-c:a", "pcm_s16le", str(norm_wav),
        ],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(norm_wav), "-ac", "1", "-b:a", "64k", str(mp3_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def synth_one(model, text: str, style: str, seed: int) -> np.ndarray:
    cfg = STYLE_CFG[style]
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(
        text=text,
        audio_prompt_path=cfg["ref"],
        exaggeration=cfg["exaggeration"],
        cfg_weight=cfg["cfg_weight"],
        temperature=cfg["temperature"],
    )
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def main() -> int:
    t0 = time.time()
    print("=== STAGE 1: MEASURE 3 REFERENCE BASELINES ===", flush=True)
    ref_stats = {}
    for k, cfg in STYLE_CFG.items():
        ref_stats[k] = measure_pitch(cfg["ref"])
        print(f"  REF[{k}]: {ref_stats[k]}", flush=True)

    print("=== STAGE 2: LOAD CHATTERBOX + INDONESIAN T3 ===", flush=True)
    from chatterbox.tts import ChatterboxTTS

    model = ChatterboxTTS.from_pretrained(device="cuda")
    ckpt_path = hf_hub_download("grandhigh/Chatterbox-TTS-Indonesian", "t3_cfg.safetensors")
    state = load_file(ckpt_path, device="cuda")
    if "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    model.t3.load_state_dict(state, strict=False)
    model.t3.eval()
    sr = int(model.sr)

    print("=== STAGE 3: SYNTHESIZE MINI NARRATION (4 SEGMENTS) ===", flush=True)
    mini_arrays = []
    mini_meta = []
    for idx, (style, text, pause_after) in enumerate(MINI_SCRIPT, 1):
        ts = time.time()
        arr = synth_one(model, text, style, seed=200 + idx)
        wav_p = OUT_DIR / f"seg_{idx:02d}_{style}.wav"
        sf.write(str(wav_p), arr, sr)
        dur = len(arr) / sr
        print(f"  [seg_{idx:02d}_{style}] dur={dur:.2f}s gen={time.time()-ts:.2f}s", flush=True)
        mini_arrays.append((arr, pause_after))
        mini_meta.append({"index": idx, "style": style, "text": text, "wav_file": wav_p.name, "duration_sec": round(dur, 2)})

    print("=== STAGE 4: SYNTHESIZE 3-REF COMPARISON (SAME TEXT) ===", flush=True)
    comp_arrays = []
    comp_meta = []
    for style in ("tenang", "natural", "tegas"):
        ts = time.time()
        arr = synth_one(model, COMPARE_TEXT, style, seed=303)
        wav_p = OUT_DIR / f"cmp_{style}.wav"
        sf.write(str(wav_p), arr, sr)
        dur = len(arr) / sr
        words = len(normalize_text(COMPARE_TEXT).split())
        wpm = round((words / dur) * 60.0, 1) if dur > 0 else 0.0
        print(f"  [cmp_{style}] dur={dur:.2f}s wpm={wpm} gen={time.time()-ts:.2f}s", flush=True)
        comp_arrays.append(arr)
        comp_meta.append({"style": style, "wav_file": wav_p.name, "duration_sec": round(dur, 2), "wpm": wpm})

    # Stitch mini narration + YouTube -14 LUFS normalization
    stitched = []
    for arr, pause_after in mini_arrays:
        stitched.append(arr)
        if pause_after > 0:
            stitched.append(np.zeros(int(pause_after * sr), dtype=np.float32))
    mini_raw = OUT_DIR / "mini_narasi_raw.wav"
    mini_norm = OUT_DIR / "mini_narasi_3gaya_lufs14.wav"
    mini_mp3 = OUT_DIR / "mini_narasi_3gaya_64k.mp3"
    sf.write(str(mini_raw), np.concatenate(stitched), sr)
    mini_mp3_bytes = export_youtube_audio(mini_raw, mini_norm, mini_mp3)

    # Stitch 3-ref comparison with 1.2s gap + YouTube -14 LUFS
    gap = np.zeros(int(1.2 * sr), dtype=np.float32)
    cmp_raw = OUT_DIR / "perbandingan_3ref_raw.wav"
    cmp_norm = OUT_DIR / "perbandingan_3ref_lufs14.wav"
    cmp_mp3 = OUT_DIR / "perbandingan_3ref_64k.mp3"
    sf.write(str(cmp_raw), np.concatenate([comp_arrays[0], gap, comp_arrays[1], gap, comp_arrays[2]]), sr)
    cmp_mp3_bytes = export_youtube_audio(cmp_raw, cmp_norm, cmp_mp3)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print("=== STAGE 5: ASR + PITCH GATES ===", flush=True)
    from faster_whisper import WhisperModel

    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    def eval_file(wav_path: str, target_text: str) -> dict:
        audio_16k, _ = librosa.load(wav_path, sr=16000, mono=True)
        segs, _ = whisper.transcribe(audio_16k.astype(np.float32), language="id", beam_size=5, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        ref_n, hyp_n = normalize_text(target_text), normalize_text(hyp)
        char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
        w_sim = round(word_similarity(ref_n, hyp_n), 4)
        pitch = measure_pitch(wav_path)
        return {
            "asr_text": hyp,
            "char_similarity": char_sim,
            "word_similarity": w_sim,
            "pitch": pitch,
            "pass_asr_085": char_sim >= 0.85,
            "pass_pitch_5st": (pitch["range_semitone"] or 0.0) >= 5.0,
        }

    for item in mini_meta:
        ev = eval_file(str(OUT_DIR / item["wav_file"]), item["text"])
        item.update(ev)
        print(
            f"  MINI[{item['index']}:{item['style']}] char={ev['char_similarity']:.4f} "
            f"word={ev['word_similarity']:.4f} pitch={ev['pitch']['range_semitone']:.2f}st "
            f"(p50={ev['pitch']['p50_hz']}Hz)",
            flush=True,
        )

    for item in comp_meta:
        ev = eval_file(str(OUT_DIR / item["wav_file"]), COMPARE_TEXT)
        item.update(ev)
        print(
            f"  CMP[{item['style']}] dur={item['duration_sec']}s wpm={item['wpm']} "
            f"char={ev['char_similarity']:.4f} word={ev['word_similarity']:.4f} "
            f"pitch={ev['pitch']['range_semitone']:.2f}st (p50={ev['pitch']['p50_hz']}Hz)",
            flush=True,
        )

    summary = {
        "ref_baselines": ref_stats,
        "mini_narration_mp3": mini_mp3.name,
        "mini_narration_mp3_bytes": mini_mp3_bytes,
        "comparison_3ref_mp3": cmp_mp3.name,
        "comparison_3ref_mp3_bytes": cmp_mp3_bytes,
        "compare_text": COMPARE_TEXT,
        "elapsed_sec": round(time.time() - t0, 2),
        "mini_segments": mini_meta,
        "comparison_styles": comp_meta,
    }
    (OUT_DIR / "bank_test_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"SELESAI_SEMUA elapsed={summary['elapsed_sec']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
