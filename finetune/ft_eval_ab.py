import difflib
import gc
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

REFS_DIR = Path("/content/refs")
FT_CKPT = Path("/content/beng_t3_v1.safetensors")
OUT_DIR = Path("/content/out_ft_eval")
DRIVE_EVAL_DIR = Path("/content/drive/MyDrive/beng-voice/eval_v1")

OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_EVAL_DIR.mkdir(parents=True, exist_ok=True)

STYLE_PARAMS = {
    "tenang": {"ref": str(REFS_DIR / "ref-tenang.wav"), "exaggeration": 0.36, "cfg_weight": 0.36, "temperature": 0.72},
    "natural": {"ref": str(REFS_DIR / "ref-natural.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.78},
    "narator": {"ref": str(REFS_DIR / "ref-narator.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.76},
    "tegas": {"ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.72, "cfg_weight": 0.60, "temperature": 0.78},
}

AB_SEGMENTS = [
    ("narator", "Pernah enggak ya, kita merasa hari berjalan terlalu cepat, padahal sebenarnya perhatian kitalah yang terus terpecah sejak pagi?", 0.55),
    ("tenang", "Ketika ritme diturunkan sejenak, pikiran yang tadinya penuh mulai menemukan celah untuk melihat persoalan secara jauh lebih jernih.", 0.60),
    ("tegas", "Faktanya, tidak sesederhana itu! Rencana sehebat apa pun tidak akan berarti apa-apa tanpa langkah kecil yang konsisten setiap hari!", 0.55),
    ("natural", "Di sisi lain, kebiasaan kecil yang dijaga terus-menerus, meskipun terlihat sepele di awal, perlahan membentuk hasil yang bertahan jauh lebih lama.", 0.0),
]

CUSTOM_TEXT = "Pada akhirnya, kecepatan hanyalah sebuah alat. Yang jauh lebih menentukan adalah ketenangan untuk memilih arah yang tepat."

CUSTOM_PRESETS = [
    {"name": "tenang_pelan", "ref": str(REFS_DIR / "ref-tenang.wav"), "exaggeration": 0.35, "cfg_weight": 0.35, "temperature": 0.72, "speed": 0.94, "pitch_st": -0.5},
    {"name": "narator_standar", "ref": str(REFS_DIR / "ref-narator.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.76, "speed": 1.00, "pitch_st": 0.0},
    {"name": "tegas_berenergi", "ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.75, "cfg_weight": 0.62, "temperature": 0.78, "speed": 1.04, "pitch_st": 0.5},
    {"name": "short_tiktok_padat", "ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.70, "cfg_weight": 0.65, "temperature": 0.78, "speed": 1.10, "pitch_st": 0.5},
]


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
    dur = float(len(y) / sr)
    f0, _, _ = librosa.pyin(y, fmin=60.0, fmax=350.0, sr=sr)
    valid = f0[~np.isnan(f0)]
    if len(valid) < 5:
        return {"duration_sec": round(dur, 2), "p10_hz": None, "p50_hz": None, "p90_hz": None, "range_semitone": 0.0}
    p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
    st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {"duration_sec": round(dur, 2), "p10_hz": round(p10, 2), "p50_hz": round(p50, 2), "p90_hz": round(p90, 2), "range_semitone": round(st, 2)}


def has_rubberband() -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return "rubberband" in (p.stdout + p.stderr)


def apply_prosody_dsp(in_wav: Path, out_wav: Path, sr: int, speed: float, pitch_st: float, use_rb: bool) -> str:
    if abs(speed - 1.0) < 1e-3 and abs(pitch_st) < 1e-3:
        shutil.copy2(in_wav, out_wav)
        return "identity"

    if use_rb:
        pitch_ratio = 2.0 ** (pitch_st / 12.0)
        flt = f"rubberband=pitch={pitch_ratio:.5f}:tempo={speed:.4f}:formant=preserved"
        subprocess.run(["ffmpeg", "-y", "-i", str(in_wav), "-af", flt, str(out_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"rubberband({flt})"

    if abs(pitch_st) < 1e-3:
        flt = f"atempo={speed:.4f}"
        subprocess.run(["ffmpeg", "-y", "-i", str(in_wav), "-af", flt, str(out_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"ffmpeg({flt})"

    pitch_ratio = 2.0 ** (pitch_st / 12.0)
    atempo_val = speed / pitch_ratio
    flt = f"asetrate={sr * pitch_ratio:.2f},aresample={sr},atempo={atempo_val:.4f}"
    subprocess.run(["ffmpeg", "-y", "-i", str(in_wav), "-af", flt, str(out_wav)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return f"asetrate_fallback({flt})"


def export_lufs14_mp3(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ac", "1", "-b:a", "64k", str(mp3_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def synth(model, text: str, ref: str, exag: float, cfg: float, temp: float, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(text=text, audio_prompt_path=ref, exaggeration=exag, cfg_weight=cfg, temperature=temp)
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def main() -> int:
    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel

    use_rb = has_rubberband()
    print(f"=== EVAL A/B: loading Chatterbox (rubberband={use_rb}) ===", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    zs_path = hf_hub_download("grandhigh/Chatterbox-TTS-Indonesian", "t3_cfg.safetensors")
    zs_state = load_file(zs_path, device="cuda")
    if "model" in zs_state and isinstance(zs_state["model"], dict):
        zs_state = zs_state["model"]
    model.t3.load_state_dict(zs_state, strict=False)
    model.t3.eval()
    sr = int(model.sr)

    # 1) Zero-Shot synthesis
    print("=== SYNTHESIZING ZERO-SHOT SEGMENTS ===", flush=True)
    zs_arrays, zs_meta = [], []
    for i, (style, text, pause_after) in enumerate(AB_SEGMENTS, 1):
        p = STYLE_PARAMS[style]
        arr = synth(model, text, p["ref"], p["exaggeration"], p["cfg_weight"], p["temperature"], seed=400 + i)
        wp = OUT_DIR / f"zs_seg_{i:02d}_{style}.wav"
        sf.write(str(wp), arr, sr)
        zs_arrays.append((arr, pause_after))
        zs_meta.append({"index": i, "style": style, "text": text, "wav_file": wp.name, "duration_sec": round(len(arr) / sr, 2)})

    # 2) Swap to Fine-Tuned beng_t3_v1
    print("=== SWAPPING TO FINE-TUNED beng_t3_v1 ===", flush=True)
    ft_state = load_file(str(FT_CKPT), device="cuda")
    model.t3.load_state_dict(ft_state, strict=False)
    model.t3.eval()

    ft_arrays, ft_meta = [], []
    for i, (style, text, pause_after) in enumerate(AB_SEGMENTS, 1):
        p = STYLE_PARAMS[style]
        arr = synth(model, text, p["ref"], p["exaggeration"], p["cfg_weight"], p["temperature"], seed=400 + i)
        wp = OUT_DIR / f"ft_seg_{i:02d}_{style}.wav"
        sf.write(str(wp), arr, sr)
        ft_arrays.append((arr, pause_after))
        ft_meta.append({"index": i, "style": style, "text": text, "wav_file": wp.name, "duration_sec": round(len(arr) / sr, 2)})

    # 3) Custom prosody showcase on Fine-Tuned
    print("=== SYNTHESIZING 4 CUSTOM PROSODY PRESETS ===", flush=True)
    custom_arrays, custom_meta = [], []
    for idx, pr in enumerate(CUSTOM_PRESETS, 1):
        arr = synth(model, CUSTOM_TEXT, pr["ref"], pr["exaggeration"], pr["cfg_weight"], pr["temperature"], seed=510)
        raw_wp = OUT_DIR / f"custom_{idx:02d}_{pr['name']}_raw.wav"
        dsp_wp = OUT_DIR / f"custom_{idx:02d}_{pr['name']}.wav"
        sf.write(str(raw_wp), arr, sr)
        dsp_used = apply_prosody_dsp(raw_wp, dsp_wp, sr, pr["speed"], pr["pitch_st"], use_rb)
        y_dsp, sr_dsp = librosa.load(str(dsp_wp), sr=sr, mono=True)
        dur_dsp = float(len(y_dsp) / sr_dsp)
        custom_arrays.append(y_dsp.astype(np.float32))
        custom_meta.append({
            "name": pr["name"],
            "speed": pr["speed"],
            "pitch_st": pr["pitch_st"],
            "exaggeration": pr["exaggeration"],
            "cfg_weight": pr["cfg_weight"],
            "dsp_used": dsp_used,
            "wav_file": dsp_wp.name,
            "duration_sec": round(dur_dsp, 2),
        })

    # Stitch MP3s
    def stitch(pairs):
        buf = []
        for arr, gap in pairs:
            buf.append(arr)
            if gap > 0:
                buf.append(np.zeros(int(gap * sr), dtype=np.float32))
        return np.concatenate(buf)

    zs_wav = OUT_DIR / "ab_zeroshot.wav"
    ft_wav = OUT_DIR / "ab_finetuned.wav"
    sf.write(str(zs_wav), stitch(zs_arrays), sr)
    sf.write(str(ft_wav), stitch(ft_arrays), sr)
    zs_mp3 = OUT_DIR / "ab_zeroshot_64k.mp3"
    ft_mp3 = OUT_DIR / "ab_finetuned_64k.mp3"
    export_lufs14_mp3(zs_wav, zs_mp3)
    export_lufs14_mp3(ft_wav, ft_mp3)

    gap_intra = np.zeros(int(0.8 * sr), dtype=np.float32)
    gap_inter = np.zeros(int(1.4 * sr), dtype=np.float32)
    interleaved = []
    for k in range(len(AB_SEGMENTS)):
        interleaved.extend([zs_arrays[k][0], gap_intra, ft_arrays[k][0]])
        if k + 1 < len(AB_SEGMENTS):
            interleaved.append(gap_inter)
    ab_wav = OUT_DIR / "ab_perbandingan_langsung.wav"
    ab_mp3 = OUT_DIR / "ab_perbandingan_langsung_64k.mp3"
    sf.write(str(ab_wav), np.concatenate(interleaved), sr)
    export_lufs14_mp3(ab_wav, ab_mp3)

    gap_cust = np.zeros(int(1.2 * sr), dtype=np.float32)
    cust_buf = []
    for k, arr in enumerate(custom_arrays):
        cust_buf.append(arr)
        if k + 1 < len(custom_arrays):
            cust_buf.append(gap_cust)
    cust_wav = OUT_DIR / "custom_kontrol_demo.wav"
    cust_mp3 = OUT_DIR / "custom_kontrol_demo_64k.mp3"
    sf.write(str(cust_wav), np.concatenate(cust_buf), sr)
    export_lufs14_mp3(cust_wav, cust_mp3)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    # 4) Automated ASR + Pitch gates
    print("=== RUNNING ASR & PITCH GATES ===", flush=True)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    def eval_wav(wp: Path, target_text: str) -> dict:
        audio_16k, _ = librosa.load(str(wp), sr=16000, mono=True)
        segs, _ = whisper.transcribe(audio_16k.astype(np.float32), language="id", beam_size=5, vad_filter=False)
        hyp = " ".join(s.text.strip() for s in segs).strip()
        ref_n, hyp_n = normalize_text(target_text), normalize_text(hyp)
        char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
        w_sim = round(word_similarity(ref_n, hyp_n), 4)
        pitch = measure_pitch(str(wp))
        dur = pitch["duration_sec"] or 1.0
        wpm = round((len(ref_n.split()) / dur) * 60.0, 1)
        return {
            "asr_text": hyp,
            "char_similarity": char_sim,
            "word_similarity": w_sim,
            "wpm": wpm,
            "pitch": pitch,
            "pass_asr_085": char_sim >= 0.85,
            "pass_pitch_5st": (pitch["range_semitone"] or 0.0) >= 5.0,
        }

    for item in zs_meta:
        item.update(eval_wav(OUT_DIR / item["wav_file"], item["text"]))
        print(f"  ZS[{item['index']}:{item['style']}] char={item['char_similarity']:.4f} word={item['word_similarity']:.4f} st={item['pitch']['range_semitone']:.2f}", flush=True)

    for item in ft_meta:
        item.update(eval_wav(OUT_DIR / item["wav_file"], item["text"]))
        print(f"  FT[{item['index']}:{item['style']}] char={item['char_similarity']:.4f} word={item['word_similarity']:.4f} st={item['pitch']['range_semitone']:.2f}", flush=True)

    for item in custom_meta:
        item.update(eval_wav(OUT_DIR / item["wav_file"], CUSTOM_TEXT))
        print(f"  CUSTOM[{item['name']}] wpm={item['wpm']} p50={item['pitch']['p50_hz']}Hz char={item['char_similarity']:.4f} st={item['pitch']['range_semitone']:.2f}", flush=True)

    results = {
        "elapsed_sec": round(time.time() - t0, 2),
        "rubberband_available": use_rb,
        "custom_text": CUSTOM_TEXT,
        "zero_shot_segments": zs_meta,
        "finetuned_segments": ft_meta,
        "custom_presets": custom_meta,
        "outputs": [zs_mp3.name, ft_mp3.name, ab_mp3.name, cust_mp3.name],
    }
    res_path = OUT_DIR / "ft_eval_results.json"
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    for fn in [zs_mp3.name, ft_mp3.name, ab_mp3.name, cust_mp3.name, "ft_eval_results.json", "dataset_summary.json", "training_history.json"]:
        p = OUT_DIR / fn
        if p.exists():
            shutil.copy2(p, DRIVE_EVAL_DIR / fn)

    print(f"SELESAI_SEMUA eval_sec={results['elapsed_sec']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
