import datetime
import difflib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file

sys.path.insert(0, "/content")
from text_normalizer import build_eval_alias_map, normalize_for_tts  # noqa: E402

LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
CKPT_DIR = Path("/content/ckpt_v4")
OUT_DIR = Path("/content/out_ft_v4")
REFS_DIR = Path("/content/refs")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_EVAL_DIR = Path("/content/drive/MyDrive/beng-voice/eval_v4")
DRIVE_TESTS_DIR = Path("/content/drive/MyDrive/beng-voice/tests")

V31_MODEL_PATH = DRIVE_MODELS_DIR / "beng_t3_v3_1.safetensors"
FINAL_MODEL_PATH = DRIVE_MODELS_DIR / "beng_t3_v4.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_TESTS_DIR.mkdir(parents=True, exist_ok=True)

# 30 brand-new held-out evaluation sentences (6 categories x 5 sentences; zero overlap with v2 6-sentence set)
EVAL_V4_SENTENCES = [
    # 1. mengalir_jeda (5)
    ("mengalir_jeda", "Begini polanya, saat proyek teknis mulai membesar, kebiasaan mencatat konfigurasi justru menjadi penyelamat utama."),
    ("mengalir_jeda", "Tunggu sebentar, sebelum kita menyalahkan perangkat keras, coba periksa dulu alur kabel dan catu dayanya."),
    ("mengalir_jeda", "Banyak orang bilang, yang penting cepat jadi, padahal perbaikan tambal sulam selalu memakan waktu lebih panjang."),
    ("mengalir_jeda", "Ada tiga hal yang wajib dicek: pertama jalur data, kedua kestabilan daya, dan ketiga cadangan berkas."),
    ("mengalir_jeda", "Jeda yang pas bukan tanda ragu, melainkan ruang napas agar pendengar mudah menangkap inti penjelasan kita."),
    # 2. tanya_huruf_h (5)
    ("tanya_huruf_h", "Apakah keahlian teknis saja cukup kalau perhatian terhadap detail kecil masih sering terlewat?"),
    ("tanya_huruf_h", "Pernah enggak kepikiran, kenapa pengaturan sederhana bisa membuat layanan jaringan bertahan lebih lama?"),
    ("tanya_huruf_h", "Apakah kita benar benar memahami cara kerja sistem ini, atau baru sekadar hafal urutan kliknya?"),
    ("tanya_huruf_h", "Kalau kebutuhan pengguna meningkat perlahan bulan depan, apakah kapasitas server lama masih berhasil menampung?"),
    ("tanya_huruf_h", "Kita mau memilih cara instan yang rawan error, atau jalur rapi yang stabil untuk jangka panjang?"),
    # 3. seru_penekanan (5)
    ("seru_penekanan", "Hati hati di langkah ini, jangan langsung menimpa berkas arsip lama sebelum salinannya terverifikasi!"),
    ("seru_penekanan", "Ingat baik baik, bukan seberapa canggih alatnya, tapi seberapa disiplin kita menguji hasilnya!"),
    ("seru_penekanan", "Sekali saja cadangan data hilang tanpa salinan, pekerjaan berhari hari bisa lenyap dalam hitungan detik!"),
    ("seru_penekanan", "Uji dulu di kondisi nyata, baca log-nya dengan teliti, baru kita terapkan ke server produksi!"),
    ("seru_penekanan", "Rapi di persiapan, hemat di sumber daya, dan tuntas di pengujian sampai semua indikator benar benar hijau!"),
    # 4. datar_angka_ip (5)
    ("datar_angka_ip", "Hasil uji menunjukkan waktu respon 32,5 milidetik melewati 8 hop dengan kehilangan paket 0%."),
    ("datar_angka_ip", "Layanan lokal berjalan pada alamat 192.168.0.1:8080 sedangkan panel pantau aktif di port 8090."),
    ("datar_angka_ip", "Anggaran pengadaan komponen jaringan mencapai Rp 150.000 dengan estimasi pakai pada tahun 2027 hingga 2030."),
    ("datar_angka_ip", "Prosesor empat inti berkecepatan 3,7 GHz dan memori 8 GB mencatat loudness -14 LUFS secara stabil."),
    ("datar_angka_ip", "Penguatan suara dada sebesar +4,1 dB diterapkan di rentang 80–220 Hz dengan bitrate 128 kbps."),
    # 5. kontras_etaling (5)
    ("kontras_etaling", "Hal sepele seperti estimasi jeda dan susunan kode memang sering membuat hasil akhir sangat berbeda."),
    ("kontras_etaling", "Di era otomatisasi dan AI, metode kerja efektif jauh lebih menghemat energi daripada bekerja terus menerus."),
    ("kontras_etaling", "Dalam waktu pendek, kebiasaan lama perlahan tergeser oleh sistem baru yang sederhana namun presisi."),
    ("kontras_etaling", "Paket konfigurasi teknis dan referensi suara sebaiknya selesai dicek sebelum sore hari tiba."),
    ("kontras_etaling", "Sementara layanan berjalan sederhana di latar belakang, ide baru tetap kita evaluasi dengan kepala dingin."),
    # 6. tkj_tutorial (5)
    ("tkj_tutorial", "Buka router MikroTik lalu periksa pembagian VLAN, DHCP, DNS, dan jalur gateway sebelum tes traceroute."),
    ("tkj_tutorial", "Klik menu setting di dashboard WordPress, bersihkan cache browser, lalu lakukan backup file konfigurasi."),
    ("tkj_tutorial", "Pastikan kontainer Docker dan sinkronisasi GitHub serta Gitea sudah online sebelum menjalankan skrip Python."),
    ("tkj_tutorial", "Kalau muncul pesan error setelah update, coba logout dulu, periksa link default, lalu restart perangkat."),
    ("tkj_tutorial", "Untuk konten YouTube dan Shorts, jaga ritme narasi serta kualitas audio sebelum export dari CapCut."),
]

CAT_TO_PRESET = {
    "mengalir_jeda": "narator_hidup_v4",
    "tanya_huruf_h": "tanya_jawab_v4",
    "seru_penekanan": "tegas_v4",
    "datar_angka_ip": "datar_informatif_v4",
    "kontras_etaling": "narator_hidup_v4",
    "tkj_tutorial": "narator_hidup_v4",
}

AUDITION_AB_INDICES = [0, 5, 10, 15, 20, 25]  # 1 per category

AUDITION_4GAYA = [
    (
        "narator_hidup_v4",
        "Banyak orang mengira pekerjaan teknis selalu soal teori rumit. Padahal di lapangan, masalah yang sering bikin macet justru datang dari hal kecil yang terlewat di awal.",
    ),
    (
        "tegas_v4",
        "Ingat baik baik, bukan seberapa cepat kita memulai yang paling menentukan, tapi seberapa rapi kita menutup detail terakhirnya! Uji dulu di kondisi nyata sebelum dipakai rutin!",
    ),
    (
        "datar_informatif_v4",
        "Pada pengujian pertama, waktu respon tercatat 32,5 milidetik lewat 8 hop menuju alamat 192.168.0.1:8080. Setelah jalur dirapikan, rata ratanya turun menjadi 19,2 milidetik dengan kehilangan paket 0%.",
    ),
    (
        "tanya_jawab_v4",
        "Pernah enggak kepikiran, kenapa keahlian teknis saja belum cukup kalau perhatian terhadap detail sepele masih terlewat? Jawabannya sederhana, karena detail kecil itulah yang menjaga sistem tetap stabil setiap hari.",
    ),
]


def eval_norm(text: str, alias_map: dict[str, str]) -> str:
    t = text.lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    t = t.replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for src, dst in alias_map.items():
        if src and dst and src in t:
            t = re.sub(rf"(?<!\w){re.escape(src)}(?!\w)", dst, t)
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


def measure_prosody_arr(y: np.ndarray, sr: int) -> dict:
    dur = float(len(y) / sr)
    hop = 256
    f0 = librosa.yin(y, fmin=65.0, fmax=330.0, sr=sr, frame_length=1024, hop_length=hop)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    rms_thr = float(np.percentile(rms, 25)) if n > 4 else 0.005
    valid_mask = np.isfinite(f0) & (f0 > 68.0) & (f0 < 320.0) & (rms > max(rms_thr, 0.003))
    valid = f0[valid_mask]
    if len(valid) < 5:
        return {"duration_sec": round(dur, 2), "p50_hz": None, "range_semitone": 0.0, "end_slope_st": 0.0, "rms_db": -99.0}
    p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
    st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    tail_frames = max(3, int(round(0.45 * sr / hop)))
    tail_valid = f0[-tail_frames:][valid_mask[-tail_frames:]]
    end_slope = float(12.0 * np.log2(float(np.median(tail_valid)) / p50)) if (len(tail_valid) >= 3 and p50 > 0) else 0.0
    rms_db = float(20.0 * np.log10(max(float(np.sqrt(np.mean(y * y))), 1e-7)))
    return {
        "duration_sec": round(dur, 2),
        "p50_hz": round(p50, 2),
        "range_semitone": round(st, 2),
        "end_slope_st": round(end_slope, 2),
        "rms_db": round(rms_db, 2),
    }


def estimate_vowel_formants_lpc(y: np.ndarray, sr: int) -> dict:
    """Estimate median F1/F2 (Hz) across high-energy voiced windows using librosa.lpc."""
    try:
        y16 = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
        y16 = librosa.effects.preemphasis(y16.astype(np.float64), coef=0.97)
        win = int(0.032 * 16000)
        hop = int(0.016 * 16000)
        f1s, f2s = [], []
        rms_all = librosa.feature.rms(y=y16, frame_length=win, hop_length=hop)[0]
        thr = float(np.percentile(rms_all, 60)) if len(rms_all) else 0.01
        for i in range(0, len(y16) - win, hop):
            seg = y16[i : i + win]
            if float(np.sqrt(np.mean(seg * seg))) < thr:
                continue
            seg = seg * np.hamming(win)
            a = librosa.lpc(seg, order=18)
            roots = np.roots(a)
            roots = roots[np.imag(roots) >= 0.01]
            ang = np.arctan2(np.imag(roots), np.real(roots))
            freqs = sorted(ang * (16000.0 / (2.0 * np.pi)))
            bw = -0.5 * (16000.0 / (2.0 * np.pi)) * np.log(np.abs(roots) + 1e-9)
            cand = [f for f, b in zip(ang * (16000.0 / (2.0 * np.pi)), bw) if 220.0 <= f <= 3000.0 and b < 450.0]
            cand.sort()
            if len(cand) >= 2 and 250.0 <= cand[0] <= 900.0 and 850.0 <= cand[1] <= 2600.0:
                f1s.append(float(cand[0]))
                f2s.append(float(cand[1]))
        if not f1s:
            return {"f1_hz": None, "f2_hz": None, "frames": 0}
        return {"f1_hz": round(float(np.median(f1s)), 1), "f2_hz": round(float(np.median(f2s)), 1), "frames": len(f1s)}
    except Exception:
        return {"f1_hz": None, "f2_hz": None, "frames": 0}


def speaker_cosine(ve, wav_arr: np.ndarray, src_sr: int, ref_emb: np.ndarray) -> float:
    w16 = librosa.resample(wav_arr, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else wav_arr
    emb = ve.embeds_from_wavs([w16.astype(np.float32)], sample_rate=16000)[0]
    denom = float(np.linalg.norm(emb) * np.linalg.norm(ref_emb))
    return round(float(np.dot(emb, ref_emb) / denom), 4) if denom > 0 else 0.0


def synth_clip(model, text: str, ref: str, exag: float, cfg: float, temp: float, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(text=text, audio_prompt_path=ref, exaggeration=exag, cfg_weight=cfg, temperature=temp)
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def score_asr(whisper, arr: np.ndarray, src_sr: int, target_text: str, alias_map: dict[str, str]) -> tuple[str, float, float]:
    audio_16k = librosa.resample(arr, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else arr
    segs, _ = whisper.transcribe(audio_16k.astype(np.float32), language="id", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs).strip()
    hyp_expanded = normalize_for_tts(hyp, LEXICON_PATH, for_training=False, apply_etaling=False)
    ref_n = eval_norm(target_text, alias_map)
    hyp_n = eval_norm(hyp_expanded, alias_map)
    return hyp, round(word_similarity(ref_n, hyp_n), 4), round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)


def export_mp3(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-i", str(wav_path), "-ac", "1", "-b:a", "128k", str(mp3_path)],
        check=True,
    )
    return mp3_path.stat().st_size


def load_t3_strict(model, ckpt_path: str):
    if hasattr(model.t3, "patched_model"):
        model.t3.patched_model = None
    if hasattr(model.t3, "compiled"):
        model.t3.compiled = False
    st = load_file(ckpt_path, device="cuda")
    if "model" in st and isinstance(st["model"], dict):
        st = st["model"]
    inc = model.t3.load_state_dict(st, strict=False)
    real_missing = [k for k in inc.missing_keys if not k.startswith("patched_model.")]
    if real_missing:
        raise RuntimeError(f"Missing keys loading {ckpt_path}: {real_missing[:8]}")
    model.t3.eval()


def eval_sentence_set(model, whisper, sr: int, sentences: list[tuple[str, str]], seeds: list[int], presets_cfg: dict, ref_emb: np.ndarray, alias_map: dict[str, str], label: str) -> dict:
    by_cat: dict[str, list[dict]] = {}
    all_recs = []
    for s_idx, (cat, raw_s) in enumerate(sentences):
        pname = CAT_TO_PRESET[cat]
        p = presets_cfg["presets"][pname]
        ref_path = str(REFS_DIR / Path(p["ref"]).name)
        tts_s = normalize_for_tts(raw_s, LEXICON_PATH, for_training=False, apply_etaling=True)
        exag = float(p["exaggeration"]) + (0.10 if "?" in raw_s else (0.12 if "!" in raw_s else 0.0))
        exag = min(0.92, exag)
        for sd_i, seed in enumerate(seeds):
            arr = synth_clip(model, tts_s, ref_path, exag, float(p["cfg_weight"]), float(p["temperature"]), seed=seed + s_idx * 17)
            hyp, ws, cs = score_asr(whisper, arr, sr, tts_s, alias_map)
            pm = measure_prosody_arr(arr, sr)
            scos = speaker_cosine(model.ve, arr, sr, ref_emb)
            rec = {
                "idx": s_idx,
                "cat": cat,
                "seed": seed + s_idx * 17,
                "raw_text": raw_s,
                "tts_text": tts_s,
                "asr_text": hyp,
                "word_sim": ws,
                "char_sim": cs,
                "spk_cos": scos,
                **pm,
            }
            by_cat.setdefault(cat, []).append(rec)
            all_recs.append(rec)
        if len(seeds) == 1:
            r0 = all_recs[-1]
            print(f"  [{label}] {cat:15s} w={r0['word_sim']:.3f} cos={r0['spk_cos']:.3f} st={r0['range_semitone']:.2f} slope={r0['end_slope_st']:+.2f}", flush=True)

    cat_summary = {}
    for cat, recs in by_cat.items():
        cat_summary[cat] = {
            "n": len(recs),
            "mean_word_sim": round(float(np.mean([r["word_sim"] for r in recs])), 4),
            "mean_char_sim": round(float(np.mean([r["char_sim"] for r in recs])), 4),
            "mean_spk_cos": round(float(np.mean([r["spk_cos"] for r in recs])), 4),
            "mean_pitch_st": round(float(np.mean([r["range_semitone"] for r in recs])), 2),
            "mean_p50_hz": round(float(np.mean([r["p50_hz"] for r in recs if r["p50_hz"]])), 2),
            "mean_end_slope_st": round(float(np.mean([r["end_slope_st"] for r in recs])), 2),
        }

    q_slopes = [r["end_slope_st"] for r in by_cat.get("tanya_huruf_h", [])]
    q_slope_mean = round(float(np.mean(q_slopes)), 3) if q_slopes else 0.0
    agg = {
        "n_clips": len(all_recs),
        "mean_word_sim": round(float(np.mean([r["word_sim"] for r in all_recs])), 4),
        "mean_char_sim": round(float(np.mean([r["char_sim"] for r in all_recs])), 4),
        "mean_spk_cos": round(float(np.mean([r["spk_cos"] for r in all_recs])), 4),
        "mean_pitch_st": round(float(np.mean([r["range_semitone"] for r in all_recs])), 2),
        "mean_p50_hz": round(float(np.mean([r["p50_hz"] for r in all_recs if r["p50_hz"]])), 2),
        "question_f0_end_slope_st": q_slope_mean,
        "by_category": cat_summary,
    }
    return agg


def check_exag_monotonicity(model, sr: int, ref_path: str) -> dict:
    probe = "Kalau kita membiasakan diri memeriksa setiap detail kecil, hasilnya jauh lebih stabil dan rapi."
    tts_s = normalize_for_tts(probe, LEXICON_PATH, for_training=False, apply_etaling=True)
    a_low = synth_clip(model, tts_s, ref_path, 0.35, 0.55, 0.68, seed=9101)
    a_high = synth_clip(model, tts_s, ref_path, 0.75, 0.55, 0.68, seed=9101)
    p_low = measure_prosody_arr(a_low, sr)
    p_high = measure_prosody_arr(a_high, sr)
    return {
        "low_035_st": p_low["range_semitone"],
        "high_075_st": p_high["range_semitone"],
        "low_035_rms_db": p_low["rms_db"],
        "high_075_rms_db": p_high["rms_db"],
        "monotonic_pitch_ok": bool(p_high["range_semitone"] >= p_low["range_semitone"] - 0.3),
        "rms_delta_db": round(abs(p_high["rms_db"] - p_low["rms_db"]), 2),
    }


def main() -> int:
    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel

    cand_meta = json.loads((CKPT_DIR / "cand_meta_v4.json").read_text(encoding="utf-8"))
    presets_cfg = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    alias_map = build_eval_alias_map(LEXICON_PATH)

    print(f"=== EVAL V4: LOADING MODELS ({len(cand_meta['candidates'])} v4 candidates + v3.1 baseline) ===", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = int(model.sr)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    ref_main_path = REFS_DIR / "ref-v4-mengalir.wav"
    ref_wav16, _ = librosa.load(str(ref_main_path), sr=16000, mono=True)
    ref_emb = model.ve.embeds_from_wavs([ref_wav16.astype(np.float32)], sample_rate=16000)[0]

    # Stage A: 12-sentence stratified tournament (2 per category, 1 seed)
    tourney_sents = [EVAL_V4_SENTENCES[i] for base in range(0, 30, 5) for i in (base, base + 1)]
    eval_list = [
        {"role": "v3_1_baseline", "path": str(V31_MODEL_PATH), "epoch": 0.0, "is_candidate": False},
        *[{**c, "is_candidate": True} for c in cand_meta["candidates"]],
    ]

    print("=== STAGE A: 12-SENTENCE STRATIFIED TOURNAMENT ===", flush=True)
    tourney_results = []
    for c in eval_list:
        print(f"--- TOURNAMENT: {c['role']} (ep={c.get('epoch')}) ---", flush=True)
        load_t3_strict(model, c["path"])
        agg = eval_sentence_set(model, whisper, sr, tourney_sents, [7201], presets_cfg, ref_emb, alias_map, c["role"])
        mono = check_exag_monotonicity(model, sr, str(ref_main_path))
        q_rise_score = min(1.0, max(0.0, (agg["question_f0_end_slope_st"] + 1.5) / 4.0))
        score = round(
            0.40 * agg["mean_word_sim"]
            + 0.15 * agg["mean_char_sim"]
            + 0.20 * agg["mean_spk_cos"]
            + 0.15 * min(1.0, agg["mean_pitch_st"] / 6.5)
            + 0.10 * q_rise_score,
            4,
        )
        rec = {**c, **agg, "exag_monotonicity": mono, "tournament_score": score}
        tourney_results.append(rec)
        print(
            f"  >> {c['role']}: word={agg['mean_word_sim']:.4f} char={agg['mean_char_sim']:.4f} "
            f"spk_cos={agg['mean_spk_cos']:.4f} st={agg['mean_pitch_st']:.2f} "
            f"q_slope={agg['question_f0_end_slope_st']:+.2f}st score={score:.4f}",
            flush=True,
        )

    cands_only = [r for r in tourney_results if r["is_candidate"]]
    winner = max(cands_only, key=lambda r: (r["tournament_score"], r["mean_word_sim"], r["mean_spk_cos"]))
    print(f"=== WINNER V4: {winner['role']} (ep={winner['epoch']}, score={winner['tournament_score']}) ===", flush=True)

    # Save winner IMMEDIATELY to Drive BEFORE long 30x3 benchmark so model is safe even on disconnect
    shutil.copy2(winner["path"], FINAL_MODEL_PATH)
    final_bytes = FINAL_MODEL_PATH.stat().st_size
    if final_bytes < 1_000_000_000:
        raise RuntimeError(f"Final v4 model too small: {final_bytes} bytes")
    print(f"SAVED_TO_DRIVE: {FINAL_MODEL_PATH.name} ({final_bytes} bytes)", flush=True)

    # Stage B: Full 30-sentence x 3-seed head-to-head (v3.1 vs v4 winner) + Formant F1/F2 é vs e
    print("=== STAGE B: FULL 30-SENTENCE x 3-SEED BENCHMARK (v3.1 vs v4) ===", flush=True)
    bench_seeds = [8101, 8202, 8303]
    load_t3_strict(model, str(V31_MODEL_PATH))
    bench_v31 = eval_sentence_set(model, whisper, sr, EVAL_V4_SENTENCES, bench_seeds, presets_cfg, ref_emb, alias_map, "v3.1")
    print(
        f"  BENCH_V31 (90 clips): word={bench_v31['mean_word_sim']:.4f} char={bench_v31['mean_char_sim']:.4f} "
        f"spk_cos={bench_v31['mean_spk_cos']:.4f} st={bench_v31['mean_pitch_st']:.2f} q_slope={bench_v31['question_f0_end_slope_st']:+.2f}st",
        flush=True,
    )

    load_t3_strict(model, str(FINAL_MODEL_PATH))
    bench_v4 = eval_sentence_set(model, whisper, sr, EVAL_V4_SENTENCES, bench_seeds, presets_cfg, ref_emb, alias_map, "v4")
    print(
        f"  BENCH_V4  (90 clips): word={bench_v4['mean_word_sim']:.4f} char={bench_v4['mean_char_sim']:.4f} "
        f"spk_cos={bench_v4['mean_spk_cos']:.4f} st={bench_v4['mean_pitch_st']:.2f} q_slope={bench_v4['question_f0_end_slope_st']:+.2f}st",
        flush=True,
    )

    # Formant F1/F2 probe on é-taling vs e-pepet sentences
    probe_et = normalize_for_tts("Hal sepele memang tergeser oleh metode efektif dan energi estimasi kode.", LEXICON_PATH, for_training=False, apply_etaling=True)
    probe_ep = normalize_for_tts("Pekerjaan sederhana terus menerus berjalan perlahan sementara sekarang.", LEXICON_PATH, for_training=False, apply_etaling=True)
    formants = {}
    for m_label, m_path in [("v3_1", str(V31_MODEL_PATH)), ("v4", str(FINAL_MODEL_PATH))]:
        load_t3_strict(model, m_path)
        a_et = synth_clip(model, probe_et, str(ref_main_path), 0.66, 0.52, 0.70, seed=9301)
        a_ep = synth_clip(model, probe_ep, str(ref_main_path), 0.66, 0.52, 0.70, seed=9302)
        f_et = estimate_vowel_formants_lpc(a_et, sr)
        f_ep = estimate_vowel_formants_lpc(a_ep, sr)
        _, ws_et, _ = score_asr(whisper, a_et, sr, probe_et, alias_map)
        _, ws_ep, _ = score_asr(whisper, a_ep, sr, probe_ep, alias_map)
        formants[m_label] = {"etaling": {**f_et, "word_sim": ws_et}, "epepet": {**f_ep, "word_sim": ws_ep}}
    print(f"FORMANTS_LPC: {json.dumps(formants)}", flush=True)

    # Stage C: Render 2 Ear-Test Audition Packages (Raw WAV + MP3 128k)
    print("=== STAGE C: RENDERING EAR-TEST AUDITION PACKAGES ===", flush=True)
    gap_pair = np.zeros(int(1.0 * sr), dtype=np.float32)
    gap_sent = np.zeros(int(1.8 * sr), dtype=np.float32)

    ab_parts = []
    ab_items = []
    for k_idx, s_idx in enumerate(AUDITION_AB_INDICES):
        cat, raw_s = EVAL_V4_SENTENCES[s_idx]
        p = presets_cfg["presets"][CAT_TO_PRESET[cat]]
        ref_path = str(REFS_DIR / Path(p["ref"]).name)
        tts_s = normalize_for_tts(raw_s, LEXICON_PATH, for_training=False, apply_etaling=True)
        exag = min(0.92, float(p["exaggeration"]) + (0.10 if "?" in raw_s else (0.12 if "!" in raw_s else 0.0)))
        pair_info = {"cat": cat, "raw_text": raw_s, "tts_text": tts_s, "variants": {}}
        for m_i, (m_label, m_path) in enumerate([("v3_1", str(V31_MODEL_PATH)), ("v4", str(FINAL_MODEL_PATH))]):
            load_t3_strict(model, m_path)
            arr = synth_clip(model, tts_s, ref_path, exag, float(p["cfg_weight"]), float(p["temperature"]), seed=9500 + k_idx)
            hyp, ws, cs = score_asr(whisper, arr, sr, tts_s, alias_map)
            pm = measure_prosody_arr(arr, sr)
            ab_parts.append(arr)
            if m_i == 0:
                ab_parts.append(gap_pair)
            pair_info["variants"][m_label] = {"asr": hyp, "word_sim": ws, "dur": pm["duration_sec"], "st": pm["range_semitone"]}
        if k_idx + 1 < len(AUDITION_AB_INDICES):
            ab_parts.append(gap_sent)
        ab_items.append(pair_info)

    ab_wav = OUT_DIR / "audisi_v31_vs_v4_ab.wav"
    ab_mp3 = OUT_DIR / "audisi_v31_vs_v4_ab_128k.mp3"
    sf.write(str(ab_wav), np.concatenate(ab_parts), sr)
    ab_mp3_bytes = export_mp3(ab_wav, ab_mp3)

    # 4-style Blok A audition on v4
    load_t3_strict(model, str(FINAL_MODEL_PATH))
    g4_parts = []
    g4_items = []
    for g_idx, (pname, raw_para) in enumerate(AUDITION_4GAYA):
        p = presets_cfg["presets"][pname]
        ref_path = str(REFS_DIR / Path(p["ref"]).name)
        tts_s = normalize_for_tts(raw_para, LEXICON_PATH, for_training=False, apply_etaling=True)
        arr = synth_clip(model, tts_s, ref_path, float(p["exaggeration"]), float(p["cfg_weight"]), float(p["temperature"]), seed=9700 + g_idx)
        hyp, ws, cs = score_asr(whisper, arr, sr, tts_s, alias_map)
        pm = measure_prosody_arr(arr, sr)
        scos = speaker_cosine(model.ve, arr, sr, ref_emb)
        g4_parts.append(arr)
        if g_idx + 1 < len(AUDITION_4GAYA):
            g4_parts.append(gap_sent)
        g4_items.append({"preset": pname, "ref": Path(p["ref"]).name, "word_sim": ws, "spk_cos": scos, **pm, "asr": hyp})

    g4_wav = OUT_DIR / "audisi_v4_4gaya_blokA.wav"
    g4_mp3 = OUT_DIR / "audisi_v4_4gaya_blokA_128k.mp3"
    sf.write(str(g4_wav), np.concatenate(g4_parts), sr)
    g4_mp3_bytes = export_mp3(g4_wav, g4_mp3)

    # Verify all 5 archive+new models intact on Drive
    drive_models_status = {}
    for mname in ("beng_t3_v1.safetensors", "beng_t3_v2.safetensors", "beng_t3_v3.safetensors", "beng_t3_v3_1.safetensors", "beng_t3_v4.safetensors"):
        mp = DRIVE_MODELS_DIR / mname
        sz = mp.stat().st_size if mp.exists() else 0
        drive_models_status[mname] = sz
        if sz < 1_000_000_000:
            raise RuntimeError(f"Drive model check failed: {mname} size={sz}")

    word_delta = round(bench_v4["mean_word_sim"] - bench_v31["mean_word_sim"], 4)
    needs_ear_review = bool(word_delta < -0.03 or bench_v4["mean_spk_cos"] < 0.78)

    report = {
        "version": "v4",
        "winner": {k: v for k, v in winner.items() if k != "by_category"},
        "tournament": tourney_results,
        "benchmark_30x3": {"v3_1": bench_v31, "v4": bench_v4, "word_sim_delta": word_delta},
        "formants_lpc": formants,
        "needs_ear_review": needs_ear_review,
        "audition_ab": {"wav": ab_wav.name, "mp3": ab_mp3.name, "mp3_bytes": ab_mp3_bytes, "items": ab_items},
        "audition_4gaya": {"wav": g4_wav.name, "mp3": g4_mp3.name, "mp3_bytes": g4_mp3_bytes, "items": g4_items},
        "drive_models_bytes": drive_models_status,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    rep_path = OUT_DIR / "eval_v4_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "model_name": "beng_t3_v4",
        "version": "4.0.0",
        "parent_model": "beng_t3_v3_1.safetensors",
        "training_mode": "lora_r24_frozen_text_emb_etaling",
        "model_path": str(FINAL_MODEL_PATH),
        "model_bytes": final_bytes,
        "winner_role": winner["role"],
        "winner_epoch": winner["epoch"],
        "l2_ea_vs_e": winner.get("l2_ea_vs_e"),
        "benchmark_30x3_v4": {k: v for k, v in bench_v4.items() if k != "by_category"},
        "benchmark_30x3_v31": {k: v for k, v in bench_v31.items() if k != "by_category"},
        "word_sim_delta_vs_v31": word_delta,
        "needs_ear_review": needs_ear_review,
        "recommended_preset": "narator_hidup_v4",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    man_path = OUT_DIR / "beng_t3_v4_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.copy2(man_path, DRIVE_MODELS_DIR / man_path.name)
    shutil.copy2(rep_path, DRIVE_EVAL_DIR / rep_path.name)
    shutil.copy2(ab_mp3, DRIVE_EVAL_DIR / ab_mp3.name)
    shutil.copy2(g4_mp3, DRIVE_EVAL_DIR / g4_mp3.name)
    shutil.copy2(ab_mp3, DRIVE_TESTS_DIR / ab_mp3.name)
    shutil.copy2(g4_mp3, DRIVE_TESTS_DIR / g4_mp3.name)

    print(
        f"SELESAI_EVAL_V4 winner={winner['role']} ep={winner['epoch']} bytes={final_bytes} "
        f"v31_w={bench_v31['mean_word_sim']:.4f} v4_w={bench_v4['mean_word_sim']:.4f} "
        f"v4_cos={bench_v4['mean_spk_cos']:.4f} needs_ear_review={needs_ear_review} elapsed={report['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
