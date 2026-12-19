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
from safetensors.torch import load_file, save_file

sys.path.insert(0, "/content")
from text_normalizer import load_lexicon, normalize_for_tts, split_script_chunks  # noqa: E402

REFS_DIR = Path("/content/refs")
LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
DS_SUMMARY_PATH = Path("/content/out_ft_v2/dataset_summary_v2.json")
TRAIN_HIST_PATH = Path("/content/out_ft_v2/training_history_v2.json")
CAND_META_PATH = Path("/content/ckpt_candidates/cand_meta.json")
OUT_DIR = Path("/content/out_ft_v2")

DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_EVAL_DIR = Path("/content/drive/MyDrive/beng-voice/eval_v2")
V1_CKPT = DRIVE_MODELS_DIR / "beng_t3_v1.safetensors"
V2_DRIVE_CKPT = DRIVE_MODELS_DIR / "beng_t3_v2.safetensors"
V2_DRIVE_MANIFEST = DRIVE_MODELS_DIR / "beng_t3_v2_manifest.json"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_MODELS_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_EVAL_DIR.mkdir(parents=True, exist_ok=True)

STYLE_PARAMS = {
    "tenang": {"ref": str(REFS_DIR / "ref-tenang.wav"), "exaggeration": 0.36, "cfg_weight": 0.36, "temperature": 0.72, "speed": 0.96, "pitch_st": -0.3},
    "natural": {"ref": str(REFS_DIR / "ref-natural.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.76, "speed": 1.00, "pitch_st": 0.0},
    "narator": {"ref": str(REFS_DIR / "ref-narator.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.75, "speed": 1.00, "pitch_st": 0.0},
    "tegas": {"ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.72, "cfg_weight": 0.60, "temperature": 0.78, "speed": 1.03, "pitch_st": 0.4},
}

STRESS_TESTS = [
    ("narator", "Pernah enggak ya, kita merasa hari berjalan terlalu cepat, padahal perhatian kitalah yang terus terpecah sejak pagi?", 0.55),
    ("narator", "Sesekali, coba perhatikan hal-hal sepele yang terjadi terus-menerus. Perbedaan metode yang efektif dan melelahkan sebenarnya sangat sederhana.", 0.55),
    ("narator", "Sebagai contoh nyata, seorang tokoh membangun reputasi yang kokoh lewat proses kontrol dan evaluasi yang berbeda-beda di setiap konteks.", 0.55),
    ("tegas", "Faktanya, tidak sesederhana itu! Rencana sehebat apa pun tidak akan berarti apa-apa tanpa langkah kecil yang konsisten setiap hari!", 0.55),
    ("narator", "Kalau dipikir-pikir lagi, bukankah kita sering memotong-motong fokus hanya demi hal sepele yang sebenarnya enggak mendesak?", 0.55),
    ("tenang", "Pada akhirnya, pelankan langkah sejenak. Perubahan besar bergerak pelan-pelan, diam-diam, sampai hasilnya terasa nyata.", 0.0),
]

CUSTOM_TEXT = (
    "Pada akhirnya, metode sederhana yang dijalankan secara terus-menerus dan penuh kontrol "
    "akan membentuk fondasi yang kokoh, bukan sekadar hasil sesaat."
)

CUSTOM_PRESETS = [
    {"name": "tenang_pelan", "ref": str(REFS_DIR / "ref-tenang.wav"), "exaggeration": 0.35, "cfg_weight": 0.35, "temperature": 0.72, "speed": 0.94, "pitch_st": -0.5},
    {"name": "narator_standar", "ref": str(REFS_DIR / "ref-narator.wav"), "exaggeration": 0.50, "cfg_weight": 0.50, "temperature": 0.76, "speed": 1.00, "pitch_st": 0.0},
    {"name": "tegas_berenergi", "ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.75, "cfg_weight": 0.62, "temperature": 0.78, "speed": 1.04, "pitch_st": 0.5},
    {"name": "short_tiktok_padat", "ref": str(REFS_DIR / "ref-tegas.wav"), "exaggeration": 0.70, "cfg_weight": 0.65, "temperature": 0.78, "speed": 1.10, "pitch_st": 0.5},
]

LONGFORM_SECTIONS = [
    (
        "narator",
        "narator_standar",
        "Pernah enggak ya, kita merasa hari berjalan terlalu cepat, padahal daftar pekerjaan pokok di depan mata nyaris tidak berkurang sama sekali? "
        "Di era informasi yang terus bergerak tanpa henti, perhatian manusia menjadi sumber daya paling langka sekaligus paling mudah terpecah.\n\n"
        "Banyak orang mengira produktivitas ditentukan oleh seberapa lama mereka duduk di depan layar. "
        "Padahal, berbagai riset psikologi kognitif menunjukkan hal yang berbeda-beda: kualitas hasil kerja hampir selalu bergantung pada keutuhan fokus dalam satu blok waktu, bukan panjangnya jam kerja yang terpotong-potong."
    ),
    (
        "tenang",
        "tenang_pelan",
        "Sesekali, coba perhatikan pola kerja kita sendiri dari kejauhan. Setiap kali kita berpindah dari satu tugas ke tugas lain karena gangguan sepele, otak tidak langsung ikut berpindah pada detik yang sama. "
        "Sebagian energi mental tertinggal pada pekerjaan sebelumnya, sementara sisanya harus dipakai untuk beradaptasi ulang.\n\n"
        "Fenomena yang disebut residu perhatian ini terjadi terus-menerus, diam-diam menguras kejernihan berpikir sebelum hari mencapai tengah siang. "
        "Sebagai contoh nyata, seorang tokoh periset maupun kreator yang kokoh tidak mengandalkan kecepatan sesaat. Mereka menata metode kerja yang sederhana, memisahkan waktu riset dari waktu produksi, lalu menjaga kontrol penuh atas ritme eksekusi."
    ),
    (
        "tegas",
        "tegas_berenergi",
        "Faktanya, sistem kerja yang berantakan tidak bisa diperbaiki hanya dengan menambah daftar aplikasi atau menonton lebih banyak teori! "
        "Tanpa batasan yang jelas, metode sehebat apa pun bakal terasa bertele-tele dan berakhir kosong di tengah jalan!\n\n"
        "Kuncinya justru terletak pada keberanian memotong-motong proyek besar menjadi langkah kecil yang konkret dan langsung dikerjakan hari itu juga!"
    ),
    (
        "tenang",
        "tenang_pelan",
        "Pada akhirnya, kemajuan besar hampir tidak pernah lahir dari ledakan semangat satu malam. Ia tumbuh pelan-pelan, langkah demi langkah, lewat kebiasaan kecil yang dijaga konsisten.\n\n"
        "Pelankan langkah sejenak. Pilih satu hal pokok yang paling berdampak hari ini, dan selesaikan dengan tenang sampai tuntas."
    ),
]


def eval_norm(text: str) -> str:
    """Fair spelling-unified Indonesian normalizer for ASR scoring."""
    t = text.lower().replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"(\d+(?:[.,]\d+)?)\s*%", r"\1 persen", t)
    t = re.sub(r"\b(enggak|nggak|ngga|engga)\b", "enggak", t)
    t = re.sub(r"\b(gak|ga)\b", "gak", t)
    t = re.sub(r"\b(kayak|kaya)\b", "kayak", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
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
    return {"duration_sec": round(dur, 2), "p10_hz": round(p10, 2), "p50_hz": round(p50, 2), "p90_hz": round(p90, 2), "range_semitone": round(st, 2)}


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


def export_lufs14_mp3(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=11", "-ac", "1", "-b:a", "64k", str(mp3_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def synth_raw(model, text: str, ref: str, exag: float, cfg: float, temp: float, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(text=text, audio_prompt_path=ref, exaggeration=exag, cfg_weight=cfg, temperature=temp)
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def asr_score_arr(whisper, arr: np.ndarray, src_sr: int, target_text: str) -> dict:
    audio_16k = librosa.resample(arr, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else arr
    audio_16k = audio_16k.astype(np.float32)
    segs, _ = whisper.transcribe(audio_16k, language="id", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs).strip()
    ref_n, hyp_n = eval_norm(target_text), eval_norm(hyp)
    char_sim = round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)
    w_sim = round(word_similarity(ref_n, hyp_n), 4)
    pitch = measure_pitch_arr(arr, src_sr)
    dur = pitch["duration_sec"] or 1.0
    wpm = round((len(ref_n.split()) / dur) * 60.0, 1)
    return {
        "asr_text": hyp,
        "char_similarity": char_sim,
        "word_similarity": w_sim,
        "wpm": wpm,
        "pitch": pitch,
    }


def synth_sentence_with_chunks(
    model,
    whisper,
    sr: int,
    raw_text: str,
    base_params: dict,
    use_rb: bool,
    base_seed: int,
    max_attempts: int = 1,
    asr_target: float = 0.95,
    apply_base_dsp: bool = False,
) -> tuple[np.ndarray, dict]:
    chunks = split_script_chunks(raw_text, LEXICON_PATH)
    chunk_arrays = []
    chunk_metas = []

    for c_idx, ch in enumerate(chunks):
        exag = min(0.95, max(0.20, float(base_params["exaggeration"]) + float(ch["exag_delta"])))
        cfg = float(base_params["cfg_weight"])
        temp = float(base_params["temperature"])
        speed = float(ch["speed_mult"]) * (float(base_params.get("speed", 1.0)) if apply_base_dsp else 1.0)
        pitch_st = float(base_params.get("pitch_st", 0.0)) if apply_base_dsp else 0.0

        best_arr = None
        best_eval = None
        best_attempt = 1

        for att in range(max_attempts):
            seed = base_seed + c_idx * 17 + att * 101
            raw_arr = synth_raw(model, ch["tts_text"], base_params["ref"], exag, cfg, temp, seed)
            proc_arr, _ = apply_prosody_arr(raw_arr, sr, speed, pitch_st, use_rb, f"{base_seed}_{c_idx}_{att}")
            ev = asr_score_arr(whisper, proc_arr, sr, ch["tts_text"])
            if best_eval is None or (ev["word_similarity"], ev["char_similarity"]) > (best_eval["word_similarity"], best_eval["char_similarity"]):
                best_arr = proc_arr
                best_eval = ev
                best_attempt = att + 1
            if ev["word_similarity"] >= asr_target:
                break

        chunk_arrays.append(best_arr)
        if ch["recommended_pause"] > 0 and c_idx + 1 < len(chunks):
            chunk_arrays.append(np.zeros(int(ch["recommended_pause"] * sr), dtype=np.float32))
        chunk_metas.append({
            "tts_text": ch["tts_text"],
            "attempt_used": best_attempt,
            "exag_used": round(exag, 3),
            "speed_used": round(speed, 3),
            **best_eval,
        })

    combined = np.concatenate(chunk_arrays) if chunk_arrays else np.zeros(sr, dtype=np.float32)
    full_eval = asr_score_arr(whisper, combined, sr, raw_text)
    full_eval["chunks"] = chunk_metas
    return combined, full_eval


def main() -> int:
    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel

    use_rb = has_rubberband()
    lex_data = load_lexicon(LEXICON_PATH)
    presets_data = json.loads(PRESETS_PATH.read_text(encoding="utf-8")) if PRESETS_PATH.exists() else {}
    ds_summary = json.loads(DS_SUMMARY_PATH.read_text(encoding="utf-8")) if DS_SUMMARY_PATH.exists() else {}
    train_hist = json.loads(TRAIN_HIST_PATH.read_text(encoding="utf-8")) if TRAIN_HIST_PATH.exists() else {}

    print(f"=== EVAL V2: loading Chatterbox & Whisper (rubberband={use_rb}) ===", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = int(model.sr)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    # ------------------------------------------------------------------
    # PART A: Automated Phonetic Checkpoint Tournament
    # ------------------------------------------------------------------
    cand_raw = json.loads(CAND_META_PATH.read_text(encoding="utf-8"))["candidates"]
    by_epoch: dict[int, dict] = {}
    for c in cand_raw:
        ep = int(c["epoch"])
        if ep not in by_epoch:
            by_epoch[ep] = {**c, "roles": [c["role"]]}
        else:
            by_epoch[ep]["roles"].append(c["role"])

    unique_cands = list(by_epoch.values())
    print(f"=== PART A: TOURNAMENT ACROSS {len(unique_cands)} DISTINCT CANDIDATES ===", flush=True)
    tournament_rows = []
    for cand in unique_cands:
        roles_str = "+".join(cand["roles"])
        ckpt_path = Path(cand["path"])
        st_dict = load_file(str(ckpt_path), device="cuda")
        model.t3.load_state_dict(st_dict, strict=False)
        model.t3.eval()

        word_sims, char_sims, pitch_sts = [], [], []
        per_sent = []
        for idx, (style, raw_txt, _) in enumerate(STRESS_TESTS, 1):
            p = STYLE_PARAMS[style]
            _, ev = synth_sentence_with_chunks(
                model, whisper, sr, raw_txt, p, use_rb, base_seed=600 + idx, max_attempts=1, apply_base_dsp=False
            )
            word_sims.append(ev["word_similarity"])
            char_sims.append(ev["char_similarity"])
            pitch_sts.append(ev["pitch"]["range_semitone"] or 0.0)
            per_sent.append({
                "index": idx,
                "style": style,
                "word_similarity": ev["word_similarity"],
                "char_similarity": ev["char_similarity"],
                "pitch_st": ev["pitch"]["range_semitone"],
                "asr_text": ev["asr_text"],
            })

        mw = float(np.mean(word_sims))
        mc = float(np.mean(char_sims))
        mst = float(np.mean(pitch_sts))
        t_score = 0.70 * mw + 0.20 * mc + 0.10 * min(1.0, mst / 6.0)
        rec = {
            "epoch": cand["epoch"],
            "roles": cand["roles"],
            "roles_label": roles_str,
            "path": cand["path"],
            "val_loss_text": cand["val_loss_text"],
            "val_loss_speech": cand["val_loss_speech"],
            "val_loss_total": cand["val_loss_total"],
            "val_score": cand["val_score"],
            "mean_word_similarity": round(mw, 4),
            "mean_char_similarity": round(mc, 4),
            "mean_pitch_st": round(mst, 2),
            "tournament_score": round(t_score, 4),
            "sentences": per_sent,
        }
        tournament_rows.append(rec)
        print(
            f"  CAND ep={cand['epoch']:2d} [{roles_str}] word={mw:.4f} char={mc:.4f} "
            f"pitch={mst:.2f}st -> t_score={t_score:.4f}",
            flush=True,
        )

    winner = max(tournament_rows, key=lambda r: (r["tournament_score"], r["mean_word_similarity"], -r["val_score"]))
    print(f"WINNER: Epoch {winner['epoch']} ({winner['roles_label']}) t_score={winner['tournament_score']}", flush=True)

    # Promote winning checkpoint to Drive with rich safetensors metadata
    win_state = load_file(winner["path"], device="cpu")
    win_meta = {
        "model_name": "beng_t3_v2",
        "version": "2.0.0",
        "base_model": "grandhigh/Chatterbox-TTS-Indonesian",
        "selected_by": "phonetic_tournament",
        "winner_epoch": str(winner["epoch"]),
        "winner_roles": winner["roles_label"],
        "tournament_score": str(winner["tournament_score"]),
        "mean_word_similarity": str(winner["mean_word_similarity"]),
        "mean_char_similarity": str(winner["mean_char_similarity"]),
        "val_loss_text": str(winner["val_loss_text"]),
        "val_loss_speech": str(winner["val_loss_speech"]),
        "val_loss_total": str(winner["val_loss_total"]),
        "val_score": str(winner["val_score"]),
        "lexicon_version": str(lex_data.get("_version", "2.0.0")),
        "phonetic_rules_json": json.dumps(lex_data.get("phonetic_rules", {}), ensure_ascii=False),
        "recommended_presets_json": json.dumps(presets_data.get("presets", {}), ensure_ascii=False),
        "promoted_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    local_win_ckpt = Path("/content/beng_t3_v2.safetensors")
    save_file(win_state, str(local_win_ckpt), metadata=win_meta)
    shutil.copy2(local_win_ckpt, V2_DRIVE_CKPT)

    manifest = {
        "model_name": "beng_t3_v2",
        "version": "2.0.0",
        "drive_checkpoint_path": str(V2_DRIVE_CKPT),
        "drive_checkpoint_bytes": V2_DRIVE_CKPT.stat().st_size,
        "base_model": "grandhigh/Chatterbox-TTS-Indonesian",
        "selected_checkpoint": {
            "epoch": winner["epoch"],
            "roles": winner["roles"],
            "val_loss_text": winner["val_loss_text"],
            "val_loss_speech": winner["val_loss_speech"],
            "val_loss_total": winner["val_loss_total"],
            "val_score": winner["val_score"],
            "tournament_score": winner["tournament_score"],
            "mean_word_similarity": winner["mean_word_similarity"],
            "mean_char_similarity": winner["mean_char_similarity"],
            "mean_pitch_st": winner["mean_pitch_st"],
        },
        "tournament_candidates": [
            {k: v for k, v in r.items() if k != "sentences"} for r in tournament_rows
        ],
        "training_summary": {
            "gpu": train_hist.get("gpu"),
            "precision": train_hist.get("precision"),
            "base_lr": train_hist.get("base_lr"),
            "train_clips": train_hist.get("train_clips"),
            "val_clips": train_hist.get("val_clips"),
            "total_train_sec": train_hist.get("total_train_sec"),
        },
        "dataset_v2_summary": {
            "total_raw_files": ds_summary.get("total_raw_files"),
            "total_raw_duration_min": ds_summary.get("total_raw_duration_min"),
            "kept_clips": ds_summary.get("kept_clips"),
            "kept_duration_min": ds_summary.get("kept_duration_min"),
            "style_breakdown": ds_summary.get("style_breakdown"),
            "phonetic_coverage": ds_summary.get("phonetic_coverage"),
            "sources": list((ds_summary.get("per_source") or {}).keys()),
        },
        "pronunciation_lexicon_rules": lex_data,
        "voice_presets": presets_data,
    }
    man_local = OUT_DIR / "beng_t3_v2_manifest.json"
    man_local.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(man_local, V2_DRIVE_MANIFEST)

    sel_local = OUT_DIR / "checkpoint_selection_v2.json"
    sel_local.write_text(json.dumps({"winner": winner, "candidates": tournament_rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # PART B: Head-to-Head beng_t3_v1 vs beng_t3_v2 (Normalized + Auto-Retry)
    # ------------------------------------------------------------------
    print("=== PART B: V1 VS V2 HEAD-TO-HEAD COMPARISON ===", flush=True)
    v1_state = load_file(str(V1_CKPT), device="cuda")
    model.t3.load_state_dict(v1_state, strict=False)
    model.t3.eval()

    v1_arrays, v1_meta = [], []
    for i, (style, raw_txt, pause_after) in enumerate(STRESS_TESTS, 1):
        p = STYLE_PARAMS[style]
        arr, ev = synth_sentence_with_chunks(
            model, whisper, sr, raw_txt, p, use_rb, base_seed=700 + i, max_attempts=3, asr_target=0.95, apply_base_dsp=False
        )
        v1_arrays.append((arr, pause_after))
        v1_meta.append({"index": i, "style": style, "text": raw_txt, **ev})
        print(f"  V1[{i}:{style}] word={ev['word_similarity']:.4f} char={ev['char_similarity']:.4f} st={ev['pitch']['range_semitone']:.2f}", flush=True)

    v2_state_cuda = load_file(str(local_win_ckpt), device="cuda")
    model.t3.load_state_dict(v2_state_cuda, strict=False)
    model.t3.eval()

    v2_arrays, v2_meta = [], []
    for i, (style, raw_txt, pause_after) in enumerate(STRESS_TESTS, 1):
        p = STYLE_PARAMS[style]
        arr, ev = synth_sentence_with_chunks(
            model, whisper, sr, raw_txt, p, use_rb, base_seed=700 + i, max_attempts=3, asr_target=0.95, apply_base_dsp=False
        )
        v2_arrays.append((arr, pause_after))
        v2_meta.append({"index": i, "style": style, "text": raw_txt, **ev})
        print(f"  V2[{i}:{style}] word={ev['word_similarity']:.4f} char={ev['char_similarity']:.4f} st={ev['pitch']['range_semitone']:.2f}", flush=True)

    def stitch(pairs):
        buf = []
        for arr, gap in pairs:
            buf.append(arr)
            if gap > 0:
                buf.append(np.zeros(int(gap * sr), dtype=np.float32))
        return np.concatenate(buf)

    v1_wav = OUT_DIR / "v1_only.wav"
    v2_wav = OUT_DIR / "v2_only.wav"
    sf.write(str(v1_wav), stitch(v1_arrays), sr)
    sf.write(str(v2_wav), stitch(v2_arrays), sr)
    export_lufs14_mp3(v1_wav, OUT_DIR / "v1_only_64k.mp3")
    export_lufs14_mp3(v2_wav, OUT_DIR / "v2_only_64k.mp3")

    gap_intra = np.zeros(int(0.8 * sr), dtype=np.float32)
    gap_inter = np.zeros(int(1.4 * sr), dtype=np.float32)
    interleaved = []
    for k in range(len(STRESS_TESTS)):
        interleaved.extend([v1_arrays[k][0], gap_intra, v2_arrays[k][0]])
        if k + 1 < len(STRESS_TESTS):
            interleaved.append(gap_inter)
    comp_wav = OUT_DIR / "v1_vs_v2_perbandingan.wav"
    sf.write(str(comp_wav), np.concatenate(interleaved), sr)
    export_lufs14_mp3(comp_wav, OUT_DIR / "v1_vs_v2_perbandingan_64k.mp3")

    # ------------------------------------------------------------------
    # PART C: 4 Custom Prosody Presets Demo on beng_t3_v2
    # ------------------------------------------------------------------
    print("=== PART C: 4 CUSTOM PROSODY PRESETS ON V2 ===", flush=True)
    cust_norm_text = normalize_for_tts(CUSTOM_TEXT, LEXICON_PATH, for_training=False)
    custom_arrays, custom_meta = [], []
    for idx, pr in enumerate(CUSTOM_PRESETS, 1):
        arr, ev = synth_sentence_with_chunks(
            model, whisper, sr, CUSTOM_TEXT, pr, use_rb, base_seed=810 + idx, max_attempts=3, asr_target=0.95, apply_base_dsp=True
        )
        custom_arrays.append(arr)
        custom_meta.append({
            "name": pr["name"],
            "speed": pr["speed"],
            "pitch_st": pr["pitch_st"],
            "exaggeration": pr["exaggeration"],
            "cfg_weight": pr["cfg_weight"],
            **ev,
        })
        print(f"  CUSTOM[{pr['name']}] wpm={ev['wpm']} p50={ev['pitch']['p50_hz']}Hz word={ev['word_similarity']:.4f} st={ev['pitch']['range_semitone']:.2f}", flush=True)

    gap_cust = np.zeros(int(1.2 * sr), dtype=np.float32)
    cust_buf = []
    for k, arr in enumerate(custom_arrays):
        cust_buf.append(arr)
        if k + 1 < len(custom_arrays):
            cust_buf.append(gap_cust)
    cust_wav = OUT_DIR / "v2_custom_kontrol_demo.wav"
    sf.write(str(cust_wav), np.concatenate(cust_buf), sr)
    export_lufs14_mp3(cust_wav, OUT_DIR / "v2_custom_kontrol_demo_64k.mp3")

    # ------------------------------------------------------------------
    # PART D: Full Long-Form Documentary Narration (~2-3 min)
    # ------------------------------------------------------------------
    print("=== PART D: LONG-FORM DOCUMENTARY PRODUCTION TEST (~2-3 MIN) ===", flush=True)
    preset_lookup = {p["name"]: p for p in CUSTOM_PRESETS}
    lf_buf = []
    lf_sections_meta = []
    lf_full_text_parts = []

    for s_idx, (style, preset_name, sec_text) in enumerate(LONGFORM_SECTIONS, 1):
        pr = preset_lookup[preset_name]
        lf_full_text_parts.append(sec_text)
        arr, ev = synth_sentence_with_chunks(
            model, whisper, sr, sec_text, pr, use_rb, base_seed=920 + s_idx * 30, max_attempts=3, asr_target=0.95, apply_base_dsp=True
        )
        lf_buf.append(arr)
        if s_idx < len(LONGFORM_SECTIONS):
            lf_buf.append(np.zeros(int(0.85 * sr), dtype=np.float32))
        lf_sections_meta.append({
            "section": s_idx,
            "style": style,
            "preset": preset_name,
            "word_count": len(eval_norm(sec_text).split()),
            "duration_sec": ev["pitch"]["duration_sec"],
            "wpm": ev["wpm"],
            "word_similarity": ev["word_similarity"],
            "char_similarity": ev["char_similarity"],
            "pitch_st": ev["pitch"]["range_semitone"],
            "asr_text": ev["asr_text"],
            "chunks_count": len(ev["chunks"]),
            "retries_triggered": sum(1 for c in ev["chunks"] if c["attempt_used"] > 1),
        })
        print(
            f"  LONGFORM[S{s_idx}:{preset_name}] dur={ev['pitch']['duration_sec']}s "
            f"word={ev['word_similarity']:.4f} wpm={ev['wpm']}",
            flush=True,
        )

    lf_full_arr = np.concatenate(lf_buf)
    lf_wav = OUT_DIR / "v2_narasi_panjang.wav"
    sf.write(str(lf_wav), lf_full_arr, sr)
    lf_mp3 = OUT_DIR / "v2_narasi_panjang_64k.mp3"
    export_lufs14_mp3(lf_wav, lf_mp3)

    lf_full_raw_text = "\n\n".join(lf_full_text_parts)
    lf_full_norm = eval_norm(lf_full_raw_text)
    lf_dur = round(float(len(lf_full_arr) / sr), 2)
    lf_total_words = len(lf_full_norm.split())

    v1_mean_w = round(float(np.mean([x["word_similarity"] for x in v1_meta])), 4)
    v2_mean_w = round(float(np.mean([x["word_similarity"] for x in v2_meta])), 4)
    v1_mean_c = round(float(np.mean([x["char_similarity"] for x in v1_meta])), 4)
    v2_mean_c = round(float(np.mean([x["char_similarity"] for x in v2_meta])), 4)

    results = {
        "version": "v2",
        "elapsed_sec": round(time.time() - t0, 2),
        "rubberband_available": use_rb,
        "winner_checkpoint": {
            "epoch": winner["epoch"],
            "roles": winner["roles"],
            "tournament_score": winner["tournament_score"],
            "val_score": winner["val_score"],
            "val_loss_total": winner["val_loss_total"],
            "val_loss_speech": winner["val_loss_speech"],
            "val_loss_text": winner["val_loss_text"],
        },
        "v1_vs_v2_summary": {
            "v1_mean_word_similarity": v1_mean_w,
            "v2_mean_word_similarity": v2_mean_w,
            "delta_word_similarity": round(v2_mean_w - v1_mean_w, 4),
            "v1_mean_char_similarity": v1_mean_c,
            "v2_mean_char_similarity": v2_mean_c,
            "delta_char_similarity": round(v2_mean_c - v1_mean_c, 4),
        },
        "v1_segments": v1_meta,
        "v2_segments": v2_meta,
        "custom_text": CUSTOM_TEXT,
        "custom_text_normalized": cust_norm_text,
        "custom_presets": custom_meta,
        "longform_test": {
            "mp3_file": lf_mp3.name,
            "total_duration_sec": lf_dur,
            "total_duration_min": round(lf_dur / 60.0, 2),
            "total_words": lf_total_words,
            "overall_wpm": round((lf_total_words / lf_dur) * 60.0, 1) if lf_dur else 0.0,
            "mean_section_word_similarity": round(float(np.mean([s["word_similarity"] for s in lf_sections_meta])), 4),
            "sections": lf_sections_meta,
        },
        "outputs": [
            "v1_vs_v2_perbandingan_64k.mp3",
            "v1_only_64k.mp3",
            "v2_only_64k.mp3",
            "v2_custom_kontrol_demo_64k.mp3",
            "v2_narasi_panjang_64k.mp3",
        ],
    }
    res_path = OUT_DIR / "ft_eval_v2_results.json"
    res_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    files_to_copy = [
        "v1_vs_v2_perbandingan_64k.mp3",
        "v1_only_64k.mp3",
        "v2_only_64k.mp3",
        "v2_custom_kontrol_demo_64k.mp3",
        "v2_narasi_panjang_64k.mp3",
        "ft_eval_v2_results.json",
        "checkpoint_selection_v2.json",
        "dataset_summary_v2.json",
        "training_history_v2.json",
        "beng_t3_v2_manifest.json",
    ]
    for fn in files_to_copy:
        p = OUT_DIR / fn
        if p.exists():
            shutil.copy2(p, DRIVE_EVAL_DIR / fn)

    print(
        f"SELESAI_SEMUA_V2 eval_sec={results['elapsed_sec']} "
        f"v1_w={v1_mean_w:.4f} v2_w={v2_mean_w:.4f} longform_dur={lf_dur}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
