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
from text_normalizer import normalize_for_tts  # noqa: E402

LEXICON_PATH = Path("/content/pronunciation_lexicon.json")
PRESETS_PATH = Path("/content/voice_presets_v2.json")
CKPT_DIR = Path("/content/ckpt_v3_1")
OUT_DIR = Path("/content/out_ft_v3_1")
REFS_DIR = Path("/content/refs")
DRIVE_MODELS_DIR = Path("/content/drive/MyDrive/beng-voice/models")
DRIVE_EVAL_DIR = Path("/content/drive/MyDrive/beng-voice/eval_v3_1")
DRIVE_TESTS_DIR = Path("/content/drive/MyDrive/beng-voice/tests")
V3_MODEL_PATH = DRIVE_MODELS_DIR / "beng_t3_v3.safetensors"
FINAL_MODEL_PATH = DRIVE_MODELS_DIR / "beng_t3_v3_1.safetensors"

OUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_EVAL_DIR.mkdir(parents=True, exist_ok=True)
DRIVE_TESTS_DIR.mkdir(parents=True, exist_ok=True)

TOURNAMENT_SENTENCES = [
    "Tantangan ke depan memang berat, tapi pekerjaan rutin perlahan tergeser oleh sistem digital.",
    "Hal yang terlihat sepele di permukaan justru memberi efek besar ketika terus menerus diulang!",
    "Perbedaan antara metode efektif dan energi mental yang terkuras sebenarnya sangat jelas.",
    "Memasuki tahun 2027, hingga 2030, gelombang otomatisasi dan AI mulai merombak dunia kerja.",
    "Dalam rentang waktu pendek, apakah konsep lama masih relevan untuk menghadapi perekonomian modern?",
    "Mereka yang berbeda beda cara kerjanya, tetap menjaga fokus, dan memecahkan masalah konkret akan melesat lebih jauh.",
]

# Paired side-by-side probe (v3 vs v3.1) including pure e-pepet sanity check
PROBE_SENTENCES = [
    ("etaling_tergeser_memang_sepele", "Pekerjaan rutin perlahan tergeser, tantangan memang berat, dan hal sepele sering memberi efek besar."),
    ("etaling_metode_energi_ai", "Dengan metode efektif, energi mental terjaga saat menghadapi gelombang AI dan perekonomian modern."),
    ("epepet_sanity_check", "Pekerjaan sederhana terus menerus berjalan pelan pelan sekarang."),
]


def eval_norm(text: str) -> str:
    t = text.lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    t = t.replace("—", " ").replace("–", " ").replace("-", " ")
    t = re.sub(r"duaribu\s+duapuluh\s+tujuh", "2027", t)
    t = re.sub(r"dua\s+ribu\s+dua\s+puluh\s+tujuh", "2027", t)
    t = re.sub(r"duaribu\s+tigapuluh", "2030", t)
    t = re.sub(r"dua\s+ribu\s+tiga\s+puluh", "2030", t)
    t = re.sub(r"\b(ey ai|ei ai|e i|e ai)\b", "ai", t)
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
        return {"duration_sec": round(dur, 2), "p50_hz": None, "range_semitone": 0.0}
    p10, p50, p90 = [float(np.percentile(valid, q)) for q in (10, 50, 90)]
    st = float(12.0 * np.log2(p90 / p10)) if p10 > 0 else 0.0
    return {"duration_sec": round(dur, 2), "p50_hz": round(p50, 2), "range_semitone": round(st, 2)}


def has_rubberband() -> bool:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True)
    return "rubberband" in (p.stdout + p.stderr)


def apply_prosody(arr: np.ndarray, sr: int, speed: float, pitch_st: float, use_rb: bool, tag: str) -> np.ndarray:
    if abs(speed - 1.0) < 1e-3 and abs(pitch_st) < 1e-3:
        return arr
    in_wp = OUT_DIR / f"_tmp_in_{tag}.wav"
    out_wp = OUT_DIR / f"_tmp_out_{tag}.wav"
    sf.write(str(in_wp), arr, sr)
    try:
        if use_rb:
            pitch_ratio = 2.0 ** (pitch_st / 12.0)
            flt = f"rubberband=pitch={pitch_ratio:.5f}:tempo={speed:.4f}:formant=preserved"
        else:
            flt = f"atempo={speed:.4f}"
        subprocess.run(["ffmpeg", "-y", "-i", str(in_wp), "-af", flt, str(out_wp)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        y_out, _ = librosa.load(str(out_wp), sr=sr, mono=True)
        return y_out.astype(np.float32)
    finally:
        in_wp.unlink(missing_ok=True)
        out_wp.unlink(missing_ok=True)


def synth_clip(model, text: str, ref: str, exag: float, cfg: float, temp: float, seed: int) -> np.ndarray:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    wav_t = model.generate(text=text, audio_prompt_path=ref, exaggeration=exag, cfg_weight=cfg, temperature=temp)
    arr = wav_t.squeeze().detach().cpu().numpy().astype(np.float32)
    peak = float(np.max(np.abs(arr))) if len(arr) else 1.0
    if peak > 0.98:
        arr = arr * (0.98 / peak)
    return arr


def score_asr(whisper, arr: np.ndarray, src_sr: int, target_text: str) -> tuple[str, float, float]:
    audio_16k = librosa.resample(arr, orig_sr=src_sr, target_sr=16000) if src_sr != 16000 else arr
    segs, _ = whisper.transcribe(audio_16k.astype(np.float32), language="id", beam_size=5, vad_filter=False)
    hyp = " ".join(s.text.strip() for s in segs).strip()
    ref_n, hyp_n = eval_norm(target_text), eval_norm(hyp)
    return hyp, round(word_similarity(ref_n, hyp_n), 4), round(difflib.SequenceMatcher(None, ref_n, hyp_n).ratio(), 4)


def export_mp3(wav_path: Path, mp3_path: Path) -> int:
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(wav_path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=10", "-ac", "1", "-b:a", "128k", str(mp3_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return mp3_path.stat().st_size


def main() -> int:
    t0 = time.time()
    from chatterbox.tts import ChatterboxTTS
    from faster_whisper import WhisperModel

    cand_meta = json.loads((CKPT_DIR / "cand_meta_v31.json").read_text(encoding="utf-8"))
    base_val_s = float(cand_meta["baseline_v3"]["etaling_val_loss_speech"])
    presets_cfg = json.loads(PRESETS_PATH.read_text(encoding="utf-8"))
    preset = presets_cfg["presets"]["narator_hidup_v31"]
    ref_path = REFS_DIR / Path(preset["ref"]).name
    use_rb = has_rubberband()

    print(f"=== EVAL V3.1: TOURNAMENT (v3 baseline + {len(cand_meta['candidates'])} surgery candidates) ===", flush=True)
    model = ChatterboxTTS.from_pretrained(device="cuda")
    sr = int(model.sr)
    whisper = WhisperModel("large-v3-turbo", device="cuda", compute_type="float16")

    eval_list = [
        {"role": "v3_baseline", "path": str(V3_MODEL_PATH), "best_val_speech_etaling": base_val_s, "ea_vs_v3_e": cand_meta["baseline_v3"]["v3_ea_vs_e"], "delta_val_speech_etaling_vs_ep0": 0.0, "is_candidate": False},
        *[{**c, "is_candidate": True} for c in cand_meta["candidates"]],
    ]

    tourney_results = []
    for c in eval_list:
        print(f"--- TOURNAMENT: {c['role']} ---", flush=True)
        st_dict = load_file(c["path"], device="cuda")
        model.t3.load_state_dict(st_dict, strict=False)
        model.t3.eval()

        w_sims, c_sims, ranges = [], [], []
        items_out = []
        for idx, raw_s in enumerate(TOURNAMENT_SENTENCES):
            tts_s = normalize_for_tts(raw_s, LEXICON_PATH, for_training=False, apply_etaling=True)
            exag = float(preset["exaggeration"]) + (0.14 if "?" in raw_s else (0.16 if "!" in raw_s else 0.0))
            arr = synth_clip(
                model,
                tts_s,
                str(ref_path),
                min(0.95, exag),
                float(preset["cfg_weight"]),
                float(preset["temperature"]),
                seed=7100 + idx,
            )
            arr = apply_prosody(arr, sr, float(preset["speed"]), float(preset.get("pitch_semitone", 0.0)), use_rb, f"t_{c['role']}_{idx}")
            hyp, ws, cs = score_asr(whisper, arr, sr, tts_s)
            pm = measure_pitch_arr(arr, sr)
            w_sims.append(ws)
            c_sims.append(cs)
            ranges.append(pm["range_semitone"])
            items_out.append({"tts_text": tts_s, "asr_text": hyp, "word_sim": ws, "char_sim": cs, "pitch_st": pm["range_semitone"]})
            print(f"  T[{idx+1}] w={ws:.4f} c={cs:.4f} st={pm['range_semitone']:.2f} | {tts_s[:48]}", flush=True)

        mean_w = float(np.mean(w_sims))
        mean_c = float(np.mean(c_sims))
        mean_st = float(np.mean(ranges))
        l2_sep = float(c["ea_vs_v3_e"]["l2_dist"])
        val_gain = base_val_s - float(c["best_val_speech_etaling"])
        t_score = round(0.55 * mean_w + 0.25 * mean_c + 0.10 * min(1.0, mean_st / 6.5) + 0.10 * min(1.0, max(0.0, val_gain) / 0.10), 4)
        tourney_results.append({
            **c,
            "mean_word_sim": round(mean_w, 4),
            "mean_char_sim": round(mean_c, 4),
            "mean_pitch_st": round(mean_st, 2),
            "val_speech_etaling_gain_vs_v3": round(val_gain, 5),
            "l2_ea_vs_v3_e": l2_sep,
            "tournament_score": t_score,
            "sentences": items_out,
        })
        print(
            f"  >> {c['role']}: word={mean_w:.4f} char={mean_c:.4f} st={mean_st:.2f} "
            f"val_gain={val_gain:+.5f} L2(é,e)={l2_sep:.5f} score={t_score:.4f}",
            flush=True,
        )

    cands_only = [r for r in tourney_results if r["is_candidate"]]
    valid_cands = [r for r in cands_only if r["l2_ea_vs_v3_e"] > 0.02 and r["val_speech_etaling_gain_vs_v3"] > 0.0]
    pool = valid_cands if valid_cands else cands_only
    winner = max(pool, key=lambda r: (r["tournament_score"], r["val_speech_etaling_gain_vs_v3"], r["mean_word_sim"]))
    print(
        f"=== WINNER V3.1: {winner['role']} (score={winner['tournament_score']}, "
        f"val_gain={winner['val_speech_etaling_gain_vs_v3']:+.5f}, L2={winner['l2_ea_vs_v3_e']:.5f}) ===",
        flush=True,
    )

    shutil.copy2(winner["path"], FINAL_MODEL_PATH)
    final_bytes = FINAL_MODEL_PATH.stat().st_size
    if final_bytes < 1_000_000_000:
        raise RuntimeError(f"Final v3.1 model too small: {final_bytes} bytes")

    # Side-by-side probe: v3 baseline vs v3.1 winner on identical seed & preset
    print("=== SIDE-BY-SIDE PROBE: V3 vs V3.1 ===", flush=True)
    gap_pair = np.zeros(int(1.2 * sr), dtype=np.float32)
    gap_sent = np.zeros(int(1.8 * sr), dtype=np.float32)
    probe_parts = []
    probe_report = []

    st_v3 = load_file(str(V3_MODEL_PATH), device="cuda")
    st_v31 = load_file(str(FINAL_MODEL_PATH), device="cuda")

    for s_idx, (tag, raw_s) in enumerate(PROBE_SENTENCES):
        tts_s = normalize_for_tts(raw_s, LEXICON_PATH, for_training=False, apply_etaling=True)
        pair_rec = {"tag": tag, "raw_text": raw_s, "tts_text": tts_s, "variants": {}}
        for m_idx, (m_label, st_dict) in enumerate([("v3", st_v3), ("v3_1", st_v31)]):
            model.t3.load_state_dict(st_dict, strict=False)
            model.t3.eval()
            arr = synth_clip(
                model,
                tts_s,
                str(ref_path),
                float(preset["exaggeration"]),
                float(preset["cfg_weight"]),
                float(preset["temperature"]),
                seed=8200 + s_idx,
            )
            arr = apply_prosody(arr, sr, float(preset["speed"]), float(preset.get("pitch_semitone", 0.0)), use_rb, f"pr_{m_label}_{s_idx}")
            hyp, ws, cs = score_asr(whisper, arr, sr, tts_s)
            pm = measure_pitch_arr(arr, sr)
            probe_parts.append(arr)
            if m_idx == 0:
                probe_parts.append(gap_pair)
            pair_rec["variants"][m_label] = {
                "asr_text": hyp,
                "word_sim": ws,
                "char_sim": cs,
                "duration_sec": pm["duration_sec"],
                "p50_hz": pm["p50_hz"],
                "range_semitone": pm["range_semitone"],
            }
            print(f"  PROBE[{tag}:{m_label}] w={ws:.4f} dur={pm['duration_sec']}s st={pm['range_semitone']} asr='{hyp}'", flush=True)
        if s_idx + 1 < len(PROBE_SENTENCES):
            probe_parts.append(gap_sent)
        probe_report.append(pair_rec)

    probe_wav = OUT_DIR / "probe_etaling_v3_vs_v3_1.wav"
    probe_mp3 = OUT_DIR / "probe_etaling_v3_vs_v3_1_128k.mp3"
    sf.write(str(probe_wav), np.concatenate(probe_parts), sr)
    probe_bytes = export_mp3(probe_wav, probe_mp3)

    selection = {
        "version": "v3.1",
        "preset_used": "narator_hidup_v31",
        "baseline_v3_val_speech_etaling": base_val_s,
        "any_candidate_valid_gain_and_l2": len(valid_cands) > 0,
        "winner": {k: v for k, v in winner.items() if k != "sentences"},
        "candidates": tourney_results,
        "probe_mp3": probe_mp3.name,
        "probe_mp3_bytes": probe_bytes,
        "probe_items": probe_report,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    sel_path = OUT_DIR / "checkpoint_selection_v3_1.json"
    sel_path.write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "model_name": "beng_t3_v3_1",
        "version": "3.1.0",
        "parent_model": "beng_t3_v3.safetensors",
        "surgery_mode": "frozen_backbone_etaling_rows_only",
        "model_path": str(FINAL_MODEL_PATH),
        "model_bytes": final_bytes,
        "winner_role": winner["role"],
        "winner_best_epoch": winner.get("best_epoch"),
        "val_speech_etaling_gain_vs_v3": winner["val_speech_etaling_gain_vs_v3"],
        "l2_ea_vs_v3_e": winner["l2_ea_vs_v3_e"],
        "non_etaling_val_speech_abs_delta": winner.get("non_etaling_val_speech_abs_delta"),
        "tournament_score": winner["tournament_score"],
        "recommended_preset": "narator_hidup_v31",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    man_path = OUT_DIR / "beng_t3_v3_1_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    shutil.copy2(man_path, DRIVE_MODELS_DIR / man_path.name)
    shutil.copy2(sel_path, DRIVE_EVAL_DIR / sel_path.name)
    shutil.copy2(probe_mp3, DRIVE_EVAL_DIR / probe_mp3.name)
    shutil.copy2(probe_mp3, DRIVE_TESTS_DIR / probe_mp3.name)

    print(
        f"SELESAI_EVAL_V31 winner={winner['role']} bytes={final_bytes} "
        f"probe={probe_mp3.name} ({probe_bytes}B) elapsed={selection['elapsed_sec']}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
