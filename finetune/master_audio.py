"""Local FFmpeg broadcast mastering & spectrum audit for beng-voice (0 CCU)."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_TEST_DIR = BASE_DIR / "out_test"

MASTERING_PROFILES: dict[str, dict] = {
    "masterA_jernih_padat": {
        "label": "Master A — Natural Padat & Jernih",
        "description": "Padat hangat di dada, artikulasi jernih, desis huruf S halus tanpa mengubah karakter asli.",
        "pre_chain": (
            "highpass=f=75:p=2,"
            "equalizer=f=135:t=q:w=1.1:g=2.8,"
            "equalizer=f=320:t=q:w=1.3:g=-1.5,"
            "equalizer=f=2800:t=q:w=1.4:g=1.8,"
            "deesser=i=0.55:m=0.6:f=0.5:s=o,"
            "equalizer=f=6800:t=q:w=1.6:g=-3.5,"
            "highshelf=f=9000:t=q:w=0.7:g=-2.5,"
            "acompressor=threshold=0.10:ratio=2.8:attack=8:release=110:knee=4:makeup=1.35,"
            "alimiter=limit=0.92:attack=3:release=40"
        ),
        "loudnorm_target": {"I": -14.0, "TP": -1.5, "LRA": 8.0},
        "filter_chain": (
            "highpass=f=75:p=2,"
            "equalizer=f=135:t=q:w=1.1:g=2.8,"
            "equalizer=f=320:t=q:w=1.3:g=-1.5,"
            "equalizer=f=2800:t=q:w=1.4:g=1.8,"
            "deesser=i=0.55:m=0.6:f=0.5:s=o,"
            "equalizer=f=6800:t=q:w=1.6:g=-3.5,"
            "highshelf=f=9000:t=q:w=0.7:g=-2.5,"
            "acompressor=threshold=0.10:ratio=2.8:attack=8:release=110:knee=4:makeup=1.35,"
            "alimiter=limit=0.92:attack=3:release=40,"
            "loudnorm=I=-14:TP=-1.5:LRA=8"
        ),
    },
    "masterB_studio_tebal": {
        "label": "Master B — Studio Dokumenter Tebal",
        "description": "Lebih tebal dan dekat seperti mic broadcast, artikulasi tegas, huruf S sangat lembut.",
        "pre_chain": (
            "highpass=f=72:p=2,"
            "equalizer=f=130:t=q:w=1.0:g=3.6,"
            "equalizer=f=310:t=q:w=1.2:g=-2.2,"
            "equalizer=f=2700:t=q:w=1.3:g=2.6,"
            "acompressor=threshold=0.0794:ratio=3.5:attack=6:release=95:knee=4:makeup=1.55,"
            "deesser=i=0.75:m=0.8:f=0.5:s=o,"
            "equalizer=f=6600:t=q:w=1.5:g=-5.5,"
            "highshelf=f=8500:t=q:w=0.7:g=-4.5,"
            "alimiter=limit=0.90:attack=3:release=40"
        ),
        "loudnorm_target": {"I": -14.0, "TP": -1.5, "LRA": 6.0},
        "filter_chain": (
            "highpass=f=72:p=2,"
            "equalizer=f=130:t=q:w=1.0:g=3.6,"
            "equalizer=f=310:t=q:w=1.2:g=-2.2,"
            "equalizer=f=2700:t=q:w=1.3:g=2.6,"
            "acompressor=threshold=0.0794:ratio=3.5:attack=6:release=95:knee=4:makeup=1.55,"
            "deesser=i=0.75:m=0.8:f=0.5:s=o,"
            "equalizer=f=6600:t=q:w=1.5:g=-5.5,"
            "highshelf=f=8500:t=q:w=0.7:g=-4.5,"
            "alimiter=limit=0.90:attack=3:release=40,"
            "loudnorm=I=-14:TP=-1.5:LRA=6"
        ),
    },
    "master_dokumenter_dinamis": {
        "label": "Master Dinamis — Dokumenter Hangat & Bernafas",
        "description": "Menjaga dinamika naik-turun intonasi (LRA=10), dada hangat padat, huruf S halus post-kompresor.",
        "pre_chain": (
            "highpass=f=75:p=2,"
            "equalizer=f=135:t=q:w=1.1:g=3.0,"
            "equalizer=f=320:t=q:w=1.3:g=-1.8,"
            "equalizer=f=2800:t=q:w=1.4:g=2.0,"
            "acompressor=threshold=0.11:ratio=2.2:attack=10:release=120:knee=4:makeup=1.25,"
            "deesser=i=0.65:m=0.7:f=0.5:s=o,"
            "equalizer=f=6700:t=q:w=1.5:g=-4.5,"
            "highshelf=f=8800:t=q:w=0.7:g=-3.0,"
            "alimiter=limit=0.92:attack=3:release=40"
        ),
        "loudnorm_target": {"I": -14.0, "TP": -1.5, "LRA": 10.0},
        "filter_chain": (
            "highpass=f=75:p=2,"
            "equalizer=f=135:t=q:w=1.1:g=3.0,"
            "equalizer=f=320:t=q:w=1.3:g=-1.8,"
            "equalizer=f=2800:t=q:w=1.4:g=2.0,"
            "acompressor=threshold=0.11:ratio=2.2:attack=10:release=120:knee=4:makeup=1.25,"
            "deesser=i=0.65:m=0.7:f=0.5:s=o,"
            "equalizer=f=6700:t=q:w=1.5:g=-4.5,"
            "highshelf=f=8800:t=q:w=0.7:g=-3.0,"
            "alimiter=limit=0.92:attack=3:release=40,"
            "loudnorm=I=-14:TP=-1.5:LRA=10"
        ),
    },
}

MASTER_GATE_TARGETS: dict[str, float] = {
    "lufs_min": -15.0,
    "lufs_max": -13.0,
    "tp_max_dbtp": -1.0,
    "flat_factor_max": 0.0,
}

BAND_FILTERS: dict[str, str] = {
    "body_80_220Hz": "highpass=f=80,lowpass=f=220",
    "lowmid_220_500Hz": "highpass=f=220,lowpass=f=500",
    "mid_500_2kHz": "highpass=f=500,lowpass=f=2000",
    "pres_2k_5kHz": "highpass=f=2000,lowpass=f=5000",
    "sib_5k_9kHz": "highpass=f=5000,lowpass=f=9000",
    "air_9k_12kHz": "highpass=f=9000",
}


def find_ffmpeg() -> str:
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    fallback = Path(r"C:\ffmpeg\bin\ffmpeg.exe")
    if fallback.exists():
        return str(fallback)
    raise FileNotFoundError("ffmpeg not found on PATH or at C:\\ffmpeg\\bin\\ffmpeg.exe")


def run_ffmpeg(args: list[str], ffmpeg_bin: str) -> str:
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-y", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed (rc={proc.returncode}):\n{proc.stderr[-1500:]}")
    return proc.stderr


def _parse_loudnorm_json(stderr_text: str) -> dict | None:
    blocks = re.findall(r"\{[^{}]*\"input_i\"[^{}]*\}", stderr_text, flags=re.DOTALL)
    if not blocks:
        return None
    try:
        return json.loads(blocks[-1])
    except json.JSONDecodeError:
        return None


def _to_float_or_none(val) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        if f != f or f == float("inf") or f == float("-inf"):
            return None
        return round(f, 2)
    except (TypeError, ValueError):
        return None


def measure_loudness(audio_path: Path, ffmpeg_bin: str | None = None) -> dict[str, float | None]:
    """Measure integrated LUFS, true peak (dBTP), and LRA (LU) via FFmpeg loudnorm JSON output."""
    ff = ffmpeg_bin or find_ffmpeg()
    err = run_ffmpeg(
        ["-i", str(audio_path), "-af", "loudnorm=I=-14:TP=-1.5:LRA=10:print_format=json", "-f", "null", "-"],
        ff,
    )
    parsed = _parse_loudnorm_json(err) or {}
    return {
        "integrated_lufs": _to_float_or_none(parsed.get("input_i")),
        "true_peak_dbtp": _to_float_or_none(parsed.get("input_tp")),
        "lra_lu": _to_float_or_none(parsed.get("input_lra")),
    }


def evaluate_master_gates(metrics: dict, loudness: dict[str, float | None]) -> dict:
    """Verify written broadcast mastering gates (LUFS, true peak, clipping flat_factor)."""
    failures: list[str] = []
    lufs = loudness.get("integrated_lufs")
    tp = loudness.get("true_peak_dbtp")
    flat = (metrics.get("overall") or {}).get("flat_factor")

    if lufs is None or not (MASTER_GATE_TARGETS["lufs_min"] <= lufs <= MASTER_GATE_TARGETS["lufs_max"]):
        failures.append(f"integrated_lufs={lufs} di luar [{MASTER_GATE_TARGETS['lufs_min']}, {MASTER_GATE_TARGETS['lufs_max']}]")
    if tp is None or tp > MASTER_GATE_TARGETS["tp_max_dbtp"]:
        failures.append(f"true_peak_dbtp={tp} melebihi {MASTER_GATE_TARGETS['tp_max_dbtp']}")
    if flat is None or flat > MASTER_GATE_TARGETS["flat_factor_max"]:
        failures.append(f"flat_factor={flat} melebihi {MASTER_GATE_TARGETS['flat_factor_max']}")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "targets": dict(MASTER_GATE_TARGETS),
    }


def apply_mastering(
    src_path: Path,
    dst_path: Path,
    profile_name: str,
    ffmpeg_bin: str | None = None,
    return_info: bool = False,
) -> Path | dict:
    """Apply pre-chain EQ/comp/de-esser followed by true two-pass linear loudnorm."""
    if profile_name not in MASTERING_PROFILES:
        raise ValueError(f"Unknown mastering profile: {profile_name}")
    ff = ffmpeg_bin or find_ffmpeg()
    prof = MASTERING_PROFILES[profile_name]
    pre_chain = prof["pre_chain"]
    tgt = prof["loudnorm_target"]
    tgt_i, tgt_tp, tgt_lra = tgt["I"], tgt["TP"], tgt["LRA"]

    two_pass_used = False
    pass1_stats: dict | None = None

    with tempfile.TemporaryDirectory(prefix="beng_master2p_") as td:
        # 1) Apply EQ/compressor/de-esser without trailing limiter first
        eq_comp_parts = [p for p in pre_chain.split(",") if not p.strip().startswith("alimiter=")]
        eq_comp = ",".join(eq_comp_parts)
        p0_wav = Path(td) / "p0_eq_comp.wav"
        run_ffmpeg(
            ["-i", str(src_path), "-af", eq_comp, "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", str(p0_wav)],
            ff,
        )

        # 2) Pure linear gain staging into lookahead peak limiter (-2.0 dBFS = 0.794)
        #    so quiet raw TTS WAVs (~-24 LUFS) land cleanly inside two-pass loudnorm headroom.
        l0 = measure_loudness(p0_wav, ff)
        l0_i = l0.get("integrated_lufs")
        if l0_i is not None:
            boost = max(-12.0, min(24.0, round((tgt_i + 1.5) - l0_i, 2)))
            stage_flt = f"volume={boost}dB,alimiter=limit=0.794:attack=3:release=40:level=disabled"
        else:
            stage_flt = "alimiter=limit=0.794:attack=3:release=40:level=disabled"

        pre_wav = Path(td) / "pre_chain.wav"
        run_ffmpeg(
            ["-i", str(p0_wav), "-af", stage_flt, "-ar", "48000", "-ac", "1", "-c:a", "pcm_f32le", str(pre_wav)],
            ff,
        )

        # Pass 1: measure true pre-chain loudness parameters
        p1_err = run_ffmpeg(
            ["-i", str(pre_wav), "-af", f"loudnorm=I={tgt_i}:TP={tgt_tp}:LRA={tgt_lra}:print_format=json", "-f", "null", "-"],
            ff,
        )
        pass1_stats = _parse_loudnorm_json(p1_err)

        out_args = ["-i", str(pre_wav)]
        in_i = _to_float_or_none(pass1_stats.get("input_i")) if pass1_stats else None
        in_tp = _to_float_or_none(pass1_stats.get("input_tp")) if pass1_stats else None
        in_lra = _to_float_or_none(pass1_stats.get("input_lra")) if pass1_stats else None
        in_th = _to_float_or_none(pass1_stats.get("input_thresh")) if pass1_stats else None
        in_off = _to_float_or_none(pass1_stats.get("target_offset")) if pass1_stats else None

        if None not in (in_i, in_tp, in_lra, in_th, in_off):
            ln_filter = (
                f"loudnorm=I={tgt_i}:TP={tgt_tp}:LRA={tgt_lra}"
                f":measured_I={in_i}:measured_TP={in_tp}:measured_LRA={in_lra}"
                f":measured_thresh={in_th}:offset={in_off}:linear=true:print_format=summary"
            )
            two_pass_used = True
        else:
            ln_filter = f"loudnorm=I={tgt_i}:TP={tgt_tp}:LRA={tgt_lra}"

        out_args.extend(["-af", ln_filter, "-ar", "48000", "-ac", "1"])
        if dst_path.suffix.lower() == ".mp3":
            out_args.extend(["-b:a", "128k"])
        out_args.append(str(dst_path))
        try:
            run_ffmpeg(out_args, ff)
        except RuntimeError:
            if not two_pass_used:
                raise
            # Safe fallback to single-pass if FFmpeg rejects linear mode on degenerate short audio
            two_pass_used = False
            fb_args = ["-i", str(pre_wav), "-af", f"loudnorm=I={tgt_i}:TP={tgt_tp}:LRA={tgt_lra}", "-ar", "48000", "-ac", "1"]
            if dst_path.suffix.lower() == ".mp3":
                fb_args.extend(["-b:a", "128k"])
            fb_args.append(str(dst_path))
            run_ffmpeg(fb_args, ff)

    if return_info:
        return {"path": dst_path, "two_pass_used": two_pass_used, "pass1": pass1_stats}
    return dst_path


def _parse_astats(stderr_text: str) -> dict[str, float | None]:
    def grab(pattern: str) -> float | None:
        matches = re.findall(pattern, stderr_text)
        if not matches:
            return None
        val = matches[-1]
        try:
            return round(float(val), 2)
        except ValueError:
            return None

    return {
        "peak_db": grab(r"Peak level dB:\s*([-\d.]+)"),
        "rms_db": grab(r"RMS level dB:\s*([-\d.]+)"),
        "crest_factor": grab(r"Crest factor:\s*([-\d.]+)"),
        "flat_factor": grab(r"Flat factor:\s*([-\d.]+)"),
    }


def _get_duration_sec(audio_path: Path, ffmpeg_bin: str) -> float | None:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        cand = Path(ffmpeg_bin).with_name("ffprobe.exe")
        if cand.exists():
            ffprobe = str(cand)
    if not ffprobe:
        return None
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return None
    try:
        return round(float(proc.stdout.strip()), 2)
    except ValueError:
        return None


def measure_audio_metrics(audio_path: Path, ffmpeg_bin: str | None = None) -> dict:
    ff = ffmpeg_bin or find_ffmpeg()
    overall_err = run_ffmpeg(
        ["-i", str(audio_path), "-af", "astats=metadata=0:reset=0", "-f", "null", "-"],
        ff,
    )
    overall = _parse_astats(overall_err)
    bands: dict[str, dict[str, float | None]] = {}
    for band_name, band_flt in BAND_FILTERS.items():
        b_err = run_ffmpeg(
            ["-i", str(audio_path), "-af", f"{band_flt},astats=metadata=0:reset=0", "-f", "null", "-"],
            ff,
        )
        parsed = _parse_astats(b_err)
        bands[band_name] = {
            "peak_db": parsed["peak_db"],
            "rms_db": parsed["rms_db"],
        }
    return {
        "file": str(audio_path.name),
        "bytes": audio_path.stat().st_size,
        "duration_sec": _get_duration_sec(audio_path, ff),
        "overall": overall,
        "bands": bands,
    }


def build_audition_clip(
    src_audition: Path,
    dst_mp3: Path,
    ffmpeg_bin: str,
    clip_sec: float = 17.2,
    gap_sec: float = 1.5,
) -> dict[str, float]:
    with tempfile.TemporaryDirectory(prefix="beng_master_") as td:
        tdir = Path(td)
        raw_wav = tdir / "raw_clip.wav"
        a_wav = tdir / "a_clip.wav"
        b_wav = tdir / "b_clip.wav"
        sil_wav = tdir / "silence.wav"

        run_ffmpeg(
            ["-ss", "0", "-t", f"{clip_sec:.2f}", "-i", str(src_audition), "-ar", "48000", "-ac", "1", str(raw_wav)],
            ffmpeg_bin,
        )
        apply_mastering(raw_wav, a_wav, "masterA_jernih_padat", ffmpeg_bin)
        apply_mastering(raw_wav, b_wav, "masterB_studio_tebal", ffmpeg_bin)
        run_ffmpeg(
            ["-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", f"{gap_sec:.2f}", str(sil_wav)],
            ffmpeg_bin,
        )

        run_ffmpeg(
            [
                "-i", str(raw_wav),
                "-i", str(sil_wav),
                "-i", str(a_wav),
                "-i", str(sil_wav),
                "-i", str(b_wav),
                "-filter_complex", "[0:a][1:a][2:a][3:a][4:a]concat=n=5:v=0:a=1[out]",
                "-map", "[out]",
                "-ar", "48000",
                "-ac", "1",
                "-b:a", "128k",
                str(dst_mp3),
            ],
            ffmpeg_bin,
        )

        raw_dur = _get_duration_sec(raw_wav, ffmpeg_bin) or clip_sec
        a_dur = _get_duration_sec(a_wav, ffmpeg_bin) or clip_sec
        t_raw = 0.0
        t_a = round(raw_dur + gap_sec, 2)
        t_b = round(t_a + a_dur + gap_sec, 2)
        return {"raw_start_sec": t_raw, "masterA_start_sec": t_a, "masterB_start_sec": t_b, "gap_sec": gap_sec}


def format_mmss(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 60}:{s % 60:02d}"


def run_default_ab_test() -> dict:
    ff = find_ffmpeg()
    src_full = OUT_TEST_DIR / "tes_tantangan_2027_2030_v3_128k.mp3"
    src_aud = OUT_TEST_DIR / "audisi_v3_utama_vs_p2_P1_narator_utama_v3_128k.mp3"
    out_a = OUT_TEST_DIR / "tes_tantangan_2027_2030_v3_masterA_jernih_padat_128k.mp3"
    out_b = OUT_TEST_DIR / "tes_tantangan_2027_2030_v3_masterB_studio_tebal_128k.mp3"
    out_ab = OUT_TEST_DIR / "audisi_mastering_v3_RAW_vs_A_vs_B_128k.mp3"
    report_path = OUT_TEST_DIR / "mastering_v3_ab_report.json"

    if not src_full.exists():
        raise FileNotFoundError(f"Missing source full audio: {src_full}")
    if not src_aud.exists():
        raise FileNotFoundError(f"Missing source audition audio: {src_aud}")

    apply_mastering(src_full, out_a, "masterA_jernih_padat", ff)
    apply_mastering(src_full, out_b, "masterB_studio_tebal", ff)
    markers = build_audition_clip(src_aud, out_ab, ff, clip_sec=17.2, gap_sec=1.5)

    m_raw = measure_audio_metrics(src_full, ff)
    m_a = measure_audio_metrics(out_a, ff)
    m_b = measure_audio_metrics(out_b, ff)

    def delta_summary(m: dict) -> dict[str, float | None]:
        return {
            "overall_rms_delta_db": round(m["overall"]["rms_db"] - m_raw["overall"]["rms_db"], 2),
            "crest_delta": round(m["overall"]["crest_factor"] - m_raw["overall"]["crest_factor"], 2),
            "body_rms_delta_db": round(m["bands"]["body_80_220Hz"]["rms_db"] - m_raw["bands"]["body_80_220Hz"]["rms_db"], 2),
            "lowmid_rms_delta_db": round(m["bands"]["lowmid_220_500Hz"]["rms_db"] - m_raw["bands"]["lowmid_220_500Hz"]["rms_db"], 2),
            "pres_rms_delta_db": round(m["bands"]["pres_2k_5kHz"]["rms_db"] - m_raw["bands"]["pres_2k_5kHz"]["rms_db"], 2),
            "sib_peak_delta_db": round(m["bands"]["sib_5k_9kHz"]["peak_db"] - m_raw["bands"]["sib_5k_9kHz"]["peak_db"], 2),
            "sib_rms_delta_db": round(m["bands"]["sib_5k_9kHz"]["rms_db"] - m_raw["bands"]["sib_5k_9kHz"]["rms_db"], 2),
            "air_rms_delta_db": round(m["bands"]["air_9k_12kHz"]["rms_db"] - m_raw["bands"]["air_9k_12kHz"]["rms_db"], 2),
        }

    report = {
        "ffmpeg": ff,
        "profiles": MASTERING_PROFILES,
        "audition_clip": {
            "file": out_ab.name,
            "bytes": out_ab.stat().st_size,
            "duration_sec": _get_duration_sec(out_ab, ff),
            "markers_sec": markers,
            "markers_mmss": {k: format_mmss(v) for k, v in markers.items() if k.endswith("_start_sec")},
        },
        "metrics": {
            "raw": m_raw,
            "masterA_jernih_padat": m_a,
            "masterB_studio_tebal": m_b,
        },
        "deltas_vs_raw": {
            "masterA_jernih_padat": delta_summary(m_a),
            "masterB_studio_tebal": delta_summary(m_b),
        },
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=== MASTERING V3 A/B REPORT ===")
    print(f"Audition clip: {out_ab.name} ({report['audition_clip']['bytes']} B, {report['audition_clip']['duration_sec']}s)")
    print(f"Markers: RAW={report['audition_clip']['markers_mmss']['raw_start_sec']} | "
          f"MasterA={report['audition_clip']['markers_mmss']['masterA_start_sec']} | "
          f"MasterB={report['audition_clip']['markers_mmss']['masterB_start_sec']}")
    print("")
    print(f"{'Metric':24s} | {'RAW':>10s} | {'Master A':>10s} | {'Master B':>10s}")
    print("-" * 64)

    def row(label: str, rv, av, bv) -> None:
        print(f"{label:24s} | {rv:>10} | {av:>10} | {bv:>10}")

    row("Overall Peak (dB)", f"{m_raw['overall']['peak_db']}", f"{m_a['overall']['peak_db']}", f"{m_b['overall']['peak_db']}")
    row("Overall RMS (dB)", f"{m_raw['overall']['rms_db']}", f"{m_a['overall']['rms_db']}", f"{m_b['overall']['rms_db']}")
    row("Crest factor", f"{m_raw['overall']['crest_factor']}", f"{m_a['overall']['crest_factor']}", f"{m_b['overall']['crest_factor']}")
    row("Flat factor", f"{m_raw['overall']['flat_factor']}", f"{m_a['overall']['flat_factor']}", f"{m_b['overall']['flat_factor']}")
    row("body 80-220Hz RMS (dB)", f"{m_raw['bands']['body_80_220Hz']['rms_db']}", f"{m_a['bands']['body_80_220Hz']['rms_db']}", f"{m_b['bands']['body_80_220Hz']['rms_db']}")
    row("lowmid 220-500 RMS (dB)", f"{m_raw['bands']['lowmid_220_500Hz']['rms_db']}", f"{m_a['bands']['lowmid_220_500Hz']['rms_db']}", f"{m_b['bands']['lowmid_220_500Hz']['rms_db']}")
    row("mid 500-2k RMS (dB)", f"{m_raw['bands']['mid_500_2kHz']['rms_db']}", f"{m_a['bands']['mid_500_2kHz']['rms_db']}", f"{m_b['bands']['mid_500_2kHz']['rms_db']}")
    row("pres 2-5k RMS (dB)", f"{m_raw['bands']['pres_2k_5kHz']['rms_db']}", f"{m_a['bands']['pres_2k_5kHz']['rms_db']}", f"{m_b['bands']['pres_2k_5kHz']['rms_db']}")
    row("sib 5-9k Peak (dB)", f"{m_raw['bands']['sib_5k_9kHz']['peak_db']}", f"{m_a['bands']['sib_5k_9kHz']['peak_db']}", f"{m_b['bands']['sib_5k_9kHz']['peak_db']}")
    row("sib 5-9k RMS (dB)", f"{m_raw['bands']['sib_5k_9kHz']['rms_db']}", f"{m_a['bands']['sib_5k_9kHz']['rms_db']}", f"{m_b['bands']['sib_5k_9kHz']['rms_db']}")
    row("air >9k RMS (dB)", f"{m_raw['bands']['air_9k_12kHz']['rms_db']}", f"{m_a['bands']['air_9k_12kHz']['rms_db']}", f"{m_b['bands']['air_9k_12kHz']['rms_db']}")
    print("")
    print("Deltas vs RAW:")
    print(json.dumps(report["deltas_vs_raw"], indent=2))
    print(f"Saved report: {report_path}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="FFmpeg broadcast mastering for beng-voice")
    parser.add_argument("--input", type=Path, help="Optional single input audio file")
    parser.add_argument("--output", type=Path, help="Optional single output audio file")
    parser.add_argument("--profile", choices=list(MASTERING_PROFILES.keys()), default="master_dokumenter_dinamis")
    args = parser.parse_args()

    if args.input and args.output:
        ff = find_ffmpeg()
        info = apply_mastering(args.input, args.output, args.profile, ff, return_info=True)
        metrics = measure_audio_metrics(args.output, ff)
        loudness = measure_loudness(args.output, ff)
        gates = evaluate_master_gates(metrics, loudness)
        metrics["two_pass_used"] = info["two_pass_used"]
        metrics["loudness"] = loudness
        metrics["gates"] = gates
        print(json.dumps(metrics, indent=2))
    else:
        run_default_ab_test()


if __name__ == "__main__":
    main()
