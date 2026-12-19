import difflib
import json
import re
import shutil
from pathlib import Path

META_PATH = Path("/content/dataset_v4/metadata.jsonl")
SUM_PATH = Path("/content/out_ft_v4/dataset_summary_v4.json")
DRIVE_DS_DIR = Path("/content/drive/MyDrive/beng-voice/dataset_v4")

# Exact exclamation sentences from finetune/naskah_rekam_v4_prosodi.md (Blok 11 & Blok 14)
EXCL_TARGETS = {
    "bagian11.flac": [
        "Halo teman teman selamat datang kembali",
        "Hari ini kita bakal membongkar satu masalah klasik yang sering bikin pekerjaan teknis berputar di tempat",
        "Hati hati di bagian ini",
        "Ingat baik baik bukan seberapa cepat kita memulai yang paling menentukan tapi seberapa rapi kita menutup detail terakhirnya",
        "Percuma prosesnya terlihat canggih kalau hasil akhirnya masih bocor di sana sini",
        "Uji dulu di kondisi nyata",
        "Lihat datanya rasakan sendiri performanya baru ambil keputusan",
        "Satu hal lagi yang sering dilupakan jangan pernah meremehkan cadangan",
        "Sekali saja berkas utama rusak tanpa salinan pekerjaan berhari hari bisa lenyap dalam hitungan detik",
        "Itu bukan menakut nakuti itu kejadian nyata yang sudah terlalu sering terjadi di lapangan",
        "nilainya ada di kendali penuh yang tetap berada di tangan kita sendiri",
        "Persis di titik inilah bedanya terlihat",
        "Sementara orang yang paham sistemnya tetap tenang karena ia tahu persis bagian mana yang harus disentuh",
        "Jadi pegang satu prinsip ini rapi di persiapan hemat di sumber daya dan tuntas di pengujian",
        "Terima kasih sudah menyimak sampai selesai sampai ketemu di pembahasan berikutnya",
    ],
    "bagian14.flac": [
        "Kalau setelah disimpan muncul pesan error atau lampu indikator masih menyala merah jangan panik dulu",
        "Jangan lupa dukung channel ini dengan like dan subscribe kalau materinya bermanfaat sampai jumpa di tutorial berikutnya",
    ],
}


def _norm_words(text: str) -> list[str]:
    t = text.lower().replace("é", "e").replace("è", "e").replace("ê", "e")
    return re.findall(r"[a-z0-9]+", t)


def _matches_excl_sentence(sent: str, targets: list[str]) -> bool:
    sw = _norm_words(sent)
    if len(sw) < 3:
        return False
    s_join = " ".join(sw)
    s_tail = " ".join(sw[-4:]) if len(sw) >= 4 else s_join
    for tgt in targets:
        tw = _norm_words(tgt)
        t_join = " ".join(tw)
        t_tail = " ".join(tw[-4:]) if len(tw) >= 4 else t_join
        if difflib.SequenceMatcher(None, s_tail, t_tail).ratio() >= 0.72:
            return True
        if difflib.SequenceMatcher(None, s_join, t_join).ratio() >= 0.70:
            return True
        # Check tail-3-word exact overlap
        if len(sw) >= 3 and len(tw) >= 3:
            overlap = len(set(sw[-3:]) & set(tw[-3:])) / 3.0
            if overlap >= 0.67 and sw[-1] == tw[-1]:
                return True
    return False


def restore_exclamations_in_text(text: str, source: str) -> tuple[str, int]:
    targets = EXCL_TARGETS.get(source)
    if not targets:
        return text, 0
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    changed = 0
    out_parts = []
    for p in parts:
        if p.endswith(".") and _matches_excl_sentence(p, targets):
            out_parts.append(p[:-1] + "!")
            changed += 1
        else:
            out_parts.append(p)
    return " ".join(out_parts), changed


def main() -> int:
    rows = [json.loads(ln) for ln in META_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    summary = json.loads(SUM_PATH.read_text(encoding="utf-8"))
    f0_p10 = float(summary.get("f0_calibration", {}).get("p10_st", 3.0))
    f0_p90 = float(summary.get("f0_calibration", {}).get("p90_st", 9.0))
    denom = max(1e-3, f0_p90 - f0_p10)

    patched_clips = 0
    total_marks = 0
    for r in rows:
        src = r.get("source", "")
        if src in EXCL_TARGETS:
            new_raw, c_raw = restore_exclamations_in_text(r["raw_text"], src)
            new_txt, c_txt = restore_exclamations_in_text(r["text"], src)
            if c_raw > 0 or c_txt > 0:
                r["raw_text"] = new_raw
                r["text"] = new_txt
                r["has_exclamation"] = ("!" in new_txt) or ("!" in new_raw)
                patched_clips += 1
                total_marks += max(c_raw, c_txt)
                if src == "bagian14.flac" and r["has_exclamation"]:
                    r["style"] = "tegas"
                    norm_f0 = max(0.0, min(1.0, (float(r.get("f0_range_st", 5.0)) - f0_p10) / denom))
                    f0_scalar = 0.28 + norm_f0 * (0.82 - 0.28)
                    r["emotion_val"] = round(max(0.25, min(0.85, 0.65 * f0_scalar + 0.35 * 0.76)), 4)

    has_excl = sum(1 for r in rows if r.get("has_exclamation"))
    print(f"PATCH_EXCL_DONE: patched_clips={patched_clips}, total_marks={total_marks}, has_exclamation={has_excl}", flush=True)

    if has_excl < 10:
        b11 = [r["raw_text"] for r in rows if r.get("source") == "bagian11.flac"][:10]
        print(f"GAGAL_REPLAN: has_exclamation={has_excl} < 10! bagian11 sample: {b11}", flush=True)
        return 1

    with META_PATH.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary["phonetic_coverage"]["has_exclamation"] = has_excl
    style_breakdown = {}
    for st in ("datar", "tenang", "natural", "tanya", "tegas"):
        rows_st = [r for r in rows if r["style"] == st]
        style_breakdown[st] = {
            "clips": len(rows_st),
            "duration_sec": round(sum(r["duration_sec"] for r in rows_st), 2),
            "mean_emotion_val": round(sum(r["emotion_val"] for r in rows_st) / len(rows_st), 4) if rows_st else None,
            "mean_f0_range_st": round(sum(r["f0_range_st"] for r in rows_st) / len(rows_st), 2) if rows_st else None,
        }
    summary["style_breakdown"] = style_breakdown
    summary["exclamation_restored_clips"] = patched_clips
    SUM_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    DRIVE_DS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(META_PATH, DRIVE_DS_DIR / "metadata.jsonl")
    shutil.copy2(SUM_PATH, DRIVE_DS_DIR / "dataset_summary_v4.json")
    print("PATCH_EXCL_SYNCED_TO_DRIVE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
