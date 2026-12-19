import datetime
import shutil
from pathlib import Path

MYDRIVE = Path("/content/drive/MyDrive")
print("EXISTS_MYDRIVE:", MYDRIVE.is_dir(), flush=True)
if not MYDRIVE.is_dir():
    raise SystemExit("DRIVE_NOT_MOUNTED")

BASE = MYDRIVE / "beng-voice"
STAGE = Path("/content/_dl_v31")
STAGE.mkdir(parents=True, exist_ok=True)


def fmt_mtime(p: Path) -> str:
    return datetime.datetime.fromtimestamp(
        p.stat().st_mtime, tz=datetime.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")


PROTECTED_MODELS = [
    "models/beng_t3_v1.safetensors",
    "models/beng_t3_v2.safetensors",
    "models/beng_t3_v3.safetensors",
    "models/beng_t3_v3_1.safetensors",
]

print("--- PROTECTED MODELS CHECK ---", flush=True)
models_ok = True
missing = []
for rel in PROTECTED_MODELS:
    p = BASE / rel
    exists = p.is_file()
    sz = p.stat().st_size if exists else 0
    mt = fmt_mtime(p) if exists else "-"
    valid = exists and sz >= 1_000_000_000
    print(f"MODEL {rel}: exists={exists} bytes={sz} mtime_utc={mt} valid={valid}", flush=True)
    if not valid:
        models_ok = False
        missing.append(rel)

EXPECTED_SMALL = [
    "models/training_history_v3_1.json",
    "models/beng_t3_v3_1_manifest.json",
    "eval_v3_1/checkpoint_selection_v3_1.json",
    "eval_v3_1/probe_etaling_v3_vs_v3_1_128k.mp3",
    "tests/tes_v3_1_narator_hidup_128k.mp3",
    "tests/tes_v3_1_narator_hidup_report.json",
    "tests/audisi_v3_1_lama_vs_hidup_128k.mp3",
    "tests/audisi_v3_1_lama_vs_hidup_P1_narator_utama_v3_128k.mp3",
    "tests/audisi_v3_1_lama_vs_hidup_P2_narator_hidup_v31_128k.mp3",
    "tests/audisi_v3_1_lama_vs_hidup_report.json",
]

print("--- EXPECTED SMALL V3.1 ARTIFACTS ---", flush=True)
staged = 0
for rel in EXPECTED_SMALL:
    p = BASE / rel
    exists = p.is_file()
    sz = p.stat().st_size if exists else 0
    mt = fmt_mtime(p) if exists else "-"
    print(f"ITEM {rel}: exists={exists} bytes={sz} mtime_utc={mt}", flush=True)
    if exists:
        dst = STAGE / p.name
        shutil.copy2(p, dst)
        staged += 1
    else:
        missing.append(rel)

print("--- DIR LISTINGS ---", flush=True)
for sub in ("models", "eval_v3_1"):
    d = BASE / sub
    print(f"LIST {sub}/:", flush=True)
    if d.is_dir():
        for entry in sorted(d.iterdir()):
            if entry.is_file():
                print(f"  {entry.name} ({entry.stat().st_size} B, {fmt_mtime(entry)})", flush=True)
    else:
        print("  (directory missing)", flush=True)

tests_dir = BASE / "tests"
print("LIST tests/*v3_1*:", flush=True)
if tests_dir.is_dir():
    matches = sorted(e for e in tests_dir.iterdir() if e.is_file() and "v3_1" in e.name)
    if matches:
        for entry in matches:
            print(f"  {entry.name} ({entry.stat().st_size} B, {fmt_mtime(entry)})", flush=True)
    else:
        print("  (no *v3_1* files)", flush=True)
else:
    print("  (directory missing)", flush=True)

print(f"STAGED_COUNT={staged}/10", flush=True)
if models_ok and staged == 10:
    print("ALL_V31_DRIVE_OK", flush=True)
else:
    print(f"MISSING_FILES={','.join(missing)}", flush=True)
