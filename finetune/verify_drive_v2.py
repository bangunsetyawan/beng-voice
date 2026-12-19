import os
from pathlib import Path

mydrive = Path("/content/drive/MyDrive")
print("EXISTS_MYDRIVE:", mydrive.is_dir(), flush=True)
if not mydrive.is_dir():
    raise SystemExit("DRIVE_NOT_MOUNTED")

for sub in ["models", "dataset_v2", "eval_v2"]:
    p = mydrive / "beng-voice" / sub
    p.mkdir(parents=True, exist_ok=True)
    test_f = p / ".write_test"
    test_f.write_text("ok")
    test_f.unlink()
    print("WRITABLE:", p, flush=True)

v1_ckpt = mydrive / "beng-voice" / "models" / "beng_t3_v1.safetensors"
v1_size = v1_ckpt.stat().st_size if v1_ckpt.exists() else 0
print(f"V1_CKPT_EXISTS: {v1_ckpt.exists()} BYTES={v1_size}", flush=True)
if v1_size < 1_000_000_000:
    raise SystemExit(f"V1_CKPT_INVALID: size={v1_size}")

for d in ["/content/raw_flac", "/content/refs", "/content/out_ft_v2", "/content/ckpt_candidates", "/content/dataset_v2"]:
    os.makedirs(d, exist_ok=True)
print("DRIVE_AND_DIRS_V2_OK", flush=True)
