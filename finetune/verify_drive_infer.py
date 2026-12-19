import os
from pathlib import Path

mydrive = Path("/content/drive/MyDrive")
print("EXISTS_MYDRIVE:", mydrive.is_dir(), flush=True)
if not mydrive.is_dir():
    raise SystemExit("DRIVE_NOT_MOUNTED")

v2_ckpt = mydrive / "beng-voice" / "models" / "beng_t3_v2.safetensors"
v2_size = v2_ckpt.stat().st_size if v2_ckpt.exists() else 0
print(f"V2_CKPT_EXISTS: {v2_ckpt.exists()} BYTES={v2_size}", flush=True)
if v2_size < 1_000_000_000:
    raise SystemExit(f"V2_CKPT_INVALID: size={v2_size}")

tests_dir = mydrive / "beng-voice" / "tests"
tests_dir.mkdir(parents=True, exist_ok=True)
test_f = tests_dir / ".write_test"
test_f.write_text("ok")
test_f.unlink()
print("WRITABLE:", tests_dir, flush=True)

for d in ["/content/refs", "/content/out_infer_v2"]:
    os.makedirs(d, exist_ok=True)
print("DRIVE_INFER_V2_OK", flush=True)
