import os
from pathlib import Path

mydrive = Path("/content/drive/MyDrive")
print("EXISTS_MYDRIVE:", mydrive.is_dir(), flush=True)
if not mydrive.is_dir():
    raise SystemExit("DRIVE_NOT_MOUNTED")

for sub in ["models", "dataset_v3", "eval_v3_1", "tests"]:
    p = mydrive / "beng-voice" / sub
    p.mkdir(parents=True, exist_ok=True)
    test_f = p / ".write_test"
    test_f.write_text("ok")
    test_f.unlink()
    print("WRITABLE:", p, flush=True)

for name in ("beng_t3_v1.safetensors", "beng_t3_v2.safetensors", "beng_t3_v3.safetensors"):
    ckpt = mydrive / "beng-voice" / "models" / name
    sz = ckpt.stat().st_size if ckpt.exists() else 0
    print(f"CKPT_CHECK {name}: exists={ckpt.exists()} bytes={sz}", flush=True)
    if sz < 1_000_000_000:
        raise SystemExit(f"CKPT_INVALID: {name} size={sz}")

for d in [
    "/content/raw_flac",
    "/content/refs",
    "/content/out_ft_v3_1",
    "/content/ckpt_v3_1",
    "/content/dataset_v3",
    "/content/out_infer_v2",
]:
    os.makedirs(d, exist_ok=True)
print("DRIVE_AND_DIRS_V31_OK", flush=True)
