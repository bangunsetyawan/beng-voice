import os
from pathlib import Path

mydrive = Path("/content/drive/MyDrive")
print("EXISTS_MYDRIVE:", mydrive.is_dir(), flush=True)
if not mydrive.is_dir():
    raise SystemExit("DRIVE_NOT_MOUNTED")

for sub in ["models", "dataset_v1", "eval_v1"]:
    p = mydrive / "beng-voice" / sub
    p.mkdir(parents=True, exist_ok=True)
    test_f = p / ".write_test"
    test_f.write_text("ok")
    test_f.unlink()
    print("WRITABLE:", p, flush=True)

for d in ["/content/raw_flac", "/content/refs", "/content/out_ft_eval"]:
    os.makedirs(d, exist_ok=True)
print("DRIVE_AND_DIRS_OK", flush=True)
