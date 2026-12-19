import os
from pathlib import Path

pid_file = Path("/content/ft_pipeline_v2.pid")
log_file = Path("/content/ft_pipeline_v2.log")
drive_ckpt = Path("/content/drive/MyDrive/beng-voice/models/beng_t3_v2.safetensors")
drive_manifest = Path("/content/drive/MyDrive/beng-voice/models/beng_t3_v2_manifest.json")

pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

ckpt_bytes = drive_ckpt.stat().st_size if drive_ckpt.exists() else 0
man_bytes = drive_manifest.stat().st_size if drive_manifest.exists() else 0
print(f"PID={pid} ALIVE={alive} DRIVE_V2_CKPT_BYTES={ckpt_bytes} DRIVE_V2_MANIFEST_BYTES={man_bytes}")
if log_file.exists():
    lines = [
        l for l in log_file.read_text(errors="replace").splitlines()
        if l.strip()
        and not l.lstrip().startswith("Sampling:")
        and "%|" not in l
        and "sdp_kernel()" not in l
        and "Audio values outside normalized" not in l
        and not l.strip().startswith("self.gen = func")
    ]
    print("=== LOG TAIL (last 45 meaningful lines) ===")
    print("\n".join(lines[-45:]))
else:
    print("NO_LOG_YET")
