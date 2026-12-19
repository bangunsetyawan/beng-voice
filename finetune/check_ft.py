import os
from pathlib import Path

pid_file = Path("/content/ft_pipeline.pid")
log_file = Path("/content/ft_pipeline.log")
drive_ckpt = Path("/content/drive/MyDrive/beng-voice/models/beng_t3_v1.safetensors")

pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
alive = False
if pid is not None:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

print(f"PID={pid} ALIVE={alive} DRIVE_CKPT_BYTES={drive_ckpt.stat().st_size if drive_ckpt.exists() else 0}")
if log_file.exists():
    lines = log_file.read_text(errors="replace").splitlines()
    print("=== LOG TAIL (last 45 lines) ===")
    print("\n".join(lines[-45:]))
else:
    print("NO_LOG_YET")
