import os
from pathlib import Path

pid_file = Path("/content/ft_pipeline_v31.pid")
log_file = Path("/content/ft_pipeline_v31.log")

pid = int(pid_file.read_text().strip()) if pid_file.exists() else None
alive = False
if pid:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False

text = log_file.read_text(errors="replace") if log_file.exists() else ""
lines = [
    ln for ln in text.splitlines()
    if "Sampling:" not in ln
    and "%|" not in ln
    and "sdp_kernel" not in ln
    and "Audio values outside normalized" not in ln
]
tail = "\n".join(lines[-50:])

status = "RUNNING"
if "SELESAI_SEMUA_V31" in text:
    status = "DONE"
elif "GAGAL" in text or "PIPELINE_V31_ERROR" in text or not alive:
    status = "FAILED"

print(f"PID={pid} ALIVE={alive} STATUS={status}")
print("--- LOG TAIL ---")
print(tail)
