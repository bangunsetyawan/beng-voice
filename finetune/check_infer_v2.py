import os
from pathlib import Path

pid_file = Path("/content/infer_pipeline_v2.pid")
log_file = Path("/content/infer_pipeline_v2.log")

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
tail = "\n".join(lines[-40:])

status = "RUNNING"
if "SELESAI_INFER_V2" in text:
    status = "DONE"
elif "GAGAL" in text or "INFER_PIPELINE_V2_ERROR" in text or not alive:
    status = "FAILED" if ("GAGAL" in text or "INFER_PIPELINE_V2_ERROR" in text or not alive) else "RUNNING"

print(f"PID={pid} ALIVE={alive} STATUS={status}")
print("--- LOG TAIL ---")
print(tail)
