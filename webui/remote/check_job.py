import json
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
        stat = Path(f"/proc/{pid}/stat").read_text().split()
        if len(stat) > 2 and stat[2] == "Z":
            alive = False
    except (OSError, ValueError):
        alive = False

text = log_file.read_text(errors="replace") if log_file.exists() else ""
lines = [
    ln for ln in text.splitlines()
    if ln.strip()
    and "Sampling:" not in ln
    and "%|" not in ln
    and "sdp_kernel" not in ln
    and "Audio values outside normalized" not in ln
]
status = "RUNNING"
if "SELESAI_INFER_V2" in text:
    status = "DONE"
elif "INFER_PIPELINE_V2_ERROR" in text or any(ln.strip() == "GAGAL" for ln in lines) or (pid is not None and not alive):
    status = "FAILED"
phase = "render" if "=== RUNNING INFER V2 ===" in text else "install"
chunks_done = sum(1 for ln in lines if ln.strip().startswith("[MAIN:S"))
final = next((ln for ln in reversed(lines) if "SELESAI_INFER_V2" in ln), "")
print("BVSTATUS=" + json.dumps({
    "pid": pid,
    "alive": alive,
    "status": status,
    "phase": phase,
    "chunks_done": chunks_done,
    "final": final,
    "tail": [ln[-220:] for ln in lines[-25:]],
}))
