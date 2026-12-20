import json
import os
from pathlib import Path

pid_file = Path("/content/colab_worker.pid")
state_file = Path("/content/worker_state.json")
log_file = Path("/content/colab_worker.log")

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

state = {}
if state_file.exists():
    try:
        state = json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        state = {}

tail = []
if log_file.exists():
    lines = [ln for ln in log_file.read_text(errors="replace").splitlines() if ln.strip()]
    tail = [ln[-220:] for ln in lines[-20:]]

print("BVWORKER=" + json.dumps({"pid": pid, "alive": alive, "state": state, "tail": tail}))
