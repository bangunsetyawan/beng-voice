import os
import subprocess

pid_path = "/content/abc.pid"
log_path = "/content/abc.log"
alive = False
pid = None
if os.path.exists(pid_path):
    pid = open(pid_path).read().strip()
    if pid.isdigit():
        alive = subprocess.run(["ps", "-p", pid], capture_output=True).returncode == 0
lines = open(log_path, errors="replace").read().splitlines() if os.path.exists(log_path) else []
print(f"=== ABC pid={pid} alive={alive} lines={len(lines)} ===")
for ln in lines[-30:]:
    print(ln)
