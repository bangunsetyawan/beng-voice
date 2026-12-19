import os
import subprocess

for name in ("setup", "eval"):
    pid_path = f"/content/{name}.pid"
    log_path = f"/content/{name}.log"
    if not os.path.exists(log_path):
        continue
    alive = False
    pid = None
    if os.path.exists(pid_path):
        pid = open(pid_path).read().strip()
        if pid.isdigit():
            res = subprocess.run(["ps", "-p", pid], capture_output=True)
            alive = res.returncode == 0
    lines = open(log_path, errors="replace").read().splitlines()
    print(f"=== {name.upper()} pid={pid} alive={alive} lines={len(lines)} ===")
    for ln in lines[-35:]:
        print(ln)
