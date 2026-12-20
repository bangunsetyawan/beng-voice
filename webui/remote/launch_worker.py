import glob
import os
import subprocess
from pathlib import Path

VENV = "/content/venv312"
PY = f"{VENV}/bin/python"
MODEL_PATH = __MODEL_PATH__
IDLE_TIMEOUT = int(__IDLE_TIMEOUT__)
HARD_LIMIT = int(__HARD_LIMIT__)

lib_dirs = glob.glob(f"{VENV}/lib/python3.12/site-packages/nvidia/*/lib")
env = os.environ.copy()
old_ld = env.get("LD_LIBRARY_PATH", "")
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([old_ld] if old_ld else []))

log_file = Path("/content/colab_worker.log")
with open(log_file, "w") as out:
    proc = subprocess.Popen(
        [
            PY, "-u", "/content/colab_worker.py",
            "--model-path", MODEL_PATH,
            "--idle-timeout", str(IDLE_TIMEOUT),
            "--hard-limit", str(HARD_LIMIT),
        ],
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        env=env,
    )
Path("/content/colab_worker.pid").write_text(str(proc.pid))
print(f"LAUNCHED_WORKER_PID={proc.pid}")
