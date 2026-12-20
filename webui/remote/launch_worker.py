import subprocess
import sys
from pathlib import Path

MODEL_PATH = __MODEL_PATH__
IDLE_TIMEOUT = int(__IDLE_TIMEOUT__)
HARD_LIMIT = int(__HARD_LIMIT__)

bootstrap_code = f"""import glob
import json
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

VENV = "/content/venv312"
PY = f"{{VENV}}/bin/python"
STATE_PATH = Path("/content/worker_state.json")
MODEL_PATH = {MODEL_PATH!r}
IDLE_TIMEOUT = {IDLE_TIMEOUT!r}
HARD_LIMIT = {HARD_LIMIT!r}


def write_state(payload):
    tmp = STATE_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def run(cmd):
    print(f">>> {{' '.join(cmd)}}", flush=True)
    proc = subprocess.run(cmd, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed ({{proc.returncode}}): {{' '.join(cmd)}}")


def main():
    try:
        if not os.path.exists(PY):
            write_state({{"status": "INSTALLING_VENV", "pid": os.getpid()}})
            if not shutil.which("uv"):
                run([sys.executable, "-m", "pip", "install", "-q", "uv"])
            run(["uv", "venv", VENV, "--python", "3.12", "--clear"])
            run([
                "uv", "pip", "install", "--python", PY,
                "setuptools==80.9.0", "wheel", "chatterbox-tts", "resemble-perth",
                "huggingface_hub", "safetensors", "librosa", "soundfile", "faster-whisper",
            ])
            run(["uv", "pip", "install", "--python", PY, "--force-reinstall", "--no-deps", "setuptools==80.9.0"])

        lib_dirs = glob.glob(f"{{VENV}}/lib/python3.12/site-packages/nvidia/*/lib")
        env = os.environ.copy()
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([old_ld] if old_ld else []))

        argv = [
            PY, "-u", "/content/colab_worker.py",
            "--model-path", MODEL_PATH,
            "--idle-timeout", str(IDLE_TIMEOUT),
            "--hard-limit", str(HARD_LIMIT),
        ]
        print(f"EXEC_WORKER={{' '.join(argv)}}", flush=True)
        os.execve(PY, argv, env)
    except Exception as exc:
        traceback.print_exc()
        write_state({{"status": "FAILED", "pid": os.getpid(), "error": str(exc)}})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""

bootstrap_path = Path("/content/bootstrap_worker.py")
bootstrap_path.write_text(bootstrap_code, encoding="utf-8")

log_file = Path("/content/colab_worker.log")
with open(log_file, "w") as out:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(bootstrap_path)],
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
Path("/content/colab_worker.pid").write_text(str(proc.pid))
print(f"LAUNCHED_WORKER_PID={proc.pid}")
