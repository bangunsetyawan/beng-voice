import glob
import os
import subprocess

lib_dirs = glob.glob("/content/venv312/lib/python3.12/site-packages/nvidia/*/lib")
env = os.environ.copy()
old_ld = env.get("LD_LIBRARY_PATH", "")
env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([old_ld] if old_ld else []))

res = subprocess.run(
    ["/content/venv312/bin/python", "-u", "/content/run_gates_only.py"],
    text=True,
    capture_output=True,
    env=env,
)
print(res.stdout)
if res.stderr:
    print("STDERR:", res.stderr[-1500:])
print("RC=", res.returncode)
