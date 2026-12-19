import os
import subprocess

os.makedirs("/content/bank", exist_ok=True)
log_f = open("/content/bank_test.log", "w")
proc = subprocess.Popen(
    ["python3", "-u", "/content/bank_pipeline.py"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/bank_test.pid", "w") as f:
    f.write(str(proc.pid))
print(f"LAUNCHED_BANK_TEST pid={proc.pid}")
