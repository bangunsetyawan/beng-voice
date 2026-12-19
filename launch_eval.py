import subprocess

log_f = open("/content/eval.log", "w")
proc = subprocess.Popen(
    ["/content/venv312/bin/python", "-u", "/content/run_chatterbox_eval.py"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/eval.pid", "w") as f:
    f.write(str(proc.pid))
print(f"LAUNCHED_EVAL pid={proc.pid}")
