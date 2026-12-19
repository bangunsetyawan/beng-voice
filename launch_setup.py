import subprocess

log_f = open("/content/setup.log", "w")
proc = subprocess.Popen(
    ["python3", "-u", "/content/setup_chatterbox.py"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/setup.pid", "w") as f:
    f.write(str(proc.pid))
print(f"LAUNCHED_SETUP pid={proc.pid}")
