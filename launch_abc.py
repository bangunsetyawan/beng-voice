import subprocess

log_f = open("/content/abc.log", "w")
proc = subprocess.Popen(
    ["python3", "-u", "/content/abc_pipeline.py"],
    stdout=log_f,
    stderr=subprocess.STDOUT,
    start_new_session=True,
)
with open("/content/abc.pid", "w") as f:
    f.write(str(proc.pid))
print(f"LAUNCHED_ABC pid={proc.pid}")
