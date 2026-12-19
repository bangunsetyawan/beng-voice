import subprocess
from pathlib import Path

log_file = Path("/content/ft_pipeline.log")
with open(log_file, "w") as out:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/ft_pipeline.py"],
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
Path("/content/ft_pipeline.pid").write_text(str(proc.pid))
print(f"LAUNCHED_PID={proc.pid}")
