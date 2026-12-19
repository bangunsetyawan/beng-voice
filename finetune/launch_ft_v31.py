import subprocess
from pathlib import Path

log_file = Path("/content/ft_pipeline_v31.log")
with open(log_file, "w") as out:
    proc = subprocess.Popen(
        ["python3", "-u", "/content/ft_pipeline_v31.py"],
        stdout=out,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
Path("/content/ft_pipeline_v31.pid").write_text(str(proc.pid))
print(f"LAUNCHED_V31_PID={proc.pid}")
