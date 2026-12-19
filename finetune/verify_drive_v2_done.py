from pathlib import Path

for label, d in [
    ("MODELS", Path("/content/drive/MyDrive/beng-voice/models")),
    ("EVAL_V2", Path("/content/drive/MyDrive/beng-voice/eval_v2")),
]:
    print(f"=== {label} ===")
    for p in sorted(d.iterdir()):
        print(f"  {p.name}: {p.stat().st_size}")
