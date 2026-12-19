from pathlib import Path

# Hanya cek keberadaan & ukuran; model TIDAK disalin/diunduh.
p = Path(__MODEL_PATH__)
if p.exists():
    print(f"MODEL_OK size={p.stat().st_size} path={p}")
else:
    print(f"MODEL_MISSING path={p}")
