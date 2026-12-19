import platform
import shutil
import subprocess
import sys


def main() -> int:
    print(f"python: {sys.version.split()[0]}")
    print(f"platform: {platform.platform()}")
    print(f"uv: {shutil.which('uv') or 'NOT_FOUND'}")
    print(f"ffmpeg: {shutil.which('ffmpeg') or 'NOT_FOUND'}")

    try:
        import torch
    except Exception as exc:
        print(f"torch import error: {exc}")
        print("GAGAL")
        return 1

    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        print("GAGAL")
        return 1

    props = torch.cuda.get_device_properties(0)
    print(f"gpu_name: {props.name}")
    print(f"vram_gb: {props.total_memory / (1024 ** 3):.2f}")

    # Smoke tensor op on GPU
    a = torch.randn((1024, 1024), device="cuda")
    b = torch.randn((1024, 1024), device="cuda")
    c = (a @ b).mean().item()
    torch.cuda.synchronize()
    print(f"gpu_matmul_mean: {c:.6f}")

    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True,
        ).strip()
        print(f"nvidia_smi: {smi}")
    except Exception as exc:
        print(f"nvidia_smi_err: {exc}")

    print("SELESAI_SEMUA")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
