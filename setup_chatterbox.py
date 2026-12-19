import subprocess
import sys

VENV = "/content/venv312"
PY = f"{VENV}/bin/python"


def run(cmd: list[str], check: bool = True) -> int:
    print(f">>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.returncode


def main() -> int:
    try:
        run(["uv", "venv", VENV, "--python", "3.12", "--clear"])
        # Install torch CUDA + chatterbox-tts + eval deps
        # Pin setuptools==80.9.0 so pkg_resources remains available for resemble-perth
        run([
            "uv", "pip", "install", "--python", PY,
            "setuptools==80.9.0",
            "wheel",
            "chatterbox-tts",
            "resemble-perth",
            "huggingface_hub",
            "safetensors",
            "librosa",
            "soundfile",
            "faster-whisper",
        ])
        # Re-assert setuptools==80.9.0 in case a dependency bumped it
        run(["uv", "pip", "install", "--python", PY, "--force-reinstall", "--no-deps", "setuptools==80.9.0"])

        smoke_code = r"""
import inspect
import sys
import setuptools
import pkg_resources
import torch
import perth
import librosa
import soundfile
import safetensors.torch
from huggingface_hub import list_repo_files
from faster_whisper import WhisperModel
from chatterbox.tts import ChatterboxTTS

print("py:", sys.version.split()[0])
print("setuptools:", setuptools.__version__)
print("pkg_resources_ok:", hasattr(pkg_resources, "resource_filename"))
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("perth_watermarker:", hasattr(perth, "PerthImplicitWatermarker"))
print("generate_sig:", inspect.signature(ChatterboxTTS.generate))
files = list_repo_files("grandhigh/Chatterbox-TTS-Indonesian")
print("hf_repo_files:", files)
print("SMOKE_OK")
"""
        run([PY, "-c", smoke_code])
        print("SELESAI_SETUP", flush=True)
        return 0
    except Exception as exc:
        print(f"SETUP_ERROR: {exc}", flush=True)
        print("GAGAL", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
