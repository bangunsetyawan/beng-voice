import glob
import os
import subprocess

VENV = "/content/venv312"
PY = f"{VENV}/bin/python"


def run(cmd: list[str], env=None) -> None:
    print(f">>> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Failed ({proc.returncode}): {' '.join(cmd)}")


def main() -> int:
    try:
        if not os.path.exists(PY):
            run(["uv", "venv", VENV, "--python", "3.12", "--clear"])
            run([
                "uv", "pip", "install", "--python", PY,
                "setuptools==80.9.0", "wheel", "chatterbox-tts", "resemble-perth",
                "huggingface_hub", "safetensors", "librosa", "soundfile", "faster-whisper",
            ])
            run(["uv", "pip", "install", "--python", PY, "--force-reinstall", "--no-deps", "setuptools==80.9.0"])

        lib_dirs = glob.glob(f"{VENV}/lib/python3.12/site-packages/nvidia/*/lib")
        env = os.environ.copy()
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([old_ld] if old_ld else []))

        print("\n=== STAGE 1/3 (V2): PREPARE DATASET V2 ===", flush=True)
        run([PY, "-u", "/content/ft_prepare_dataset_v2.py"], env=env)

        print("\n=== STAGE 2/3 (V2): FINE-TUNE T3 V2 ===", flush=True)
        run([PY, "-u", "/content/ft_train_t3_v2.py"], env=env)

        print("\n=== STAGE 3/3 (V2): TOURNAMENT, V1 VS V2 & LONG-FORM EVAL ===", flush=True)
        run([PY, "-u", "/content/ft_eval_v2.py"], env=env)
        return 0
    except Exception as exc:
        print(f"PIPELINE_V2_ERROR: {exc}", flush=True)
        print("GAGAL", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
