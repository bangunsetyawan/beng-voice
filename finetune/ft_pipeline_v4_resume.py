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
        lib_dirs = glob.glob(f"{VENV}/lib/python3.12/site-packages/nvidia/*/lib")
        env = os.environ.copy()
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([old_ld] if old_ld else []))

        print("\n=== STAGE 1B/3 (V4): RESTORE EXCLAMATIONS FROM VERBATIM SCRIPT ===", flush=True)
        run([PY, "-u", "/content/patch_v4_exclamations.py"], env=env)

        print("\n=== STAGE 2/3 (V4): LORA TRAIN T3 V4 (FROM V3.1, FROZEN é/É) ===", flush=True)
        run([PY, "-u", "/content/ft_train_t3_v4.py"], env=env)

        print("\n=== STAGE 3/3 (V4): TOURNAMENT, 30x3 BENCHMARK & EAR-TEST AUDITION ===", flush=True)
        run([PY, "-u", "/content/ft_eval_v4.py"], env=env)

        print("SELESAI_SEMUA_V4", flush=True)
        return 0
    except Exception as exc:
        print(f"PIPELINE_V4_ERROR: {exc}", flush=True)
        print("GAGAL", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
