"""Prepare an optional NVIDIA runtime without replacing the CPU environment."""

import os
import subprocess
import sys
import tomllib
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / ".venv-cuda"


def gpu_requirements() -> list[str]:
    """Keep the locked application versions, with exactly one ONNX Runtime package."""
    lock = tomllib.loads((ROOT / "poetry.lock").read_text(encoding="utf-8"))
    requirements = []
    for package in lock["package"]:
        if "main" not in package["groups"] or package["optional"]:
            continue
        name = package["name"]
        if name == "onnxruntime":
            name = "onnxruntime-gpu[cuda,cudnn]"
        requirement = f"{name}=={package['version']}"
        if marker := package.get("markers"):
            requirement += f" ; {marker}"
        requirements.append(requirement)
    return requirements


def main() -> None:
    if RUNTIME.exists() and not (RUNTIME / "pyvenv.cfg").is_file():
        raise SystemExit(f"Ожидалось окружение Python в {RUNTIME}.")
    ready = RUNTIME / "ready"
    ready.unlink(missing_ok=True)
    if not RUNTIME.exists():
        venv.EnvBuilder(with_pip=False).create(RUNTIME)
    python = RUNTIME / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    # Use pip from the existing environment. Some WSL distributions omit ensurepip.
    subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install",
                    "--only-binary=:all:", *gpu_requirements()], cwd=ROOT, check=True)
    subprocess.run([str(python), "-m", "scripts.benchmark_ocr", "--device", "cuda",
                    "--ocr", "hybrid", "--rectify", "--count", "2"], cwd=ROOT, check=True)
    ready.touch()
    print(f"Проверка CUDA завершена. Для запуска доступен {python}")


if __name__ == "__main__":
    main()
