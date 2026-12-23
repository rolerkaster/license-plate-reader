"""Install the application and verify its recognition models without opening cameras."""

import argparse
import os
import subprocess
import sys
import tomllib
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ".venv-win" if os.name == "nt" else ".venv"


def requirements(cuda: bool) -> list[str]:
    """Keep the locked application versions, with exactly one ONNX Runtime package."""
    lock = tomllib.loads((ROOT / "poetry.lock").read_text(encoding="utf-8"))
    requirements = []
    for package in lock["package"]:
        if package["optional"] or "main" not in package["groups"]:
            continue
        name = package["name"]
        if cuda and name == "onnxruntime":
            name = "onnxruntime-gpu[cuda,cudnn]"
        requirement = f"{name}=={package['version']}"
        if marker := package.get("markers"):
            requirement += f" ; {marker}"
        requirements.append(requirement)
    return requirements


def check_models(device: str) -> None:
    from plate_reader.config import load_settings
    from plate_reader.models import RecognitionModels

    config = ROOT / "config.json"
    settings = load_settings(config if config.is_file() else ROOT / "config.example.json")
    models = RecognitionModels(ROOT / "models", settings, ocr_model="hybrid", rectify=True, device=device)
    models.warm_up()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Install the NVIDIA version")
    parser.add_argument("--check", action="store_true", help="Only verify models in this environment")
    args = parser.parse_args()
    if not (3, 12) <= sys.version_info[:2] < (3, 15) or sys.maxsize <= 2**32:
        raise SystemExit("Нужен 64-битный Python 3.12–3.14.")
    device = "cuda" if args.cuda else "cpu"
    if args.check:
        check_models(device)
        return
    runtime = ROOT / (BASE + "-cuda" if args.cuda else BASE)
    python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if runtime.exists() and not ((runtime / "pyvenv.cfg").is_file() and python.is_file()):
        raise SystemExit(f"Ожидалось окружение Python в {runtime}.")
    ready = runtime / "ready"
    ready.unlink(missing_ok=True)
    if not runtime.exists():
        venv.EnvBuilder(with_pip=not args.cuda).create(runtime)
    # Use pip from the existing environment. Some WSL distributions omit ensurepip.
    subprocess.run([sys.executable, "-m", "pip", "--python", str(python), "install",
                    "--only-binary=:all:", *requirements(args.cuda)], cwd=ROOT, check=True)
    check = [str(python), "-m", "scripts.install", "--check"]
    if args.cuda:
        check.append("--cuda")
    subprocess.run(check, cwd=ROOT, check=True)
    ready.touch()
    print(f"Проверка {device.upper()} завершена. Для запуска доступен {python}")


if __name__ == "__main__":
    main()
