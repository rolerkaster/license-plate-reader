import argparse
import json
import logging
from getpass import getpass
from os import cpu_count
from pathlib import Path
from sqlite3 import Error as DatabaseError
from threading import Event, Thread
from time import monotonic, process_time

import httpx
import uvicorn

from .assessment import assess, load_labels
from .config import Camera, Settings, load_settings
from .demo import demo
from .focus import CameraFocus
from .journal import Journal
from .models import DEVICES, OCR_MODELS, RecognitionModels
from .streams import CameraWorker, validate_stream_credentials
from .web import Operator, create_app

log = logging.getLogger("plate_reader")


def load_models(args: argparse.Namespace, settings: Settings) -> RecognitionModels:
    models = RecognitionModels.ready(args.model_dir, settings, ocr_model=args.ocr, rectify=args.rectify,
                                     device=args.device)
    log.info("Распознавание · %s · %s · YOLOX-%s", models.device.upper(), args.ocr, settings.vehicle_model)
    return models


def maintenance(journal: Journal, workers: list[CameraWorker], stop: Event) -> None:
    previous_cpu, previous_tick = process_time(), monotonic()
    while not stop.wait(30):
        cpu, tick = process_time(), monotonic()
        percent = 100 * (cpu - previous_cpu) / ((tick - previous_tick) * (cpu_count() or 1))
        previous_cpu, previous_tick = cpu, tick
        statuses = [worker.status() for worker in workers]
        details = " | ".join(f"{camera['name']}: {camera['performance'] or camera['label']}" for camera in statuses)
        log.info("CPU процесса %.1f%% | %s", percent, details)
        try:
            journal.purge()
        except DatabaseError:
            log.exception("Не удалось удалить записи с истёкшим сроком хранения")


def serve(args: argparse.Namespace) -> None:
    operator_path = args.data_dir / "operator.json"
    settings = load_settings(args.config)
    validate_stream_credentials(settings)
    if operator_path.is_file():
        operator = Operator.load(operator_path)
    else:
        operator, password = Operator.temporary()
        print(f"Временный вход на этот запуск · operator  {password}", flush=True)
        print("Для постоянного пароля используйте init-operator. Журнал сохраняется на диске.", flush=True)
    journal = Journal(args.data_dir / "journal.sqlite3")
    models = load_models(args, settings)
    focus = CameraFocus(args.data_dir / "camera-focus.json")
    workers = [CameraWorker(camera, settings, models, journal, focus=focus) for camera in settings.cameras]
    app = create_app(journal, operator, lambda: [worker.status() for worker in workers],
                     previews={w.camera.id: w for w in workers}, focus=focus, models=models, settings=settings)
    stop = Event()
    caretaker = Thread(target=maintenance, args=(journal, workers, stop), daemon=True)
    try:
        for worker in workers:
            worker.start()
        caretaker.start()
        log.info("Журнал доступен на http://127.0.0.1:%s/", args.port)
        uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1, proxy_headers=False,
                    access_log=False, log_config=None)
    finally:
        stop.set()
        for worker in workers:
            worker.stop()
        if caretaker.ident is not None:
            caretaker.join(timeout=10)
        for worker in workers:
            worker.join()


def add_operator(data_dir: Path) -> None:
    path = data_dir / "operator.json"
    if path.exists():
        raise ValueError("Учётная запись operator уже создана.")
    password = getpass("Пароль для пользователя operator: ")
    if len(password) < 8:
        raise ValueError("Укажите пароль длиной от 8 символов.")
    if getpass("Повторите пароль: ") != password:
        raise ValueError("Введённые пароли различаются.")
    Operator.create(path, password)
    print("Учётная запись operator создана.")


def assess_file(args: argparse.Namespace) -> None:
    defaults = Settings(cameras=())
    settings = load_settings(args.config) if args.config.is_file() else defaults
    expected = load_labels(args.labels)
    models = load_models(args, settings)
    focus = CameraFocus(args.data_dir / "camera-focus.json")
    report = assess(args.video, expected, Camera(args.camera, args.camera), args.lighting, models, settings,
                    focus=focus)
    report["recognition_settings"].update(ocr_model=args.ocr, vehicle_model=settings.vehicle_model, rectify=args.rectify,
                                          effective_confidence=models.min_confidence, device=models.device)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8") as file:
            file.write(rendered + "\n")
    else:
        print(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description="Распознавание российских госномеров")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("init-operator", help="Создать учётную запись оператора")
    live = commands.add_parser("serve", help="Подключить камеры и открыть локальный веб-журнал")
    live.add_argument("--port", type=int, default=8080)
    preview = commands.add_parser("demo", help="Распознать видео или фотографии во временном журнале")
    source = preview.add_mutually_exclusive_group()
    source.add_argument("--photos", type=Path)
    source.add_argument("--video", type=Path, nargs="+", help="Один или два локальных видеофайла")
    preview.add_argument("--port", type=int, default=8081)
    evaluation = commands.add_parser("assess", help="Проверить распознавание на размеченной записи")
    evaluation.add_argument("--video", type=Path, required=True)
    evaluation.add_argument("--labels", type=Path, required=True)
    evaluation.add_argument("--camera", required=True)
    evaluation.add_argument("--lighting", choices=("day", "night"), required=True)
    for command in (live, preview, evaluation):
        command.add_argument("--device", choices=DEVICES, default="auto", help="Устройство распознавания")
        command.add_argument("--ocr", choices=OCR_MODELS, default="global",
                             help="Модель распознавания символов")
        command.add_argument("--rectify", action="store_true",
                             help="Повторить чтение после выпрямления госномера")
    evaluation.add_argument("--output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # HTTPX request logs include the ZoneMinder stream URL and its token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        if args.command == "init-operator":
            add_operator(args.data_dir)
        elif args.command == "serve":
            serve(args)
        elif args.command == "demo":
            if args.video and len(args.video) > 2:
                parser.error("Укажите один или два видеофайла.")
            for path in args.video or []:
                if not path.is_file():
                    raise ValueError(f"Видеофайл не найден — {path}")
            settings = load_settings(args.config) if args.config.is_file() else Settings(cameras=())
            models = load_models(args, settings)
            demo(args.photos, args.video, args.port, settings, models)
        else:
            assess_file(args)
    except (OSError, ValueError, TypeError, KeyError, DatabaseError, httpx.HTTPError) as error:
        parser.exit(1, f"Ошибка: {error}\n")
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
